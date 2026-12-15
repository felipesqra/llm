"""Benchmark cumulativo: cada linha acrescenta uma otimização ao pipeline."""
import gc
import time
from pathlib import Path

import numpy as np
import torch

from .data import loader
from .io import seed_all
from .models import CONFIGS, build_model
from .training import make_optimizer, native_bf16, precision_for, sync, train_step, write_history


def stages(settings):
    current = dict(lazy_mask=False, tf32=False, fused=False, pin=False,
                   precision='fp32', native=False, sdpa=False, compile=False,
                   batch=settings['benchmark_batch_size'])
    result = [('vanilla_fp32', current.copy())]
    for name, change in [
        ('lazy_mask', dict(lazy_mask=True)), ('tf32', dict(tf32=True)),
        ('adamw_fused', dict(fused=True)), ('pinned_memory', dict(pin=True)),
        ('mixed_precision', dict(precision='auto')), ('native_norm_gelu', dict(native=True)),
        ('sdpa', dict(sdpa=True)), ('compile', dict(compile=True)),
        ('vocab_multiple_64', {}), ('larger_batch', dict(batch=settings['benchmark_large_batch_size']))
    ]:
        current.update(change)
        result.append((name, current.copy()))
    return result


def one_benchmark(options, settings, ids, device):
    seed_all(settings['seed'])
    torch.backends.cuda.matmul.allow_tf32 = options['tf32']
    config = dict(CONFIGS['vanilla'], context_length=settings['context_length'])
    model = build_model('vanilla', config, sdpa=options['sdpa'], native=options['native'],
                        lazy_mask=options['lazy_mask']).to(device)
    optimizer = make_optimizer(model, settings, options['fused'] and device.type == 'cuda')
    precision = precision_for(device, options['precision'])
    scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16')
    forward = torch.compile(model) if options['compile'] else model
    batches = loader(ids, settings['context_length'], options['batch'], settings['seed'],
                     pin=options['pin'] and device.type == 'cuda')
    if len(batches) == 0:
        raise ValueError('Corpus insuficiente para o benchmark.')
    iterator = iter(batches)

    def update():
        nonlocal iterator
        try:
            x, y = next(iterator)
        except StopIteration:
            iterator = iter(batches)
            x, y = next(iterator)
        train_step(forward, optimizer, scaler, x, y, device, precision, 0., settings['gradient_clip'])

    sync(device)
    start = time.perf_counter()
    for _ in range(settings['benchmark_warmup']):
        update()
    sync(device)
    warmup_seconds = time.perf_counter() - start
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    for _ in range(settings['benchmark_steps']):
        update()
    sync(device)
    elapsed = time.perf_counter() - start
    tokens = settings['benchmark_steps'] * options['batch'] * settings['context_length']
    return dict(tokens=tokens, tokens_per_second=tokens / elapsed,
                peak_memory_gib=torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == 'cuda' else 0.,
                elapsed_time=elapsed, warmup_seconds=warmup_seconds, precision=precision)


def benchmark(settings, run_dir, device):
    output = Path(run_dir) / 'checkpoints/vanilla_optimization_benchmarks.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reexecução usa uma tabela já completa desta mesma execução.
    if output.exists():
        import csv
        rows = list(csv.DictReader(output.open()))
        if len(rows) == len(stages(settings)) and all(r['status'] in ('ok', 'no_op', 'unsupported') for r in rows):
            print('Benchmark completo; tabela preservada.', flush=True)
            return
    ids = np.load(Path(run_dir) / 'cache/train_ids.npy')
    rows = []
    for index, (name, options) in enumerate(stages(settings)):
        note, status = '', 'ok'
        if name == 'tf32' and (device.type != 'cuda' or torch.cuda.get_device_capability(device)[0] < 8):
            note, status = 'TF32 indisponível neste hardware; a flag não produz aceleração.', 'unsupported'
        if name == 'mixed_precision' and device.type == 'cuda' and not native_bf16(device):
            note = 'Sem bf16 nativo (ex.: T4): fp16 com GradScaler.'
        if name == 'vocab_multiple_64':
            note, status = '16000 já é múltiplo de 64; nenhum token adicional.', 'no_op'
        base = dict(stage=index, experiment=name, status=status, note=note,
                    steps=settings['benchmark_steps'], batch_size=options['batch'], seed=settings['seed'],
                    gpu=torch.cuda.get_device_name(device) if device.type == 'cuda' else 'CPU (smoke test)',
                    torch_version=str(torch.__version__), tokens=0, tokens_per_second=0.,
                    peak_memory_gib=0., elapsed_time=0., warmup_seconds=0., precision='')
        print(f'Benchmark {index + 1}/11: {name}', flush=True)
        try:
            base.update(one_benchmark(options, settings, ids, device))
        except (RuntimeError, ValueError) as error:
            base.update(status='failed', note=str(error))
        rows.append(base)
        write_history(output, rows)
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
            torch.compiler.reset()
    if any(r['status'] == 'failed' for r in rows):
        raise RuntimeError(f'Etapas de benchmark falharam; veja {output}. Corrija e execute novamente.')
