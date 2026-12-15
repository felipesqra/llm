#!/usr/bin/env python3
"""Entrada única da trilha de pós: preparação, benchmark, quatro treinos e análise."""
import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

import torch

from gpt2.benchmark import benchmark
from gpt2.data import prepare
from gpt2.io import sha256, write_json
from gpt2.models import CONFIGS, FILES
from gpt2.training import train_run

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / 'corpus_ufcg_introducoes_alunos (Unzipped Files)'


def freeze(checkpoint_dir, output, data_dir, require_complete=False):
    """Manifesto imutável: nunca substitui hashes de uma entrega anterior."""
    checkpoints = []
    for name, filename in FILES.items():
        path = Path(checkpoint_dir) / filename
        if not path.exists():
            raise FileNotFoundError(path)
        if require_complete:
            ck = torch.load(path, map_location='cpu', weights_only=True)
            if ck['step'] != ck['identity']['total_steps']:
                raise ValueError(f'Treino incompleto: {path}')
            del ck
        checkpoints.append(dict(model=name, file=filename, sha256=sha256(path),
                                tokenizer_sha256=sha256(Path(data_dir) / 'tokenizer_16k/tokenizer.json')))
    manifest = dict(protocol='utf8_eot_blocos_nao_sobrepostos_v1', checkpoints=checkpoints)
    output = Path(output)
    if output.exists():
        if json.loads(output.read_text()) != manifest:
            raise ValueError(f'{output}: hashes diferentes; preserve o manifesto registrado.')
    else:
        write_json(output, manifest)
    print('Manifesto conferido:', output, flush=True)


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(description=__doc__, prog=prog)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs/reproducao')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/pos.json')
    parser.add_argument('--stage', choices=['all', 'prepare', 'benchmark', 'train', 'analyze', 'freeze'], default='all')
    parser.add_argument('--experiment', choices=['all', *CONFIGS], default='all')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args(argv)
    args.data_dir, args.run_dir = args.data_dir.resolve(), args.run_dir.resolve()
    settings = json.loads(args.config.read_text())
    if args.stage == 'all' and args.experiment != 'all':
        parser.error('Para um treino individual use --stage train --experiment NOME.')
    for field in ('batch_size', 'context_length', 'epochs', 'checkpoint_freq', 'benchmark_steps', 'benchmark_warmup',
                  'benchmark_batch_size', 'benchmark_large_batch_size', 'eval_train_batches'):
        if settings[field] < 1:
            parser.error(f'{field} deve ser positivo.')
    if not 0 < settings['eval_ratio'] <= 1 or not 0 < settings['warmup_ratio'] < 1:
        parser.error('eval_ratio e warmup_ratio inválidos.')
    if settings['precision'] not in ('auto', 'fp32', 'fp16', 'bf16'):
        parser.error('precision deve ser auto, fp32, fp16 ou bf16.')
    if args.stage in ('all', 'train', 'benchmark') and torch.device(args.device).type != 'cuda':
        parser.error('Treinos completos e benchmark precisam de GPU CUDA.')
    args.run_dir.mkdir(parents=True, exist_ok=True)
    config_out = args.run_dir / 'config.json'
    if config_out.exists() and json.loads(config_out.read_text()) != settings:
        raise ValueError('A pasta já pertence a outra configuração; use --run-dir diferente.')
    if not config_out.exists():
        write_json(config_out, settings)
    timing_dir = args.run_dir / 'sessions'
    timing_dir.mkdir(exist_ok=True)
    session = f'{time.time_ns()}'
    start = time.perf_counter()
    try:
        if args.stage in ('all', 'prepare', 'benchmark', 'train'):
            prepare(args.data_dir, args.run_dir / 'cache')
        device = torch.device(args.device)
        if args.stage in ('all', 'benchmark'):
            benchmark(settings, args.run_dir, device)
        if args.stage in ('all', 'train'):
            names = CONFIGS if args.experiment == 'all' else [args.experiment]
            for name in names:
                model_start = time.perf_counter()
                try:
                    train_run(name, settings, args.data_dir, args.run_dir, device)
                finally:
                    # Inclui construção/retomada, compilação, validação e I/O.
                    write_json(timing_dir / f'{session}_{name}_timing.json',
                               dict(model=name, elapsed_seconds=time.perf_counter() - model_start))
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
                    torch.compiler.reset()
        if args.stage in ('all', 'analyze'):
            subprocess.run([sys.executable, str(ROOT / 'analyze.py'), '--data-dir', str(args.data_dir),
                            '--checkpoint-dir', str(args.run_dir / 'checkpoints'), '--output-dir', str(args.run_dir / 'analysis'),
                            '--device', args.device, '--seed', str(settings['seed'])], check=True)
        if args.stage in ('all', 'freeze'):
            freeze(args.run_dir / 'checkpoints', args.run_dir / 'checkpoint_manifest.json', args.data_dir, True)
    finally:
        write_json(timing_dir / f'{session}_timing.json', dict(stage=args.stage, experiment=args.experiment,
                   elapsed_seconds=time.perf_counter() - start))


if __name__ == '__main__':
    main()
