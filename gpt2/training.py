"""Treino com orçamento comum e retomada exata da ordem dos batches."""
import csv
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import loader
from .io import seed_all, sha256, write_json
from .models import CONFIGS, FILES, LOGS, build_model, parameter_counts


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def native_bf16(device):
    # is_bf16_supported() pode aceitar emulação. T4 (SM 7.5) exige fp16.
    return device.type == 'cuda' and torch.cuda.get_device_capability(device)[0] >= 8


def precision_for(device, requested='auto'):
    if device.type != 'cuda':
        return 'fp32'
    if requested == 'auto':
        return 'bf16' if native_bf16(device) else 'fp16'
    if requested == 'bf16' and not native_bf16(device):
        raise ValueError('GPU sem suporte nativo a bf16; use fp16 ou auto.')
    return requested


def autocast(device, precision):
    if precision == 'fp32':
        return nullcontext()
    return torch.autocast(device.type, dtype={'fp16': torch.float16, 'bf16': torch.bfloat16}[precision])


def lr_at(step, total_steps, settings):
    warmup = max(1, int(total_steps * settings['warmup_ratio']))
    if step < warmup:
        return settings['initial_lr'] + (settings['learning_rate'] - settings['initial_lr']) * step / warmup
    progress = (step - warmup) / max(1, total_steps - warmup - 1)
    return settings['min_lr'] + .5 * (settings['learning_rate'] - settings['min_lr']) * (1 + math.cos(math.pi * progress))


def make_optimizer(model, settings, fused=False):
    groups = [dict(params=[p for p in model.parameters() if p.ndim >= 2], weight_decay=settings['weight_decay']),
              dict(params=[p for p in model.parameters() if p.ndim < 2], weight_decay=0.0)]
    return torch.optim.AdamW(groups, lr=settings['learning_rate'], fused=fused)


def train_step(model, optimizer, scaler, x, y, device, precision, aux_coef, clip):
    model.train()
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    optimizer.zero_grad(set_to_none=True)
    with autocast(device, precision):
        if aux_coef:
            logits, aux = model(x, return_aux=True)
        else:
            logits, aux = model(x), 0.0
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten())
        loss = ce + aux_coef * aux
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    scaler.step(optimizer)
    scaler.update()
    return ce.detach()


@torch.inference_mode()
def evaluate_loader(model, batches, device, precision, limit=None):
    model.eval()
    nll, tokens = 0.0, 0
    for i, (x, y) in enumerate(batches):
        if limit is not None and i >= limit:
            break
        x, y = x.to(device), y.to(device)
        with autocast(device, precision):
            loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten(), reduction='sum')
        nll += loss.item()
        tokens += y.numel()
    if not tokens:
        raise ValueError('Partição insuficiente para um batch; reduza batch_size.')
    model.train()
    return nll / tokens


def write_history(path, history):
    if not history:
        return
    path = Path(path)
    with open(str(path) + '.tmp', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    os.replace(str(path) + '.tmp', path)


def train_run(name, settings, data_dir, run_dir, device):
    seed_all(settings['seed'])
    run_dir, data_dir = Path(run_dir), Path(data_dir)
    cache = run_dir / 'cache'
    work = run_dir / 'checkpoints'
    work.mkdir(parents=True, exist_ok=True)
    config = dict(CONFIGS[name])
    config['context_length'] = settings['context_length']
    train_ids = np.load(cache / 'train_ids.npy')
    val_ids = np.load(cache / 'val_ids.npy')
    batch, context = settings['batch_size'], settings['context_length']
    batches_per_epoch = len(loader(train_ids, context, batch, pin=False))
    total_steps = batches_per_epoch * settings['epochs']
    if total_steps == 0:
        raise ValueError('Corpus insuficiente para o batch e contexto configurados.')
    precision = precision_for(device, settings['precision'])
    if device.type == 'cuda' and precision == 'fp32':
        raise ValueError('Precisão mista é obrigatória nos treinos completos em GPU.')
    torch.backends.cuda.matmul.allow_tf32 = settings['tf32']
    model = build_model(name, config).to(device)
    optimizer = make_optimizer(model, settings, fused=settings['fused'] and device.type == 'cuda')
    scaler = torch.amp.GradScaler('cuda', enabled=precision == 'fp16')
    path = work / FILES[name]
    total, active = parameter_counts(model)
    identity = dict(name=name, config=config, settings=settings, precision=precision,
                    train_sha256=sha256(cache / 'train_ids.npy'), val_sha256=sha256(cache / 'val_ids.npy'),
                    tokenizer_sha256=sha256(data_dir / 'tokenizer_16k/tokenizer.json'),
                    total_steps=total_steps, tokens_budget=total_steps * batch * context)
    step, history, training_seconds, wall_seconds, peak = 0, [], 0., 0., 0.
    if path.exists():
        ck = torch.load(path, map_location='cpu', weights_only=True)
        if ck.get('identity') != identity:
            raise ValueError(f'{path}: configuração ou dados diferentes; escolha outra pasta de execução.')
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        scaler.load_state_dict(ck['scaler'])
        step, history = ck['step'], ck['history']
        training_seconds, wall_seconds = ck['training_seconds'], ck['wall_seconds']
        peak = ck['peak_memory_gib']
        for block, counts in zip(model.trf_blocks, ck['expert_counts']):
            block.ff.expert_counts.copy_(counts)
        random.setstate(ck['python_rng'])
        np.random.set_state((ck['numpy_rng'][0], ck['numpy_rng'][1].numpy().astype(np.uint32),
                             *ck['numpy_rng'][2:]))
        torch.set_rng_state(ck['cpu_rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(ck['cuda_rng'])
        del ck
    if step >= total_steps:
        print(f'{name}: completo; checkpoint preservado.', flush=True)
        return path
    forward_model = torch.compile(model) if settings['compile'] else model
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    interval = max(1, math.ceil(total_steps * settings['eval_ratio']))
    sync(device)
    segment = time.perf_counter()

    def save():
        nonlocal wall_seconds, segment
        sync(device)
        wall_seconds += time.perf_counter() - segment
        rng = np.random.get_state()
        payload = dict(format_version=1, name=name, config=config, identity=identity,
                       model=model.state_dict(), optimizer=optimizer.state_dict(), scaler=scaler.state_dict(),
                       scheduler=dict(next_step=step, total_steps=total_steps,
                                      next_lr=lr_at(min(step, total_steps - 1), total_steps, settings)),
                       step=step, epoch=step // batches_per_epoch, batch_idx=step % batches_per_epoch,
                       tokens_seen=step * batch * context, history=history,
                       training_seconds=training_seconds, wall_seconds=wall_seconds,
                       peak_memory_gib=peak,
                       expert_counts=[b.ff.expert_counts.cpu() for b in model.trf_blocks if hasattr(b.ff, 'expert_counts')],
                       python_rng=random.getstate(), numpy_rng=(rng[0], torch.tensor(rng[1].astype(np.int64)), *rng[2:]),
                       cpu_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else [])
        torch.save(payload, str(path) + '.tmp')
        os.replace(str(path) + '.tmp', path)
        write_history(work / LOGS[name], history)
        segment = time.perf_counter()

    while step < total_steps:
        epoch, offset = divmod(step, batches_per_epoch)
        batches = loader(train_ids, context, batch, settings['seed'] + epoch,
                         pin=settings['pin_memory'] and device.type == 'cuda', start_batch=offset)
        for x, y in batches:
            for group in optimizer.param_groups:
                group['lr'] = lr_at(step, total_steps, settings)
            sync(device)
            start = time.perf_counter()
            train_step(forward_model, optimizer, scaler, x, y, device, precision,
                       config.get('aux_loss_coef', 0.0), settings['gradient_clip'])
            sync(device)
            training_seconds += time.perf_counter() - start
            step += 1
            if device.type == 'cuda':
                peak = max(peak, torch.cuda.max_memory_allocated(device) / 1024**3)
            if step % interval == 0 or step == total_steps:
                train_loss = evaluate_loader(model, loader(train_ids, context, batch, pin=False), device,
                                             precision, settings['eval_train_batches'])
                val_loss = evaluate_loader(model, loader(val_ids, context, batch, shuffle=False, pin=False), device, precision)
                row = dict(step=step, tokens=step * batch * context, train_loss=train_loss,
                           val_loss=val_loss, perplexity=math.exp(val_loss), total_params=total, active_params=active,
                           tokens_per_second=step * batch * context / training_seconds,
                           peak_memory_gib=peak, wall_seconds=wall_seconds + time.perf_counter() - segment)
                for i, block in enumerate(model.trf_blocks):
                    if hasattr(block.ff, 'expert_counts'):
                        counts = block.ff.expert_counts
                        for e, value in enumerate(counts / counts.sum().clamp_min(1)):
                            row[f'L{i}_E{e}'] = value.item()
                        counts.zero_()
                history.append(row)
                write_history(work / LOGS[name], history)
                print(f'{name}: {step}/{total_steps}; val_loss={val_loss:.5f}', flush=True)
            if step % settings['checkpoint_freq'] == 0 or step == total_steps:
                save()
    write_json(work / f'{name}_run.json', dict(identity=identity, total_params=total, active_params=active,
               training_seconds=training_seconds, wall_seconds=wall_seconds, peak_memory_gib=peak,
               precision=precision, tokens_seen=step * batch * context,
               dropped_tokens_per_epoch=int(len(train_ids) - 1 - batches_per_epoch * batch * context)))
    return path
