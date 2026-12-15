"""Arquivos, identificação de checkpoints e configuração do ambiente."""
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from .models import CONFIGS, FILES, build_model


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    os.replace(tmp, path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model(path, device='cpu', name=None):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if name is None:
        name = ck.get('name') or next((n for n, f in FILES.items()
                                      if Path(path).name == f), None)
    if name not in CONFIGS:
        raise ValueError('Informe --model para um checkpoint com nome personalizado.')
    config = ck.get('config', ck.get('schedule', {}).get('config', CONFIGS[name]))
    model = build_model(name, config)
    state = ck['model']
    # A máscara não tem parâmetros; SDPA não a usa. Normaliza buffers legados/lazy.
    for key, value in model.state_dict().items():
        if key.endswith('.att.mask'):
            state[key] = value
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), name, config


def check_manifest(checkpoint, manifest):
    entries = json.loads(Path(manifest).read_text())['checkpoints']
    entry = next((e for e in entries if e['file'] == Path(checkpoint).name), None)
    if entry is None or entry['sha256'] != sha256(checkpoint):
        raise ValueError('SHA-256 não confere com o manifesto registrado.')
    return entry
