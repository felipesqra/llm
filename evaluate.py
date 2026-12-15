#!/usr/bin/env python3
"""Avalia um texto UTF-8 com um checkpoint registrado, sem treino."""
import argparse
import json
from pathlib import Path
import sys

import torch
from tokenizers import Tokenizer

from gpt2.evaluation import evaluate_text
from gpt2.io import check_manifest, load_model, sha256, write_json
from gpt2.models import CONFIGS


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ['run']:
        from run_experiments import main as run_experiments
        return run_experiments(argv[1:], prog='evaluate.py run')

    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog='Para reproduzir os experimentos, use evaluate.py run --help.',
    )
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--text', required=True, type=Path)
    parser.add_argument('--tokenizer', required=True, type=Path)
    parser.add_argument('--model', choices=CONFIGS)
    parser.add_argument('--manifest', type=Path, help='Confere o SHA-256 antes de avaliar.')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args(argv)
    if args.manifest:
        entry = check_manifest(args.checkpoint, args.manifest)
        if entry.get('tokenizer_sha256') and entry['tokenizer_sha256'] != sha256(args.tokenizer):
            raise ValueError('Tokenizador diferente do registrado.')
    model, name, config = load_model(args.checkpoint, args.device, args.model)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    if tokenizer.get_vocab_size() != config['vocab_size']:
        raise ValueError('Vocabulário do tokenizador incompatível com o checkpoint.')
    result = dict(model=name, checkpoint_sha256=sha256(args.checkpoint),
                  tokenizer_sha256=sha256(args.tokenizer), text_sha256=sha256(args.text),
                  protocol='utf8_eot_blocos_nao_sobrepostos_v1',
                  **evaluate_text(model, tokenizer, args.text, args.batch_size))
    if args.output:
        write_json(args.output, result)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
