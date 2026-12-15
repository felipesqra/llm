"""NLL, perplexidade, bits por byte e amostragem autoregressiva."""
import math
from pathlib import Path

import torch
from torch.nn import functional as F


@torch.inference_mode()
def evaluate_text(model, tokenizer, path, batch_size=8):
    """Todos os tokens, inclusive o último bloco parcial, pontuados uma vez.

    UTF-8 original sem normalização; blocos não sobrepostos; EOT anteposto.
    Mesmo protocolo de GPT2_llm_final_analysis.ipynb.
    """
    if batch_size < 1:
        raise ValueError('batch_size deve ser positivo.')
    raw = Path(path).read_bytes()
    ids = tokenizer.encode(raw.decode('utf-8'), add_special_tokens=False).ids
    if not raw or not ids:
        raise ValueError('O arquivo de avaliação está vazio.')
    eot = tokenizer.token_to_id('<|endoftext|>')
    if eot is None:
        raise ValueError('Tokenizador sem EOT.')
    context = model.pos_emb.num_embeddings
    device = next(model.parameters()).device
    stream = torch.tensor([eot] + ids, dtype=torch.long)
    nll, count = 0.0, 0
    was_training = model.training
    model.eval()
    try:
        for start in range(0, len(ids), context * batch_size):
            positions = range(start, min(start + context * batch_size, len(ids)), context)
            windows = [stream[s:s + context + 1] for s in positions]
            lengths = [len(w) - 1 for w in windows]
            batch = torch.full((len(windows), context + 1), eot, dtype=torch.long)
            for i, w in enumerate(windows):
                batch[i, :len(w)] = w
            x, y = batch[:, :-1].to(device), batch[:, 1:].to(device)
            logits = model(x).float()
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction='none').view_as(y)
            mask = torch.arange(context, device=device)[None, :] < torch.tensor(lengths, device=device)[:, None]
            nll += loss[mask].double().sum().item()
            count += sum(lengths)
    finally:
        model.train(was_training)
    assert count == len(ids)
    return dict(tokens=count, bytes=len(raw), nll=nll, loss=nll / count,
                perplexity=math.exp(nll / count), bpb=nll / (len(raw) * math.log(2)))


@torch.inference_mode()
def generate(model, tokenizer, prompt, seed=123, temperature=.3, top_k=40,
             max_new_tokens=100):
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not ids:
        raise ValueError('Prompt vazio.')
    x = torch.tensor([ids], dtype=torch.long, device=device)
    model.eval()
    for _ in range(max_new_tokens):
        logits = model(x[:, -model.pos_emb.num_embeddings:])[:, -1, :]
        logits = logits.float() / temperature
        threshold = torch.topk(logits, min(top_k, logits.shape[-1])).values[..., -1:]
        logits = logits.masked_fill(logits < threshold, -torch.inf)
        token = torch.multinomial(logits.softmax(-1), 1)
        if token.item() == tokenizer.token_to_id('<|endoftext|>'):
            break
        x = torch.cat((x, token), dim=1)
    return tokenizer.decode(x[0, len(ids):].tolist(), skip_special_tokens=False)
