"""Arquiteturas dos notebooks originais, com as mesmas chaves de state_dict."""
import torch
from torch import nn
from torch.nn import functional as F

class MultiHeadAttention(nn.Module):

    def __init__(self, d_in, d_out, context_length, dropout, num_heads, qkv_bias=False):
        super().__init__()
        assert d_out % num_heads == 0
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer('mask', torch.triu(torch.ones(context_length, context_length), diagonal=1))

    def forward(self, x):
        b, num_tokens, d_in = x.shape
        keys = self.W_key(x)
        queries = self.W_query(x)
        values = self.W_value(x)
        keys = keys.view(b, num_tokens, self.num_heads, self.head_dim)
        values = values.view(b, num_tokens, self.num_heads, self.head_dim)
        queries = queries.view(b, num_tokens, self.num_heads, self.head_dim)
        keys = keys.transpose(1, 2)
        queries = queries.transpose(1, 2)
        values = values.transpose(1, 2)
        attn_scores = queries @ keys.transpose(2, 3)
        mask_bool = self.mask.bool()[:num_tokens, :num_tokens]
        attn_scores.masked_fill_(mask_bool, -torch.inf)
        attn_weights = torch.softmax(attn_scores / keys.shape[-1] ** 0.5, dim=-1)
        attn_weights = self.dropout(attn_weights)
        context_vec = (attn_weights @ values).transpose(1, 2)
        context_vec = context_vec.contiguous().view(b, num_tokens, self.d_out)
        context_vec = self.out_proj(context_vec)
        return context_vec

class MultiHeadAttentionSDPA(MultiHeadAttention):

    def forward(self, x):
        b, t, _ = x.shape
        q = self.W_query(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_key(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_value(x).view(b, t, self.num_heads, self.head_dim).transpose(1, 2)
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=self.dropout.p if self.training else 0.0)
        return self.out_proj(context.transpose(1, 2).contiguous().view(b, t, self.d_out))

def enable_sdpa(model):
    for block in model.trf_blocks:
        block.att.__class__ = MultiHeadAttentionSDPA
    return model

class LayerNorm(nn.Module):

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-05
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x):
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        norm_x = (x - mean) / torch.sqrt(var + self.eps)
        return self.scale * norm_x + self.shift

class VanillaFeedForward(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(GPT_CONFIG['emb_dim'], 4 * GPT_CONFIG['emb_dim']), nn.GELU(approximate='tanh'), nn.Linear(4 * GPT_CONFIG['emb_dim'], GPT_CONFIG['emb_dim']))

    def forward(self, x):
        return self.layers(x)

class VanillaTransformerBlock(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        self.att = MultiHeadAttention(d_in=GPT_CONFIG['emb_dim'], d_out=GPT_CONFIG['emb_dim'], context_length=GPT_CONFIG['context_length'], dropout=GPT_CONFIG['drop_rate'], num_heads=GPT_CONFIG['n_heads'], qkv_bias=GPT_CONFIG['qkv_bias'])
        self.ff = VanillaFeedForward(GPT_CONFIG)
        self.norm1 = LayerNorm(GPT_CONFIG['emb_dim'])
        self.norm2 = LayerNorm(GPT_CONFIG['emb_dim'])
        self.drop_shortcut = nn.Dropout(GPT_CONFIG['drop_rate'])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x

class VanillaGPTModel(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        self.tok_emb = nn.Embedding(GPT_CONFIG['vocab_size'], GPT_CONFIG['emb_dim'])
        self.pos_emb = nn.Embedding(GPT_CONFIG['context_length'], GPT_CONFIG['emb_dim'])
        self.drop_emb = nn.Dropout(GPT_CONFIG['drop_rate'])
        self.trf_blocks = nn.Sequential(*[VanillaTransformerBlock(GPT_CONFIG) for _ in range(GPT_CONFIG['n_layers'])])
        self.final_norm = LayerNorm(GPT_CONFIG['emb_dim'])
        self.out_head = nn.Linear(GPT_CONFIG['emb_dim'], GPT_CONFIG['vocab_size'], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits

class Router(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        self.gate = nn.Linear(GPT_CONFIG['emb_dim'], GPT_CONFIG['num_experts'], bias=False)
        self.top_k = GPT_CONFIG['top_k']

    def forward(self, x):
        router_logits = self.gate(x)
        router_probs = torch.softmax(router_logits.float(), dim=-1)
        top_k_probs, top_k_indices = torch.topk(router_probs, self.top_k, dim=-1)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)
        return (router_probs, top_k_probs, top_k_indices)

class MixtureOfExperts(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        self.num_experts = GPT_CONFIG['num_experts']
        self.top_k = GPT_CONFIG['top_k']
        self.router = Router(GPT_CONFIG)
        self.experts = nn.ModuleList([MoEFeedForward(GPT_CONFIG) for _ in range(self.num_experts)])
        self.register_buffer('expert_counts', torch.zeros(self.num_experts), persistent=False)

    def forward(self, x):
        batch_size, seq_len, emb_dim = x.shape
        x_flat = x.reshape(-1, emb_dim)
        router_probs, top_k_probs, top_k_indices = self.router(x_flat)
        output = torch.zeros_like(x_flat)
        for expert_id, expert in enumerate(self.experts):
            token_indices, top_k_positions = torch.where(top_k_indices == expert_id)
            if token_indices.numel() == 0:
                continue
            expert_input = x_flat[token_indices]
            expert_output = expert(expert_input)
            weights = top_k_probs[token_indices, top_k_positions].unsqueeze(-1)
            weighted_output = (expert_output * weights).to(output.dtype)
            output.index_add_(0, token_indices, weighted_output)
        assignments = torch.nn.functional.one_hot(top_k_indices, num_classes=self.num_experts).float()
        expert_fraction = assignments.mean(dim=(0, 1))
        if self.training:
            self.expert_counts.add_(assignments.detach().sum(dim=(0, 1)))
        mean_router_probs = router_probs.mean(dim=0)
        aux_loss = self.num_experts * (expert_fraction * mean_router_probs).sum()
        output = output.reshape(batch_size, seq_len, emb_dim)
        return (output, aux_loss)

class MoEFeedForward(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        emb_dim = GPT_CONFIG['emb_dim']
        hidden_dim = GPT_CONFIG['expert_hidden_dim']
        self.layers = nn.Sequential(nn.Linear(emb_dim, hidden_dim), nn.GELU(approximate='tanh'), nn.Linear(hidden_dim, emb_dim))

    def forward(self, x):
        return self.layers(x)

class MoETransformerBlock(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        self.att = MultiHeadAttention(d_in=GPT_CONFIG['emb_dim'], d_out=GPT_CONFIG['emb_dim'], context_length=GPT_CONFIG['context_length'], dropout=GPT_CONFIG['drop_rate'], num_heads=GPT_CONFIG['n_heads'], qkv_bias=GPT_CONFIG['qkv_bias'])
        self.ff = MixtureOfExperts(GPT_CONFIG)
        self.norm1 = LayerNorm(GPT_CONFIG['emb_dim'])
        self.norm2 = LayerNorm(GPT_CONFIG['emb_dim'])
        self.drop_shortcut = nn.Dropout(GPT_CONFIG['drop_rate'])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        shortcut = x
        x = self.norm2(x)
        x, aux_loss = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return (x, aux_loss)

class MoEGPTModel(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        self.tok_emb = nn.Embedding(GPT_CONFIG['vocab_size'], GPT_CONFIG['emb_dim'])
        self.pos_emb = nn.Embedding(GPT_CONFIG['context_length'], GPT_CONFIG['emb_dim'])
        self.drop_emb = nn.Dropout(GPT_CONFIG['drop_rate'])
        self.trf_blocks = nn.ModuleList([MoETransformerBlock(GPT_CONFIG) for _ in range(GPT_CONFIG['n_layers'])])
        self.final_norm = LayerNorm(GPT_CONFIG['emb_dim'])
        self.out_head = nn.Linear(GPT_CONFIG['emb_dim'], GPT_CONFIG['vocab_size'], bias=False)

    def forward(self, in_idx, return_aux=False):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        aux_losses = []
        for block in self.trf_blocks:
            x, aux_loss = block(x)
            aux_losses.append(aux_loss)
        aux_loss = torch.stack(aux_losses).mean()
        x = self.final_norm(x)
        logits = self.out_head(x)
        if return_aux:
            return (logits, aux_loss)
        return logits

class RMSNorm(nn.Module):

    def __init__(self, emb_dim):
        super().__init__()
        self.eps = 1e-05
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x):
        rms = torch.sqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        norm_x = (x.float() / rms).to(x.dtype)
        return self.scale * norm_x

class ModernFeedForward(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        emb_dim = GPT_CONFIG['emb_dim']
        hidden_dim = GPT_CONFIG['ffn_hidden_dim']
        self.gate_proj = nn.Linear(emb_dim, hidden_dim)
        self.up_proj = nn.Linear(emb_dim, hidden_dim)
        self.down_proj = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x):
        gate = torch.nn.functional.silu(self.gate_proj(x))
        up = self.up_proj(x)
        return self.down_proj(gate * up)

class ModernTransformerBlock(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        self.att = MultiHeadAttention(d_in=GPT_CONFIG['emb_dim'], d_out=GPT_CONFIG['emb_dim'], context_length=GPT_CONFIG['context_length'], dropout=GPT_CONFIG['drop_rate'], num_heads=GPT_CONFIG['n_heads'], qkv_bias=GPT_CONFIG['qkv_bias'])
        self.ff = ModernFeedForward(GPT_CONFIG)
        self.norm1 = RMSNorm(GPT_CONFIG['emb_dim'])
        self.norm2 = RMSNorm(GPT_CONFIG['emb_dim'])
        self.drop_shortcut = nn.Dropout(GPT_CONFIG['drop_rate'])

    def forward(self, x):
        shortcut = x
        x = self.norm1(x)
        x = self.att(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        shortcut = x
        x = self.norm2(x)
        x = self.ff(x)
        x = self.drop_shortcut(x)
        x = x + shortcut
        return x

class ModernGPTModel(nn.Module):

    def __init__(self, GPT_CONFIG):
        super().__init__()
        self.tok_emb = nn.Embedding(GPT_CONFIG['vocab_size'], GPT_CONFIG['emb_dim'])
        self.pos_emb = nn.Embedding(GPT_CONFIG['context_length'], GPT_CONFIG['emb_dim'])
        self.drop_emb = nn.Dropout(GPT_CONFIG['drop_rate'])
        self.trf_blocks = nn.Sequential(*[ModernTransformerBlock(GPT_CONFIG) for _ in range(GPT_CONFIG['n_layers'])])
        self.final_norm = RMSNorm(GPT_CONFIG['emb_dim'])
        self.out_head = nn.Linear(GPT_CONFIG['emb_dim'], GPT_CONFIG['vocab_size'], bias=False)

    def forward(self, in_idx):
        batch_size, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = tok_embeds + pos_embeds
        x = self.drop_emb(x)
        x = self.trf_blocks(x)
        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits
BASE = dict(vocab_size=16000, context_length=256, emb_dim=256, n_heads=4, n_layers=4, drop_rate=0.1, qkv_bias=False)
CONFIGS = {'vanilla': BASE, 'moe_active': dict(BASE, num_experts=8, top_k=2, expert_hidden_dim=510, aux_loss_coef=0.01), 'moe_total': dict(BASE, num_experts=8, top_k=2, expert_hidden_dim=127, aux_loss_coef=0.01), 'rmsnorm_swiglu': dict(BASE, ffn_hidden_dim=683)}
CLASSES = {'vanilla': VanillaGPTModel, 'moe_active': MoEGPTModel, 'moe_total': MoEGPTModel, 'rmsnorm_swiglu': ModernGPTModel}
FILES = {'vanilla': 'checkpoint_vanilla_optimized.pt', 'moe_active': 'moe_active.pt', 'moe_total': 'moe_total.pt', 'rmsnorm_swiglu': 'checkpoint_rmsnorm_swiglu.pt'}
LOGS = {'vanilla': 'vanilla_optimized_losses.csv', 'moe_active': 'moe_active.csv', 'moe_total': 'moe_total.csv', 'rmsnorm_swiglu': 'rmsnorm_swiglu_losses.csv'}

class NativeLayerNorm(LayerNorm):
    """LayerNorm nativa preservando scale/shift dos checkpoints existentes."""

    def forward(self, x):
        return F.layer_norm(x, (x.shape[-1],), self.scale, self.shift, self.eps)


class BookGELU(nn.Module):
    def forward(self, x):
        return 0.5 * x * (1 + torch.tanh((2 / torch.pi) ** 0.5 *
                                       (x + 0.044715 * x.pow(3))))


class LazyAttention(MultiHeadAttention):
    def forward(self, x):
        t = x.shape[1]
        # O buffer mantém a chave de state_dict usada pelos modelos originais.
        if self.mask.shape != (t, t) or self.mask.device != x.device:
            self.mask = torch.triu(torch.ones(t, t, device=x.device), diagonal=1)
        return super().forward(x)


def build_model(name, config=None, sdpa=True, native=True, lazy_mask=False):
    model = CLASSES[name](dict(CONFIGS[name] if config is None else config))
    for module in list(model.modules()):
        if isinstance(module, LayerNorm) and native:
            module.__class__ = NativeLayerNorm
        if isinstance(module, MultiHeadAttention) and lazy_mask:
            module.__class__ = LazyAttention
            module.mask = torch.empty(0)
    if not native:
        for module in model.modules():
            if isinstance(module, nn.Sequential):
                for i, child in enumerate(module):
                    if isinstance(child, nn.GELU):
                        module[i] = BookGELU()
    return enable_sdpa(model) if sdpa else model


def parameter_counts(model):
    total = sum(p.numel() for p in model.parameters())
    active = total
    for block in model.trf_blocks:
        if isinstance(block.ff, MixtureOfExperts):
            active -= (block.ff.num_experts - block.ff.top_k) * sum(
                p.numel() for p in block.ff.experts[0].parameters())
    return total, active
