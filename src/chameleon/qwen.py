"""Qwen3 and dense GPT stages with deterministic module seeds."""
import hashlib
import math
from dataclasses import dataclass, field

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class QwenConfig:
    vocab_size: int
    hidden_size: int
    num_layers: int
    num_heads: int
    ffn: int
    groups: int
    kv: int
    global_batch_size: int
    cache: str
    train_iters: int
    eps: float
    sequence_length: int = 2048
    micro_batch_size: int = 1
    seed: int = 1234
    dropout: float = .1
    recompute: bool = False
    per_token: bool = False
    lr_decay_iters: int = 0
    init_std: float = .02
    # A cache path is operational; the digest identifies its contents.
    cache_digest: str = ""
    family: str = field(default="qwen3", init=False)
    chain: bool = False
    sample_cycle: int = 0
    rope_theta = 1000000.
    qk_layernorm = True


@dataclass(frozen=True)
class GPTConfig(QwenConfig):
    family: str = field(default="gpt3", init=False)
    rope_theta = None
    qk_layernorm = False

    def __post_init__(self):
        if (self.groups != self.num_heads or self.num_heads*self.kv != self.hidden_size
                or self.ffn != 4*self.hidden_size):
            raise ValueError("dense GPT requires full-width MHA and a 4h FFN")


class GPTEmbedding(nn.Embedding):
    """Keep both learned tables in the first stage's single ownership unit."""

    def __init__(self, c):
        super().__init__(c.vocab_size, c.hidden_size)
        self.position_weight = nn.Parameter(torch.empty(c.sequence_length, c.hidden_size))
        self.dropout = c.dropout

    def forward(self, tokens):
        positions = torch.arange(tokens.size(-1), device=tokens.device)
        x = super().forward(tokens) + F.embedding(positions, self.position_weight)
        return F.dropout(x, self.dropout, self.training)


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.q = nn.Linear(c.hidden_size, c.num_heads*c.kv, bias=False)
        self.k = nn.Linear(c.hidden_size, c.groups*c.kv, bias=False)
        self.v = nn.Linear(c.hidden_size, c.groups*c.kv, bias=False)
        self.o = nn.Linear(c.num_heads*c.kv, c.hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(c.kv, eps=c.eps) if c.qk_layernorm else nn.Identity()
        self.k_norm = nn.RMSNorm(c.kv, eps=c.eps) if c.qk_layernorm else nn.Identity()

    def rotate(self, x):
        c = self.c
        freq = c.rope_theta ** (-torch.arange(0, c.kv, 2, device=x.device, dtype=torch.float32)/c.kv)
        ang = torch.outer(torch.arange(x.size(2), device=x.device), freq).repeat(1, 2)
        a, b = x.chunk(2, dim=-1)
        return (x.float()*ang.cos() + torch.cat((-b, a), -1).float()*ang.sin()).to(x.dtype)

    def core(self, q, k, v):
        n = self.c.num_heads // self.c.groups
        if n > 1:
            k, v = k.repeat_interleave(n, 1), v.repeat_interleave(n, 1)
        score = q @ k.transpose(-1,-2) / math.sqrt(self.c.kv)
        mask = torch.ones(score.shape[-2:], device=q.device, dtype=torch.bool).triu(1)
        probs = score.float().masked_fill(mask, -torch.inf).softmax(-1).to(v.dtype)
        return F.dropout(probs, self.c.dropout, self.training) @ v

    def forward(self, x):
        def heads(linear):
            return linear(x).reshape(*x.shape[:2], -1, self.c.kv).transpose(1, 2)
        q, k = self.q_norm(heads(self.q)), self.k_norm(heads(self.k))
        if self.c.rope_theta is not None:
            q, k = self.rotate(q), self.rotate(k)
        v = heads(self.v)
        out = self.core(q,k,v)
        return self.o(out.transpose(1, 2).reshape(*x.shape[:2], -1))


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        norm = nn.LayerNorm if c.family == "gpt3" else nn.RMSNorm
        self.input_norm = norm(c.hidden_size, eps=c.eps)
        self.post_norm = norm(c.hidden_size, eps=c.eps)
        self.attention = Attention(c)
        self.gate = None if c.family == "gpt3" else nn.Linear(c.hidden_size, c.ffn, bias=False)
        self.up = nn.Linear(c.hidden_size, c.ffn, bias=False)
        self.down = nn.Linear(c.ffn, c.hidden_size, bias=False)

    def forward(self, x):
        if self.training and self.c.recompute:
            return checkpoint(self._block, x, use_reentrant=False)
        return self._block(x)

    def _block(self, x):
        x = x + F.dropout(self.attention(self.input_norm(x)), self.c.dropout, self.training)
        h = self.post_norm(x)
        ff = F.gelu(self.up(h), approximate="none") if self.gate is None else F.silu(self.gate(h)) * self.up(h)
        return x + F.dropout(self.down(ff), self.c.dropout, self.training)


class QwenStage(nn.Module):
    def __init__(self, config, modules, device, dtype, initialize=True):
        super().__init__()
        self.config, self.module_ids = config, tuple(modules)
        c = config
        with torch.device("meta"):
            for name in self.module_ids:
                if name.startswith("blocks."):
                    if not hasattr(self, "blocks"):
                        self.blocks = nn.ModuleDict()
                    self.blocks[name.split(".")[1]] = Block(c)
                elif name == "embedding":
                    self.embedding = GPTEmbedding(c) if c.family == "gpt3" else nn.Embedding(c.vocab_size, c.hidden_size)
                elif name == "lm_head":
                    self.lm_head = nn.Linear(c.hidden_size, c.vocab_size, bias=False)
                elif name == "final_norm":
                    norm = nn.LayerNorm if c.family == "gpt3" else nn.RMSNorm
                    self.final_norm = norm(c.hidden_size, eps=c.eps)
                else:
                    raise ValueError(name)
        self.to(dtype=dtype)
        if initialize and torch.device(device).type != "meta":
            self.to_empty(device=device)
            for name, p in self.named_parameters():
                seed = int.from_bytes(hashlib.sha256(f"{c.seed}:{name}".encode()).digest()[:8], "big")
                gen = torch.Generator(device=device).manual_seed(seed)
                with torch.no_grad():
                    if p.ndim == 1:
                        p.fill_(0 if name.endswith(".bias") else 1)
                    else:
                        std = c.init_std / (math.sqrt(2*c.num_layers) if name.endswith(("attention.o.weight","down.weight")) else 1)
                        initial = torch.empty_like(p, dtype=torch.float32).normal_(0, std, generator=gen)
                        p.copy_(initial)
                        del initial

    def forward(self, x, sample_ids=()):
        for name in self.module_ids:
            module = self.get_submodule(name)
            if self.config.dropout and (name.startswith("blocks.") or isinstance(module, GPTEmbedding)):
                devices = [x.device.index] if x.is_cuda else []
                with torch.random.fork_rng(devices=devices):
                    seed = int.from_bytes(hashlib.sha256(f"{self.config.seed}:{name}:{tuple(sample_ids)}".encode()).digest()[:8], "big")
                    (torch.cuda.default_generators[x.device.index] if x.is_cuda else torch.default_generator).manual_seed(seed)
                    x = module(x)
            else:
                x = module(x)
        return x
