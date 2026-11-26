"""Decoder-only Transformer for the unchanged next-token objective."""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F


@dataclass(frozen=True, slots=True)
class ModelConfig:
    vocabulary: int
    context: int = 192
    width: int = 512
    layers: int = 8
    heads: int = 8
    expansion: int = 4

    def __post_init__(self) -> None:
        if min(self.vocabulary, self.context, self.width, self.layers, self.heads, self.expansion) < 1:
            raise ValueError('model dimensions must be positive')
        if self.width % self.heads:
            raise ValueError('model width must be divisible by the number of heads')


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.heads = config.heads
        self.head_dim = config.width // config.heads
        self.ln_attention = nn.LayerNorm(config.width)
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.attention_out = nn.Linear(config.width, config.width, bias=False)
        self.ln_mlp = nn.LayerNorm(config.width)
        self.mlp = nn.Sequential(nn.Linear(config.width, config.width * config.expansion, bias=False),
                                 nn.GELU(approximate='tanh'),
                                 nn.Linear(config.width * config.expansion, config.width, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        qkv = self.qkv(self.ln_attention(x))
        q, k, v = qkv.view(batch, length, 3, self.heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        encoded = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.attention_out(encoded.transpose(1, 2).reshape(batch, length, -1))
        return x + self.mlp(self.ln_mlp(x))


class Decoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token = nn.Embedding(config.vocabulary, config.width)
        self.position = nn.Embedding(config.context, config.width)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.layers))
        self.norm = nn.LayerNorm(config.width)
        for module in self.modules():
            if isinstance(module, (nn.Embedding, nn.Linear)):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
        std = 0.02 / (2 * config.layers) ** 0.5
        for layer in self.layers:
            nn.init.normal_(layer.attention_out.weight, mean=0.0, std=std)
            nn.init.normal_(layer.mlp[-1].weight, mean=0.0, std=std)

    def hidden(self, ids: torch.Tensor, *, patch: tuple[int, Callable] | None = None) -> torch.Tensor:
        return self.norm(self.residual(ids, patch=patch))

    def residual(self, ids: torch.Tensor, *, through: int | None = None,
                 patch: tuple[int, Callable] | None = None) -> torch.Tensor:
        if ids.ndim != 2 or not 0 < ids.shape[1] <= self.config.context:
            raise ValueError('expected a nonempty [batch, time] tensor inside the context limit')
        x = self.token(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))
        for index, layer in enumerate(self.layers):
            x = layer(x)
            if patch is not None and index == patch[0]:
                x = patch[1](x)
            if index == through:
                break
        return x

    def forward(self, ids: torch.Tensor, *, patch: tuple[int, Callable] | None = None) -> torch.Tensor:
        return F.linear(self.hidden(ids, patch=patch), self.token.weight)
