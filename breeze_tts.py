#!/usr/bin/env python3
"""Standalone MLX inference for Breeze-TTS-2 in one file.

Self-contained port of mlx_audio's ``breeze_tts`` model plus everything it
pulled in from elsewhere in mlx_audio (Qwen3 / Llama blocks, KV cache, RoPE,
sampler, the Qwen3-TTS codec decoder and the Mimi-based codec encoder).

Dependencies: mlx, numpy, tokenizers. ``miniaudio`` is only needed to read
non-WAV or non-24 kHz reference audio for voice cloning.

Examples:
    # voice design
    python breeze_tts.py --model Breeze-TTS-2-mlx \
        --text "Welcome aboard. Your journey begins now." \
        --instruct "A warm, thoughtful young woman with a clear voice." \
        --cfg-scale 4 -o out.wav

    # voice clone
    python breeze_tts.py --model Breeze-TTS-2-mlx \
        --ref-audio ref.wav --ref-text "Exact transcript of ref.wav." \
        --text "(sigh) It is good to hear your voice again." -o clone.wav

Python API:
    from breeze_tts import load
    model = load("Breeze-TTS-2-mlx")
    audio = model.generate("Hello!", instruct="A bright voice.", cfg_scale=4)
    # audio: 1-D float32 mx.array at model.sample_rate (24 kHz)
"""

import argparse
import json
import math
import re
import time
import wave
from functools import partial
from pathlib import Path
from typing import Optional, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

# =============================================================================
# Shared building blocks: masks, KV cache, RoPE, sampling
# =============================================================================


def create_causal_mask(n: int, offset: int = 0, window_size: Optional[int] = None):
    rinds = mx.arange(offset + n)
    linds = mx.arange(offset, offset + n) if offset else rinds
    linds, rinds = linds[:, None], rinds[None]
    mask = linds >= rinds
    if window_size is not None:
        mask = mask & (linds < rinds + window_size)
    return mask


class KVCache:
    step = 256

    def __init__(self):
        self.keys = None
        self.values = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        prev = self.offset
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            B, n_kv, _, kd = keys.shape
            vd = values.shape[3]
            n_steps = (self.step + keys.shape[2] - 1) // self.step
            new_k = mx.zeros((B, n_kv, n_steps * self.step, kd), keys.dtype)
            new_v = mx.zeros((B, n_kv, n_steps * self.step, vd), values.dtype)
            if self.keys is not None:
                if prev % self.step != 0:
                    self.keys = self.keys[..., :prev, :]
                    self.values = self.values[..., :prev, :]
                self.keys = mx.concatenate([self.keys, new_k], axis=2)
                self.values = mx.concatenate([self.values, new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
        self.offset += keys.shape[2]
        self.keys[..., prev : self.offset, :] = keys
        self.values[..., prev : self.offset, :] = values
        return self.keys[..., : self.offset, :], self.values[..., : self.offset, :]


def causal_mask_for(h: mx.array):
    """Mask for a causal stack driven by a KV cache: 'causal' for prefill, None per step."""
    return None if h.shape[1] == 1 else "causal"


class Llama3RoPE(nn.Module):
    def __init__(self, dims: int, base: float, scaling_config: dict):
        super().__init__()
        self.dims = dims
        factor = scaling_config["factor"]
        low = scaling_config.get("low_freq_factor", 1.0)
        high = scaling_config.get("high_freq_factor", 4.0)
        old_ctx = scaling_config.get("original_max_position_embeddings", 8192)
        low_wavelen, high_wavelen = old_ctx / low, old_ctx / high
        freqs = base ** (mx.arange(0, dims, 2) / dims)
        wavelens = 2 * mx.pi * freqs
        freqs = mx.where(wavelens > low_wavelen, freqs * factor, freqs)
        is_medium = (wavelens > high_wavelen) & (wavelens < low_wavelen)
        smooth = (old_ctx / wavelens - low) / (high - low)
        smooth_freqs = freqs / ((1 - smooth) / factor + smooth)
        self._freqs = mx.where(is_medium, smooth_freqs, freqs)

    def __call__(self, x, offset: int = 0):
        return mx.fast.rope(
            x, self.dims, traditional=False, base=None, scale=1.0,
            offset=offset, freqs=self._freqs,
        )


def make_rope(dims: int, base: float, scaling: Optional[dict] = None):
    rope_type = (scaling or {}).get("type") or (scaling or {}).get("rope_type", "default")
    if rope_type == "llama3":
        return Llama3RoPE(dims, base, scaling)
    if rope_type in ("default", "linear"):
        scale = 1 / scaling["factor"] if rope_type == "linear" else 1.0
        return nn.RoPE(dims, traditional=False, base=base, scale=scale)
    raise ValueError(f"Unsupported rope type: {rope_type}")


@partial(mx.compile, shapeless=True)
def swiglu(gate, x):
    return nn.silu(gate) * x


@partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)
def apply_top_k(logprobs: mx.array, top_k: int) -> mx.array:
    if top_k >= logprobs.shape[-1]:
        return logprobs
    mask_idx = mx.argpartition(-logprobs, kth=top_k - 1, axis=-1)[..., top_k:]
    return mx.put_along_axis(
        logprobs, mask_idx, mx.array(-float("inf"), logprobs.dtype), axis=-1
    )


@partial(mx.compile, inputs=mx.random.state, outputs=mx.random.state)
def apply_top_p(logprobs: mx.array, top_p: float) -> mx.array:
    probs = mx.exp(logprobs)
    sorted_indices = mx.argsort(logprobs, axis=-1)
    sorted_probs = mx.take_along_axis(probs, sorted_indices, axis=-1)
    cumulative = mx.cumsum(sorted_probs, axis=-1)
    inverse = mx.put_along_axis(
        mx.zeros_like(sorted_indices),
        sorted_indices,
        mx.arange(sorted_indices.shape[-1], dtype=sorted_indices.dtype),
        axis=-1,
    )
    cumulative = mx.take_along_axis(cumulative, inverse, axis=-1)
    return mx.where(cumulative > 1 - top_p, logprobs, -float("inf"))


def sample(logprobs: mx.array, temp: float, top_p: float, top_k: int) -> mx.array:
    if temp == 0:
        return mx.argmax(logprobs, axis=-1)
    if 0 < top_p < 1.0:
        logprobs = apply_top_p(logprobs, top_p)
    if top_k > 0:
        logprobs = apply_top_k(logprobs, top_k)
    return mx.random.categorical(logprobs * (1 / temp))


# =============================================================================
# Transformer blocks (Qwen3 backbone / Llama depth decoder)
# =============================================================================


class Attention(nn.Module):
    def __init__(self, dim, n_heads, n_kv_heads, head_dim, eps, rope, qk_norm: bool):
        super().__init__()
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.scale = head_dim**-0.5
        self.q_proj = nn.Linear(dim, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, dim, bias=False)
        if qk_norm:
            self.q_norm = nn.RMSNorm(head_dim, eps=eps)
            self.k_norm = nn.RMSNorm(head_dim, eps=eps)
        self.qk_norm = qk_norm
        self.rope = rope

    def __call__(self, x, mask=None, cache: Optional[KVCache] = None):
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, -1)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        if self.qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3)
        offset = cache.offset if cache is not None else 0
        q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class MLP(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden, bias=False)

    def __call__(self, x):
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: dict, qk_norm: bool):
        super().__init__()
        dim, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        rope = make_rope(cfg["head_dim"], cfg["rope_theta"], cfg.get("rope_scaling"))
        self.self_attn = Attention(
            dim, cfg["num_attention_heads"], cfg["num_key_value_heads"],
            cfg["head_dim"], eps, rope, qk_norm,
        )
        self.mlp = MLP(dim, cfg["intermediate_size"])
        self.input_layernorm = nn.RMSNorm(dim, eps=eps)
        self.post_attention_layernorm = nn.RMSNorm(dim, eps=eps)

    def __call__(self, x, mask=None, cache=None):
        h = x + self.self_attn(self.input_layernorm(x), mask, cache)
        return h + self.mlp(self.post_attention_layernorm(h))


# =============================================================================
# Breeze backbone, depth decoder
# =============================================================================


class AudioEmbedding(nn.Module):
    """Sum of per-codebook embeddings (one shared table with codebook offsets)."""

    def __init__(self, num_codebooks: int, vocab_size: int, dim: int):
        super().__init__()
        self.num_codebooks, self.vocab_size = num_codebooks, vocab_size
        self.embed_audio_tokens = nn.Embedding(num_codebooks * vocab_size, dim)

    def __call__(self, codebooks: mx.array) -> mx.array:  # [B, T, num_codebooks]
        offsets = mx.arange(self.num_codebooks, dtype=codebooks.dtype)[None, None] * self.vocab_size
        return mx.sum(self.embed_audio_tokens(codebooks + offsets), axis=-2)


class Backbone(nn.Module):
    def __init__(self, cfg: dict, num_codebooks: int, vocab_size: int):
        super().__init__()
        self.embed_tokens = AudioEmbedding(num_codebooks, vocab_size, cfg["hidden_size"])
        self.layers = [TransformerBlock(cfg, qk_norm=True) for _ in range(cfg["num_hidden_layers"])]
        self.norm = nn.RMSNorm(cfg["hidden_size"], eps=cfg["rms_norm_eps"])

    def __call__(self, input_ids=None, *, input_embeddings=None, cache=None):
        h = input_embeddings if input_embeddings is not None else self.embed_tokens(input_ids)
        mask = causal_mask_for(h)
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        return self.norm(h)

    def make_cache(self):
        return [KVCache() for _ in self.layers]


class DepthModel(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.vocab_size = cfg["vocab_size"]
        self.num_codebooks = cfg["num_codebooks"]
        self.hidden_size = cfg["hidden_size"]
        embed_size = cfg["audio_embed_size"]
        self.embed_tokens = nn.Embedding(self.num_codebooks * self.vocab_size, embed_size)
        if cfg["backbone_hidden_size"] != embed_size:
            self.backbone_hidden_state_projector = nn.Linear(
                cfg["backbone_hidden_size"], embed_size, bias=False
            )
        else:
            self.backbone_hidden_state_projector = None
        self.inputs_embeds_projector = nn.Linear(embed_size, self.hidden_size, bias=False)
        self.layers = [TransformerBlock(cfg, qk_norm=False) for _ in range(cfg["num_hidden_layers"])]
        self.norm = nn.RMSNorm(self.hidden_size, eps=cfg["rms_norm_eps"])

    def make_cache(self):
        return [KVCache() for _ in self.layers]

    def step(self, embeds, cache):
        h = self.inputs_embeds_projector(embeds)
        mask = causal_mask_for(h)
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
        return self.norm(h)


class CodebooksHead(nn.Module):
    def __init__(self, num_heads, hidden, vocab):
        super().__init__()
        self.weight = mx.zeros((num_heads, hidden, vocab))


class DepthDecoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.model = DepthModel(cfg)
        self.codebooks_head = CodebooksHead(
            self.model.num_codebooks - 1, self.model.hidden_size, self.model.vocab_size
        )

    def start_frame(self, backbone_hidden, cache):
        m = self.model
        if m.backbone_hidden_state_projector is not None:
            backbone_hidden = m.backbone_hidden_state_projector(backbone_hidden)
        m.step(backbone_hidden[:, None, :], cache)

    def step_logits(self, cache, head_idx: int, token_id):
        if not isinstance(token_id, mx.array):
            token_id = mx.array(token_id)
        ids = token_id.astype(mx.int32).reshape(1, 1) + head_idx * self.model.vocab_size
        h = self.model.step(self.model.embed_tokens(ids), cache)[:, -1, :]
        return h @ self.codebooks_head.weight[head_idx]


# =============================================================================
# T5Gemma2 bidirectional text encoder
# =============================================================================


class TextEmbedding(nn.Module):
    def __init__(self, vocab_size, dim, eoi_token_index):
        super().__init__()
        self.weight = mx.zeros((vocab_size, dim))
        self.eoi_embedding = mx.zeros((dim,))
        self.eoi_token_index = eoi_token_index

    def __call__(self, ids):
        emb = self.weight[ids] * (self.weight.shape[-1] ** 0.5)
        return mx.where((ids == self.eoi_token_index)[..., None], self.eoi_embedding, emb)


class GemmaRMSNorm(nn.Module):
    def __init__(self, dims, eps):
        super().__init__()
        self.weight = mx.zeros((dims,))
        self.eps = eps

    def __call__(self, x):
        return mx.fast.rms_norm(x, 1.0 + self.weight, self.eps)


def t5gemma2_mask(length: int, layer_type: str, sliding_window: Optional[int]):
    """Full layers: unrestricted. Sliding layers: symmetric local window."""
    if layer_type == "full_attention":
        return None
    distance = mx.arange(length)[:, None] - mx.arange(length)[None, :]
    left, right = (sliding_window + 1) // 2, sliding_window // 2 + 1
    return ((distance >= 0) & (distance < left)) | ((distance < 0) & (-distance < right))


class TextAttention(nn.Module):
    def __init__(self, cfg: dict, layer_type: str):
        super().__init__()
        self.n_heads, self.n_kv_heads = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.head_dim = cfg["head_dim"]
        self.scale = cfg.get("query_pre_attn_scalar", 256) ** -0.5
        self.layer_type = layer_type
        self.sliding_window = cfg.get("sliding_window", 512) if layer_type == "sliding_attention" else None
        dim = cfg["hidden_size"]
        self.q_proj = nn.Linear(dim, self.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, self.n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.n_heads * self.head_dim, dim, bias=False)
        self.q_norm = GemmaRMSNorm(self.head_dim, cfg["rms_norm_eps"])
        self.k_norm = GemmaRMSNorm(self.head_dim, cfg["rms_norm_eps"])
        defaults = {"sliding_attention": 10_000.0, "full_attention": 1_000_000.0}
        rope = (cfg.get("rope_parameters") or {}).get(layer_type) or {}
        self.rope = make_rope(
            self.head_dim,
            rope.get("rope_theta", defaults[layer_type]),
            rope if rope.get("rope_type") == "linear" else None,
        )

    def __call__(self, x, mask):
        B, L, _ = x.shape
        q = self.q_norm(self.q_proj(x).reshape(B, L, self.n_heads, self.head_dim)).transpose(0, 2, 1, 3)
        k = self.k_norm(self.k_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim)).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(
            self.rope(q), self.rope(k), v, scale=self.scale, mask=mask
        )
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class TextMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, h = cfg["hidden_size"], cfg["intermediate_size"]
        self.gate_proj = nn.Linear(d, h, bias=False)
        self.up_proj = nn.Linear(d, h, bias=False)
        self.down_proj = nn.Linear(h, d, bias=False)

    def __call__(self, x):
        return self.down_proj(nn.gelu_approx(self.gate_proj(x)) * self.up_proj(x))


class TextLayer(nn.Module):
    def __init__(self, cfg, layer_type):
        super().__init__()
        d, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        self.self_attn = TextAttention(cfg, layer_type)
        self.pre_self_attn_layernorm = GemmaRMSNorm(d, eps)
        self.post_self_attn_layernorm = GemmaRMSNorm(d, eps)
        self.mlp = TextMLP(cfg)
        self.pre_feedforward_layernorm = GemmaRMSNorm(d, eps)
        self.post_feedforward_layernorm = GemmaRMSNorm(d, eps)
        self.layer_type = layer_type

    def __call__(self, x, mask):
        h = x + self.post_self_attn_layernorm(self.self_attn(self.pre_self_attn_layernorm(x), mask))
        return h + self.post_feedforward_layernorm(self.mlp(self.pre_feedforward_layernorm(h)))


class TextEncoder(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        layer_types = cfg.get("layer_types") or [
            "sliding_attention" if (i + 1) % 6 else "full_attention"
            for i in range(cfg["num_hidden_layers"])
        ]
        self.embed_tokens = TextEmbedding(
            cfg["vocab_size"], cfg["hidden_size"], cfg.get("eoi_token_index", 256000)
        )
        self.layers = [TextLayer(cfg, layer_types[i]) for i in range(cfg["num_hidden_layers"])]
        self.norm = GemmaRMSNorm(cfg["hidden_size"], cfg["rms_norm_eps"])

    def __call__(self, ids):
        h = self.embed_tokens(ids)
        masks = {}
        for layer in self.layers:
            if layer.layer_type not in masks:
                masks[layer.layer_type] = t5gemma2_mask(
                    h.shape[1], layer.layer_type, layer.self_attn.sliding_window
                )
        for layer in self.layers:
            h = layer(h, masks[layer.layer_type])
        return self.norm(h)


# =============================================================================
# Codec decoder (Qwen3-TTS 12 Hz tokenizer): codes -> 24 kHz waveform. NLC layout.
# =============================================================================


class CausalConv1d(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride=1, dilation=1, groups=1):
        super().__init__()
        self.padding = (kernel_size - 1) * dilation + 1 - stride
        self.conv = nn.Conv1d(cin, cout, kernel_size, stride=stride, padding=0,
                              dilation=dilation, groups=groups)

    def __call__(self, x):
        if self.padding > 0:
            x = mx.pad(x, [(0, 0), (self.padding, 0), (0, 0)])
        return self.conv(x)


class CausalTransposeConv1d(nn.Module):
    def __init__(self, cin, cout, kernel_size, stride=1):
        super().__init__()
        self.conv = nn.ConvTranspose1d(cin, cout, kernel_size, stride=stride, padding=0)
        self.trim_right = kernel_size - stride

    def __call__(self, x):
        x = self.conv(x)
        return x[:, : -self.trim_right, :] if self.trim_right > 0 else x


class SnakeBeta(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.alpha = mx.zeros((channels,))
        self.beta = mx.zeros((channels,))

    def __call__(self, x):
        alpha, beta = mx.exp(self.alpha), mx.exp(self.beta)
        return x + (1.0 / (beta + 1e-9)) * mx.power(mx.sin(x * alpha), 2)


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = CausalConv1d(dim, dim, 7, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = mx.ones((dim,)) * 1e-6

    def __call__(self, x):
        y = self.pwconv2(nn.gelu(self.pwconv1(self.norm(self.dwconv(x)))))
        return x + self.gamma * y


class DecoderRMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = mx.ones((dim,))
        self.eps = eps

    def __call__(self, x):
        xf = x.astype(mx.float32)
        xf = xf * mx.rsqrt(mx.mean(xf**2, axis=-1, keepdims=True) + self.eps)
        return (self.weight * xf).astype(x.dtype)


class LayerScale(nn.Module):
    def __init__(self, channels, init=0.01):
        super().__init__()
        self.scale = mx.ones((channels,)) * init

    def __call__(self, x):
        return self.scale * x


def rotate_half(x):
    h = x.shape[-1] // 2
    return mx.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class DecoderAttention(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.head_dim, self.num_heads = c["head_dim"], c["num_attention_heads"]
        self.num_kv_heads = c["num_key_value_heads"]
        self.scale = self.head_dim**-0.5
        bias, hs = c["attention_bias"], c["hidden_size"]
        self.q_proj = nn.Linear(hs, self.num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(hs, self.num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(hs, self.num_kv_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, hs, bias=bias)

    def __call__(self, x, cos, sin, mask=None):
        B, L, _ = x.shape
        q = self.q_proj(x).reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        cos, sin = cos[:, None], sin[:, None]
        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, -1))


class DecoderMLP(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.gate_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.up_proj = nn.Linear(c["hidden_size"], c["intermediate_size"], bias=False)
        self.down_proj = nn.Linear(c["intermediate_size"], c["hidden_size"], bias=False)

    def __call__(self, x):
        return self.down_proj(nn.silu(self.gate_proj(x)) * self.up_proj(x))


class DecoderTransformerLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attn = DecoderAttention(c)
        self.mlp = DecoderMLP(c)
        self.input_layernorm = DecoderRMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.post_attention_layernorm = DecoderRMSNorm(c["hidden_size"], c["rms_norm_eps"])
        self.self_attn_layer_scale = LayerScale(c["hidden_size"], c["layer_scale_initial_scale"])
        self.mlp_layer_scale = LayerScale(c["hidden_size"], c["layer_scale_initial_scale"])

    def __call__(self, x, cos, sin, mask):
        x = x + self.self_attn_layer_scale(self.self_attn(self.input_layernorm(x), cos, sin, mask))
        return x + self.mlp_layer_scale(self.mlp(self.post_attention_layernorm(x)))


class DecoderTransformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.sliding_window = c["sliding_window"]
        self.layers = [DecoderTransformerLayer(c) for _ in range(c["num_hidden_layers"])]
        self.norm = DecoderRMSNorm(c["hidden_size"], c["rms_norm_eps"])
        d = c["head_dim"]
        self._inv_freq = 1.0 / (c["rope_theta"] ** (mx.arange(0, d, 2, dtype=mx.float32) / d))
        self.input_proj = nn.Linear(c["latent_dim"], c["hidden_size"])
        self.output_proj = nn.Linear(c["hidden_size"], c["latent_dim"])

    def __call__(self, x):
        B, L, _ = x.shape
        x = self.input_proj(x)
        pos = mx.broadcast_to(mx.arange(L)[None], (B, L)).astype(mx.float32)
        freqs = (self._inv_freq[None, :, None] * pos[:, None, :]).transpose(0, 2, 1)
        emb = mx.concatenate([freqs, freqs], axis=-1)
        cos, sin = mx.cos(emb).astype(x.dtype), mx.sin(emb).astype(x.dtype)
        mask = create_causal_mask(L, window_size=self.sliding_window) if L > 1 else None
        for layer in self.layers:
            x = layer(x, cos, sin, mask)
        return self.output_proj(self.norm(x))


class DecCodebook(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.dim = dim
        self.embed = nn.Embedding(size, dim)


class DecVQ(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.codebook = DecCodebook(dim, size)

    def decode(self, codes):  # [B, T] -> [B, dim, T]
        return mx.transpose(self.codebook.embed(codes), (0, 2, 1))


class DecRVQ(nn.Module):
    def __init__(self, n_q, dim, size):
        super().__init__()
        self.layers = [DecVQ(dim, size) for _ in range(n_q)]

    def decode(self, codes):  # [n_q, B, T]
        q = mx.zeros((codes.shape[1], self.layers[0].codebook.dim, codes.shape[2]))
        for i, layer_codes in enumerate(codes):
            q = q + self.layers[i].decode(layer_codes)
        return q


class DecResidualVQ(nn.Module):
    def __init__(self, dim, in_dim, out_dim, n_q, bins):
        super().__init__()
        self.input_proj = nn.Conv1d(in_dim, dim, 1, bias=False)  # unused at decode time
        self.output_proj = nn.Conv1d(dim, out_dim, 1, bias=False)
        self.vq = DecRVQ(n_q, dim, bins)

    def decode(self, codes):  # [B, n_q, T] -> [B, out_dim, T]
        q = self.vq.decode(mx.transpose(codes, (1, 0, 2)))
        q = self.output_proj(mx.transpose(q, (0, 2, 1)))
        return mx.transpose(q, (0, 2, 1))


class DecSplitRVQ(nn.Module):
    def __init__(self, n_q, n_q_semantic, dim, in_dim, out_dim, bins):
        super().__init__()
        self.n_q_semantic = n_q_semantic
        self.rvq_first = DecResidualVQ(dim, in_dim, out_dim, n_q_semantic, bins)
        self.rvq_rest = DecResidualVQ(dim, in_dim, out_dim, n_q - n_q_semantic, bins)

    def decode(self, codes):
        q = self.rvq_first.decode(codes[:, : self.n_q_semantic])
        if codes.shape[1] > self.n_q_semantic:
            q = q + self.rvq_rest.decode(codes[:, self.n_q_semantic :])
        return q


class DecoderResidualUnit(nn.Module):
    def __init__(self, dim, dilation):
        super().__init__()
        self.act1 = SnakeBeta(dim)
        self.conv1 = CausalConv1d(dim, dim, 7, dilation=dilation)
        self.act2 = SnakeBeta(dim)
        self.conv2 = CausalConv1d(dim, dim, 1)

    def __call__(self, x):
        return x + self.conv2(self.act2(self.conv1(self.act1(x))))


class DecoderBlockUpsample(CausalTransposeConv1d):
    def __init__(self, cin, cout, rate):
        super().__init__(cin, cout, 2 * rate, rate)


class DecoderBlock(nn.Module):
    def __init__(self, c, i):
        super().__init__()
        in_dim, out_dim = c["decoder_dim"] // 2**i, c["decoder_dim"] // 2 ** (i + 1)
        self.block = [
            SnakeBeta(in_dim),
            DecoderBlockUpsample(in_dim, out_dim, c["upsample_rates"][i]),
            DecoderResidualUnit(out_dim, 1),
            DecoderResidualUnit(out_dim, 3),
            DecoderResidualUnit(out_dim, 9),
        ]

    def __call__(self, x):
        for layer in self.block:
            x = layer(x)
        return x


class PaddedConv(nn.Module):
    """Left-padded conv used at decoder.decoder[0] and decoder.decoder[6]."""

    def __init__(self, cin, cout, k=7):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, padding=0)
        self.k = k

    def __call__(self, x):
        return self.conv(mx.pad(x, [(0, 0), (self.k - 1, 0), (0, 0)]))


class CodecDecoder(nn.Module):
    def __init__(self, c: dict):
        super().__init__()
        self.num_quantizers = c["num_quantizers"]
        self.total_upsample = int(np.prod(c["upsample_rates"] + c["upsampling_ratios"]))
        self.pre_transformer = DecoderTransformer(c)
        self.quantizer = DecSplitRVQ(
            c["num_quantizers"], c["num_semantic_quantizers"], c["codebook_dim"] // 2,
            c["codebook_dim"], c["codebook_dim"], c["codebook_size"],
        )
        self.pre_conv = CausalConv1d(c["codebook_dim"], c["latent_dim"], 3)
        self.upsample = [
            [CausalTransposeConv1d(c["latent_dim"], c["latent_dim"], f, f), ConvNeXtBlock(c["latent_dim"])]
            for f in c["upsampling_ratios"]
        ]
        out_dim = c["decoder_dim"] // 2 ** len(c["upsample_rates"])
        self.decoder = [
            PaddedConv(c["latent_dim"], c["decoder_dim"], 7),
            *[DecoderBlock(c, i) for i in range(len(c["upsample_rates"]))],
            SnakeBeta(out_dim),
            PaddedConv(out_dim, 1, 7),
        ]

    def __call__(self, codes):  # [B, n_q, T] -> [B, 1, samples]
        h = mx.transpose(self.quantizer.decode(codes), (0, 2, 1))
        h = self.pre_transformer(self.pre_conv(h))
        for layers in self.upsample:
            for layer in layers:
                h = layer(h)
        for layer in self.decoder:
            h = layer(h)
        return mx.clip(mx.transpose(h, (0, 2, 1)), -1.0, 1.0)

    def chunked_decode(self, codes, chunk_size=300, left_context=25):
        wavs, start = [], 0
        while start < codes.shape[-1]:
            end = min(start + chunk_size, codes.shape[-1])
            ctx = left_context if start - left_context > 0 else start
            wav = self(codes[..., start - ctx : end])
            wavs.append(wav[..., ctx * self.total_upsample :])
            start = end
        return mx.concatenate(wavs, axis=-1)


# =============================================================================
# Codec encoder (Mimi-style, for voice-clone reference audio). NCL layout.
# =============================================================================


class MimiConv1d(nn.Module):
    def __init__(self, cin, cout, ksize, stride=1, dilation=1, bias=True):
        super().__init__()
        self.weight = mx.zeros((cout, ksize, cin))
        if bias:
            self.bias = mx.zeros((cout,))
        self._stride, self._dilation, self._bias = stride, dilation, bias

    def __call__(self, xs):
        y = mx.conv1d(xs.swapaxes(-1, -2), self.weight, stride=self._stride, dilation=self._dilation)
        if self._bias:
            y = y + self.bias
        return y.swapaxes(-1, -2)


class NormConv1d(nn.Module):
    def __init__(self, *a, **kw):
        super().__init__()
        self.conv = MimiConv1d(*a, **kw)

    def __call__(self, x):
        return self.conv(x)


class StreamableConv1d(nn.Module):
    def __init__(self, cin, cout, ksize, stride=1, dilation=1, bias=True, causal=True, pad_mode="constant"):
        super().__init__()
        self.conv = NormConv1d(cin, cout, ksize, stride=stride, dilation=dilation, bias=bias)
        self._ksize, self._stride, self._dilation = ksize, stride, dilation
        self._causal, self._pad_mode = causal, pad_mode

    def __call__(self, xs):
        k = (self._ksize - 1) * self._dilation + 1
        pad_total = k - self._stride
        n = xs.shape[-1]
        nframes = max(n + pad_total - k, 0) / self._stride + 1.0
        ideal = (int(math.ceil(nframes)) - 1) * self._stride + k - pad_total
        extra = max(0, ideal - n)
        if self._causal:
            left, right = pad_total, 0
        else:
            right = pad_total // 2
            left = pad_total - right
        xs = mx.pad(xs, pad_width=[(0, 0), (0, 0), (left, right + extra)], mode=self._pad_mode)
        return self.conv(xs)


class SeanetResnetBlock(nn.Module):
    def __init__(self, dim, residual_ksize, dilation, compress, pad_mode):
        super().__init__()
        hidden = dim // compress
        self.block = [
            StreamableConv1d(dim, hidden, residual_ksize, dilation=dilation, pad_mode=pad_mode),
            StreamableConv1d(hidden, dim, 1, pad_mode=pad_mode),
        ]

    def __call__(self, xs):
        residual = xs
        for b in self.block:
            xs = b(nn.elu(xs, alpha=1.0))
        return xs + residual


class SeanetEncoderLayer(nn.Module):
    def __init__(self, c, ratio, mult):
        super().__init__()
        dim = mult * c["num_filters"]
        dilation, self.residuals = 1, []
        for _ in range(c["num_residual_layers"]):
            self.residuals.append(
                SeanetResnetBlock(dim, c["residual_kernel_size"], dilation, c["compress"], "constant")
            )
            dilation *= c["dilation_growth_rate"]
        self.downsample = StreamableConv1d(dim, dim * 2, ratio * 2, stride=ratio)

    def __call__(self, xs):
        for r in self.residuals:
            xs = r(xs)
        return self.downsample(nn.elu(xs, alpha=1.0))


class SeanetEncoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        mult = 1
        self.init_conv1d = StreamableConv1d(c["audio_channels"], c["num_filters"], c["kernel_size"])
        self.layers = []
        for ratio in reversed(c["upsampling_ratios"]):
            self.layers.append(SeanetEncoderLayer(c, ratio, mult))
            mult *= 2
        self.final_conv1d = StreamableConv1d(mult * c["num_filters"], c["hidden_size"], c["last_kernel_size"])

    def __call__(self, xs):
        xs = self.init_conv1d(xs)
        for layer in self.layers:
            xs = layer(xs)
        return self.final_conv1d(nn.elu(xs, alpha=1.0))


class MimiAttention(nn.Module):
    def __init__(self, d_model, num_heads, rope_base):
        super().__init__()
        self.num_heads, self.head_dim = num_heads, d_model // num_heads
        self.in_proj = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.scale = self.head_dim**-0.5
        self.rope = nn.RoPE(self.head_dim, traditional=False, base=rope_base)

    def __call__(self, xs, mask):
        b, t, hd = xs.shape
        qkv = self.in_proj(xs).reshape(b, t, 3, self.num_heads, self.head_dim)
        q, k, v = (qkv[:, :, i].transpose(0, 2, 1, 3) for i in range(3))
        q, k = self.rope(q), self.rope(k)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(b, t, hd))


class MimiMlp(nn.Module):
    def __init__(self, d_model, ff):
        super().__init__()
        self.linear1 = nn.Linear(d_model, ff, bias=False)
        self.linear2 = nn.Linear(ff, d_model, bias=False)

    def __call__(self, x):
        return self.linear2(nn.gelu_approx(self.linear1(x)))


class MimiLayerScale(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.scale = mx.ones(dim)

    def __call__(self, x):
        return x * self.scale


class MimiTransformerLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["hidden_size"]
        self.gating = MimiMlp(d, c["intermediate_size"])
        self.norm1 = nn.LayerNorm(d, 1e-5)
        self.norm2 = nn.LayerNorm(d, 1e-5)
        self.layer_scale_1 = MimiLayerScale(d)
        self.layer_scale_2 = MimiLayerScale(d)
        self.self_attn = MimiAttention(d, c["num_attention_heads"], int(c["rope_theta"]))

    def __call__(self, xs, mask):
        xs = xs + self.layer_scale_1(self.self_attn(self.norm1(xs), mask))
        return xs + self.layer_scale_2(self.gating(self.norm2(xs)))


class MimiTransformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.layers = [MimiTransformerLayer(c) for _ in range(c["num_hidden_layers"])]


class ProjectedTransformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.transformer = MimiTransformer(c)

    def __call__(self, xs, mask):  # NCL in / out
        xs = xs.swapaxes(1, 2)
        for layer in self.transformer.layers:
            xs = layer(xs, mask)
        return xs.swapaxes(1, 2)


class ConvDownsample1d(nn.Module):
    def __init__(self, stride, dim):
        super().__init__()
        self.conv = StreamableConv1d(dim, dim, 2 * stride, stride=stride, bias=False, pad_mode="edge")

    def __call__(self, xs):
        return self.conv(xs)


class EuclideanCodebook(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self._dim = dim
        self.embedding_sum = mx.zeros([size, dim], dtype=mx.float32)
        self.cluster_usage = mx.zeros([size], dtype=mx.float32)

    def update_in_place(self):
        self._embedding = self.embedding_sum / mx.maximum(self.cluster_usage, 1e-5)[:, None]
        self._c2 = self._embedding.square().sum(axis=-1) / 2
        mx.eval(self._embedding, self._c2)

    def encode(self, xs):
        shape = xs.shape[:-1]
        xs = xs.flatten(end_axis=-2).astype(mx.float32)
        dot = xs @ self._embedding.astype(mx.float32).swapaxes(-1, -2)
        return (self._c2.astype(mx.float32) - dot).argmin(axis=-1).reshape(shape)

    def decode(self, xs):
        return mx.take(self._embedding, xs.flatten(), axis=0).reshape(list(xs.shape) + [self._dim])


class EncVQ(nn.Module):
    def __init__(self, dim, size):
        super().__init__()
        self.codebook = EuclideanCodebook(dim, size)

    def encode(self, xs):
        return self.codebook.encode(xs.swapaxes(-1, -2))

    def decode(self, xs):
        return self.codebook.decode(xs).swapaxes(-1, -2)


class EncRVQ(nn.Module):
    def __init__(self, nq, dim, size):
        super().__init__()
        self.layers = [EncVQ(dim, size) for _ in range(nq)]

    def encode(self, xs):
        codes, residual = [], xs
        for layer in self.layers:
            idx = layer.encode(residual)
            residual = (residual.astype(mx.float32) - layer.decode(idx).astype(mx.float32)).astype(xs.dtype)
            codes.append(idx)
        return mx.stack(codes, axis=0)


class EncResidualVQ(nn.Module):
    def __init__(self, dim, in_dim, out_dim, nq, bins):
        super().__init__()
        self.input_proj = MimiConv1d(in_dim, dim, 1, bias=False)
        self.output_proj = MimiConv1d(dim, out_dim, 1, bias=False)  # unused at encode time
        self.vq = EncRVQ(nq, dim, bins)

    def encode(self, xs):
        return self.vq.encode(self.input_proj(xs)).swapaxes(0, 1)


class EncSplitRVQ(nn.Module):
    def __init__(self, dim, in_dim, out_dim, nq, bins):
        super().__init__()
        self.rvq_first = EncResidualVQ(dim, in_dim, out_dim, 1, bins)
        self.rvq_rest = EncResidualVQ(dim, in_dim, out_dim, nq - 1, bins)

    def encode(self, xs):
        return mx.concatenate([self.rvq_first.encode(xs), self.rvq_rest.encode(xs)], axis=1)


class CodecEncoder(nn.Module):
    def __init__(self, c: dict, valid_num_quantizers: int):
        super().__init__()
        self.valid_num_quantizers = valid_num_quantizers
        self.encoder = SeanetEncoder(c)
        self.encoder_transformer = ProjectedTransformer(c)
        encoder_frame_rate = c["sampling_rate"] / math.prod(c["upsampling_ratios"])
        self.downsample = ConvDownsample1d(int(encoder_frame_rate / c.get("frame_rate", 12.5)), c["hidden_size"])
        self.quantizer = EncSplitRVQ(
            c["codebook_dim"], c["hidden_size"], c["hidden_size"], c["num_quantizers"], c["codebook_size"]
        )

    def encode(self, audio):  # [B, 1, samples] -> [B, n_q, T]
        xs = self.encoder(audio)
        L = xs.shape[-1]
        mask = mx.triu(mx.full((L, L), -mx.inf, dtype=xs.dtype), k=1)[None, None]
        xs = self.downsample(self.encoder_transformer(xs, mask))
        return self.quantizer.encode(xs)[:, : self.valid_num_quantizers, :]


class SpeechTokenizer(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.decode_upsample_rate = cfg["decode_upsample_rate"]
        self.decoder = CodecDecoder(cfg["decoder_config"])
        self.encoder_model = CodecEncoder(cfg["encoder_config"], cfg.get("encoder_valid_num_quantizers", 16))

    def encode(self, audio):
        return self.encoder_model.encode(audio)

    def decode(self, codes):  # [B, T, n_q] -> waveform [samples] for batch item 0
        n_valid = int((codes[0, :, 0] >= 0).sum().item()) * self.decode_upsample_rate
        wav = self.decoder.chunked_decode(mx.transpose(mx.maximum(codes, 0), (0, 2, 1)))
        return wav[0, 0, :n_valid]


def _is_mlx_conv_layout(arr) -> bool:
    """Heuristic: True if a 3-D conv weight is already (out, kernel, in)."""
    _, d2, d3 = arr.shape
    if d2 == 1:
        return d3 > 64
    if d3 == 1:
        return d2 <= 64
    return d2 < d3


def sanitize_codec_weights(weights: dict) -> dict:
    """Map PyTorch Qwen3-TTS tokenizer weights onto the modules above."""
    out, dec_codebooks, enc_qkv, enc_codebooks = {}, {}, {}, {}
    seanet_conv = {0: "init_conv1d", 3: "layers.0.downsample", 6: "layers.1.downsample",
                   9: "layers.2.downsample", 12: "layers.3.downsample", 14: "final_conv1d"}
    seanet_res = {1: 0, 4: 1, 7: 2, 10: 3}
    seanet_blk = {1: 0, 3: 1}
    tl_map = {
        "self_attn.o_proj.weight": "self_attn.out_proj.weight",
        "mlp.fc1.weight": "gating.linear1.weight",
        "mlp.fc2.weight": "gating.linear2.weight",
        "input_layernorm.weight": "norm1.weight",
        "input_layernorm.bias": "norm1.bias",
        "post_attention_layernorm.weight": "norm2.weight",
        "post_attention_layernorm.bias": "norm2.bias",
        "self_attn_layer_scale.scale": "layer_scale_1.scale",
        "mlp_layer_scale.scale": "layer_scale_2.scale",
    }
    E = "encoder_model"
    for k, v in weights.items():
        if k.startswith("encoder.encoder.layers."):
            parts = k.split(".")
            n = int(parts[3])
            if "block" in k:
                if n not in seanet_res or int(parts[5]) not in seanet_blk:
                    continue
                base = f"{E}.encoder.layers.{seanet_res[n]}.residuals.0.block.{seanet_blk[int(parts[5])]}"
                suffix = ".".join(parts[6:])
            else:
                if n not in seanet_conv:
                    continue
                base, suffix = f"{E}.encoder.{seanet_conv[n]}", ".".join(parts[4:])
            if "weight" in suffix and v.ndim == 3:
                v = v.swapaxes(-1, -2)
            out[f"{base}.conv.{suffix}"] = v
        elif k.startswith("encoder.encoder_transformer.layers."):
            parts = k.split(".")
            i, rest = int(parts[3]), ".".join(parts[4:])
            for name in ("q", "k", "v"):
                if rest == f"self_attn.{name}_proj.weight":
                    enc_qkv.setdefault(i, {})[name] = v
            if rest in tl_map:
                out[f"{E}.encoder_transformer.transformer.layers.{i}.{tl_map[rest]}"] = v
        elif k.startswith("encoder.downsample."):
            suffix = k[len("encoder.downsample."):]
            if "weight" in suffix and v.ndim == 3:
                v = v.swapaxes(-1, -2)
            out[f"{E}.downsample.conv.conv.{suffix}"] = v
        elif k.startswith("encoder.quantizer."):
            rest = k[len("encoder.quantizer."):]
            which = "rvq_first" if "semantic_residual_vector_quantizer" in rest else "rvq_rest"
            if ".codebook.cluster_usage" in rest or ".codebook.embed_sum" in rest:
                i = int(re.search(r"layers\.(\d+)", rest).group(1))
                name = "cluster_usage" if "cluster_usage" in rest else "embedding_sum"
                out[f"{E}.quantizer.{which}.vq.layers.{i}.codebook.{name}"] = v
            elif "input_proj.weight" in rest or "output_proj.weight" in rest:
                proj = "input_proj" if "input_proj" in rest else "output_proj"
                out[f"{E}.quantizer.{which}.{proj}.weight"] = v.swapaxes(-1, -2) if v.ndim == 3 else v
        elif k.startswith("decoder."):
            if "_codebook.cluster_usage" in k or "_codebook.embedding_sum" in k:
                base = k.rsplit("._codebook.", 1)[0]
                dec_codebooks.setdefault(base, {})["usage" if "cluster_usage" in k else "sum"] = v
                continue
            is_tconv = ("upsample" in k and ".0.conv.weight" in k) or (
                "decoder.decoder" in k and "block.1.conv.weight" in k
            )
            if v.ndim == 3 and not _is_mlx_conv_layout(v):
                if is_tconv:
                    v = mx.transpose(v, (1, 2, 0))
                elif "conv.weight" in k or "_proj.weight" in k:
                    v = mx.transpose(v, (0, 2, 1))
            out[k] = v
    for i, qkv in enc_qkv.items():
        out[f"{E}.encoder_transformer.transformer.layers.{i}.self_attn.in_proj.weight"] = mx.concatenate(
            [qkv["q"], qkv["k"], qkv["v"]], axis=0
        )
    for base, d in dec_codebooks.items():
        out[f"{base}.codebook.embed.weight"] = d["sum"] / mx.clip(d["usage"][:, None], 1e-5, None)
    return out


# =============================================================================
# Breeze TTS model
# =============================================================================


def split_long_segment(text: str, max_chars: int = 600) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    sentences = [s for s in re.split(r"(?<=[.!?。！？])", text) if s]
    chunks, current = [], ""
    for sentence in sentences:
        while sentence:
            if current and len(current) + len(sentence) > max_chars:
                chunks.append(current.strip())
                current, sentence = "", sentence.lstrip()
                continue
            available = max_chars - len(current)
            if len(sentence) <= available:
                current += sentence
                break
            split_at = available
            ws = list(re.finditer(r"\s+", sentence[: available + 1]))
            if ws and ws[-1].start() >= available // 2:
                split_at = ws[-1].start()
            chunk = (current + sentence[:split_at]).strip()
            if chunk:
                chunks.append(chunk)
            current, sentence = "", sentence[split_at:].lstrip()
    if current.strip():
        chunks.append(current.strip())
    return chunks


def load_audio(path: str, sample_rate: int) -> np.ndarray:
    """Mono float32 audio at ``sample_rate``. Plain WAV at the right rate needs no extra deps."""
    try:
        with wave.open(path, "rb") as w:
            if w.getframerate() == sample_rate and w.getsampwidth() == 2:
                pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
                pcm = pcm.reshape(-1, w.getnchannels()).astype(np.float32).mean(axis=1)
                return pcm / 32768.0
    except (wave.Error, EOFError):
        pass
    import miniaudio  # resampling / other formats

    d = miniaudio.decode_file(path, output_format=miniaudio.SampleFormat.SIGNED16,
                              nchannels=1, sample_rate=sample_rate)
    return np.asarray(d.samples, dtype=np.int16).astype(np.float32) / 32768.0


def save_wav(path: str, audio, sample_rate: int):
    pcm = (np.clip(np.asarray(audio, dtype=np.float32), -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm.tobytes())


class BreezeTTS(nn.Module):
    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.num_codebooks = config.get("audio_num_codebooks") or config["num_codebooks"]
        self.vocab_size = config.get("audio_vocab_size") or config["vocab_size"]
        self.codec_vocab_size = (config.get("codec_config") or {}).get("codebook_size", self.vocab_size - 3)
        self.codebook_eos_token_id = config.get("codebook_eos_token_id", 0)
        self.sample_rate = (config.get("codec_config") or {}).get("sampling_rate", 24000)

        bb = dict(config["backbone_config"])
        hidden = bb["hidden_size"]
        self.lm_head = nn.Linear(hidden, self.vocab_size + 1, bias=False)
        self.backbone_model = Backbone(bb, self.num_codebooks, self.vocab_size)

        dd = dict(config["depth_decoder_config"])
        dd.setdefault("vocab_size", self.vocab_size)
        dd.setdefault("num_codebooks", self.num_codebooks)
        dd.setdefault("audio_embed_size", config.get("audio_embed_size") or hidden)
        dd.setdefault("backbone_hidden_size", hidden)
        self.depth_decoder = DepthDecoder(dd)

        te = config["text_encoder_config"]
        self.text_encoder = TextEncoder(te)
        self.text_encoder_proj = nn.Linear(te["hidden_size"], hidden, bias=False)
        self.tokenizer = None
        self.audio_tokenizer = None

    # ---- prompt -----------------------------------------------------------

    def _text_ids(self, text: str) -> mx.array:
        return mx.array(self.tokenizer.encode(text, add_special_tokens=True).ids)

    def _encode_reference(self, ref_audio) -> mx.array:
        if isinstance(ref_audio, (str, Path)):
            ref_audio = load_audio(str(ref_audio), self.sample_rate)
        audio = mx.array(ref_audio, dtype=mx.float32)
        audio = audio.reshape(1, 1, -1)
        return mx.transpose(self.audio_tokenizer.encode(audio), (0, 2, 1))  # [1, T, 16]

    def _prompt_embeddings(self, text, speaker, instruct, ref_codes, ref_text):
        segments = []
        if ref_codes is not None:
            segments.append(("text", self._text_ids(f"{speaker}{ref_text}")))
            segments.append(("audio", ref_codes))
        if instruct:
            segments.append(("text", self._text_ids(f"{speaker}<ins_bos>{instruct}<ins_eos>{text}")))
        else:
            segments.append(("text", self._text_ids(f"{speaker}{text}")))
        embs = []
        for kind, values in segments:
            if kind == "text":
                embs.append(self.text_encoder_proj(self.text_encoder(values[None, :])))
            else:
                embs.append(self.backbone_model.embed_tokens(values))
                eos = mx.full((1, 1, self.num_codebooks), self.codebook_eos_token_id)
                embs.append(self.backbone_model.embed_tokens(eos))
        return mx.concatenate(embs, axis=1)

    # ---- sampling ---------------------------------------------------------

    def _mask_reserved(self, logits):
        if self.codec_vocab_size >= self.vocab_size:
            return logits
        return logits.at[..., self.codec_vocab_size : self.vocab_size].add(-mx.inf)

    def _sample(self, logits, temperature, top_p, top_k, allow_eos=False):
        valid = self.vocab_size + 1 if allow_eos else self.vocab_size
        logits = self._mask_reserved(logits)[..., :valid]
        k = min(top_k, valid) if top_k else 0
        if k == valid:
            k = 0
        return sample(nn.log_softmax(logits, axis=-1), temperature, top_p, k)

    @staticmethod
    def _repetition_penalty(logits, tokens, penalty):
        if penalty == 1.0 or not tokens:
            return logits
        ids = mx.array(sorted({t for t in tokens if 0 <= t < logits.shape[-1]}), dtype=mx.int32)
        sel = mx.take(logits, ids, axis=-1)
        sel = mx.where(sel < 0, sel * penalty, sel / penalty)
        return mx.put_along_axis(logits, ids[None, :], sel, axis=-1)

    def _depth_tokens(self, first, cond_hidden, uncond_hidden, cfg_scale, temperature, top_p, top_k):
        depth = self.depth_decoder
        cond_cache = depth.model.make_cache()
        depth.start_frame(cond_hidden, cond_cache)
        uncond_cache = None
        if uncond_hidden is not None:
            uncond_cache = depth.model.make_cache()
            depth.start_frame(uncond_hidden, uncond_cache)
        token, sampled = first, []
        for head_idx in range(self.num_codebooks - 1):
            logits = depth.step_logits(cond_cache, head_idx, token)
            if uncond_cache is not None:
                u = depth.step_logits(uncond_cache, head_idx, token)
                logits = u + cfg_scale * (logits - u)
            token = self._sample(self._mask_reserved(logits), temperature, top_p, top_k).reshape(1)
            mx.async_eval(token)
            sampled.append(token)
        return [first, *mx.concatenate(sampled).tolist()]

    # ---- fast path (--fast): the whole depth-decoder frame as one compiled graph ----

    def _depth_frame_fast(self, first, cond_hidden, uncond_hidden, cfg_scale, temperature, top_p, top_k):
        """Same result as ``_depth_tokens`` but traced once with ``mx.compile`` and replayed.

        Every frame runs the identical op sequence with identical shapes (a fresh
        16-slot KV cache, 15 sampling steps), so one trace covers all frames: no
        Python re-tracing per step and MLX can fuse the elementwise kernels.
        """
        use_cfg = uncond_hidden is not None
        key = (use_cfg, float(cfg_scale), float(temperature), float(top_p), int(top_k))
        fns = getattr(self, "_depth_fns", None)
        if fns is None:
            fns = self._depth_fns = {}
        fn = fns.get(key)
        if fn is None:
            depth = self.depth_decoder

            def frame(first_tok, cond_h, *uncond):
                cond_cache = depth.model.make_cache()
                depth.start_frame(cond_h, cond_cache)
                uncond_cache = None
                if use_cfg:
                    uncond_cache = depth.model.make_cache()
                    depth.start_frame(uncond[0], uncond_cache)
                token, sampled = first_tok, []
                for head_idx in range(self.num_codebooks - 1):
                    logits = depth.step_logits(cond_cache, head_idx, token)
                    if use_cfg:
                        u = depth.step_logits(uncond_cache, head_idx, token)
                        logits = u + cfg_scale * (logits - u)
                    token = self._sample(self._mask_reserved(logits), temperature, top_p, top_k).reshape(1)
                    sampled.append(token)
                return mx.concatenate(sampled)

            fn = fns[key] = mx.compile(frame, inputs=mx.random.state, outputs=mx.random.state)
        args = (mx.array([first], dtype=mx.int32), cond_hidden)
        if use_cfg:
            args += (uncond_hidden,)
        return [first, *fn(*args).tolist()]

    # ---- generation -------------------------------------------------------

    def generate_segment(
        self, text, *, voice="S0", instruct=None, ref_codes=None, ref_text=None,
        cfg_scale=None, max_tokens=750, temperature=0.9, top_p=1.0, top_k=50,
        repetition_penalty=1.0, fast=False,
    ) -> mx.array:
        speaker = voice if voice.startswith("[") else f"[{voice}]"
        use_cfg = bool(instruct) and cfg_scale not in (None, 1.0)
        scale = 1.0 if cfg_scale is None else cfg_scale

        cond = self._prompt_embeddings(text, speaker, instruct, ref_codes, ref_text)
        cond_cache = self.backbone_model.make_cache()
        cond_h = self.backbone_model(input_embeddings=cond, cache=cond_cache)[:, -1, :]
        uncond_h = uncond_cache = None
        if use_cfg:
            uncond = self._prompt_embeddings(text, speaker, None, ref_codes, ref_text)
            uncond_cache = self.backbone_model.make_cache()
            uncond_h = self.backbone_model(input_embeddings=uncond, cache=uncond_cache)[:, -1, :]

        frames = []
        for _ in range(max_tokens):
            logits = self.lm_head(cond_h)
            if use_cfg:
                u = self.lm_head(uncond_h)
                logits = u + scale * (logits - u)
            logits = self._repetition_penalty(logits, [f[0] for f in frames], repetition_penalty)
            first = int(self._sample(self._mask_reserved(logits), temperature, top_p, top_k, allow_eos=True).item())
            if first == self.vocab_size:  # backbone EOS
                break
            depth_fn = self._depth_frame_fast if fast else self._depth_tokens
            frame = depth_fn(first, cond_h, uncond_h, scale, temperature, top_p, top_k)
            frames.append(frame)
            codes = mx.array(frame, dtype=mx.int32)[None, None, :]
            cond_h = self.backbone_model(input_ids=codes, cache=cond_cache)[:, -1, :]
            if use_cfg:
                uncond_h = self.backbone_model(input_ids=codes, cache=uncond_cache)[:, -1, :]

        if not frames:  # EOS before any audio: decode a dummy frame, like upstream
            frames = [[1] * self.num_codebooks]
        audio = self.audio_tokenizer.decode(mx.array(frames, dtype=mx.int32)[None])
        mx.eval(audio)
        return audio

    def generate(
        self, text: str, voice: Optional[str] = None, instruct: Optional[str] = None,
        ref_audio: Optional[Union[str, Path, np.ndarray, mx.array]] = None,
        ref_text: Optional[str] = None, cfg_scale: Optional[float] = None,
        max_tokens: int = 750, temperature: float = 0.9, top_p: float = 1.0,
        top_k: int = 50, repetition_penalty: float = 1.0, seed: Optional[int] = None,
        split_pattern: Optional[str] = "\n", verbose: bool = False, fast: bool = False,
    ) -> mx.array:
        """Synthesize ``text`` and return a 1-D float32 waveform at ``self.sample_rate``."""
        if seed is not None:
            mx.random.seed(seed)
        if ref_audio is not None and not ref_text:
            raise ValueError("Voice cloning requires ref_text along with ref_audio.")
        if split_pattern:
            raw = [s.strip() for s in re.split(split_pattern, text) if s.strip()]
            segments = [c for s in raw for c in split_long_segment(s)]
        else:
            segments = [text.strip()] if text.strip() else []
        segments = segments or [text]

        ref_codes = self._encode_reference(ref_audio) if ref_audio is not None else None
        pieces = []
        for i, seg in enumerate(segments):
            t0 = time.perf_counter()
            a = self.generate_segment(
                seg, voice=voice or "S0", instruct=instruct, ref_codes=ref_codes,
                ref_text=ref_text, cfg_scale=cfg_scale, max_tokens=max_tokens,
                temperature=temperature, top_p=top_p, top_k=top_k,
                repetition_penalty=repetition_penalty, fast=fast,
            )
            if verbose:
                dt, dur = time.perf_counter() - t0, a.shape[0] / self.sample_rate
                print(f"[segment {i + 1}/{len(segments)}] {dur:.2f}s audio in {dt:.2f}s "
                      f"(RTF {dt / max(dur, 1e-6):.2f}), peak mem {mx.get_peak_memory() / 1e9:.2f} GB")
            pieces.append(a)
        return mx.concatenate(pieces) if len(pieces) > 1 else pieces[0]


# =============================================================================
# Loading
# =============================================================================


def _load_safetensors(directory: Path) -> dict:
    weights = {}
    for f in sorted(directory.glob("*.safetensors")):
        weights.update(mx.load(str(f)))
    if not weights:
        raise FileNotFoundError(f"No .safetensors files in {directory}")
    return weights


def _sanitize_main(weights: dict) -> dict:
    out = {}
    for k, v in weights.items():
        if (
            k.startswith(("codec_model.", "embed_text_tokens."))  # bundled codec / unused at inference
            or k.endswith(".initialized")
            or "rotary_emb.inv_freq" in k
        ):
            continue
        out[k] = v
    # The backbone audio embedding is tied to the depth decoder's table.
    src, dst = "depth_decoder.model.embed_tokens", "backbone_model.embed_tokens.embed_audio_tokens"
    for suffix in ("weight", "scales", "biases"):
        if f"{src}.{suffix}" in out:
            out[f"{dst}.{suffix}"] = out[f"{src}.{suffix}"]
    return out


def load(model_path: Union[str, Path]) -> BreezeTTS:
    """Load a local Breeze-TTS-2 MLX checkpoint directory (bf16 or quantized)."""
    path = Path(model_path).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"Model directory not found: {path}")
    config = json.loads((path / "config.json").read_text())
    model = BreezeTTS(config)

    weights = _sanitize_main(_load_safetensors(path))
    quant = config.get("quantization") or config.get("quantization_config")
    if quant:
        group_size = quant.get("group_size", 64)

        def predicate(p, m):
            if not hasattr(m, "to_quantized"):
                return False
            if hasattr(m, "weight") and m.weight.shape[-1] % group_size != 0:
                return False
            return quant[p] if p in quant else f"{p}.scales" in weights

        nn.quantize(model, group_size=group_size, bits=quant["bits"],
                    mode=quant.get("mode", "affine"), class_predicate=predicate)
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    model.eval()

    from tokenizers import Tokenizer

    model.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))

    codec_path = path / "audio_tokenizer"
    codec = SpeechTokenizer(json.loads((codec_path / "config.json").read_text()))
    codec.load_weights(list(sanitize_codec_weights(_load_safetensors(codec_path)).items()), strict=True)
    q = codec.encoder_model.quantizer
    for layer in q.rvq_first.vq.layers + q.rvq_rest.vq.layers:
        layer.codebook.update_in_place()
    mx.eval(codec.parameters())
    codec.eval()
    model.audio_tokenizer = codec
    return model


# =============================================================================
# CLI
# =============================================================================


def main():
    p = argparse.ArgumentParser(description="Breeze-TTS-2 MLX inference (single file)")
    p.add_argument("--model", default=str(Path(__file__).parent / "Breeze-TTS-2-mlx"),
                   help="local model dir")
    p.add_argument("--text", required=True, help="text to speak; newlines split segments")
    p.add_argument("--instruct", "--instruction", default=None, help="voice design / direction prompt")
    p.add_argument("--ref-audio", "--ref_audio", default=None, help="reference clip for voice cloning")
    p.add_argument("--ref-text", "--ref_text", default=None, help="exact transcript of --ref-audio")
    p.add_argument("--voice", default="S0", help="speaker tag, e.g. S0..S9")
    p.add_argument("--cfg-scale", "--cfg_scale", type=float, default=None, help="CFG scale (with --instruct), e.g. 4")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--repetition-penalty", type=float, default=1.0)
    p.add_argument("--max-tokens", type=int, default=750, help="max frames per segment (12.5 frames = 1s)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("-o", "--output", default="output.wav")
    p.add_argument("--fast", action="store_true",
                   help="compile the depth decoder frame with mx.compile (first frame pays a one-off trace)")
    args = p.parse_args()

    t0 = time.perf_counter()
    model = load(args.model)
    print(f"Loaded {args.model} in {time.perf_counter() - t0:.1f}s")
    audio = model.generate(
        args.text, voice=args.voice, instruct=args.instruct, ref_audio=args.ref_audio,
        ref_text=args.ref_text, cfg_scale=args.cfg_scale, max_tokens=args.max_tokens,
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
        repetition_penalty=args.repetition_penalty, seed=args.seed, verbose=True,
        fast=args.fast,
    )
    save_wav(args.output, audio, model.sample_rate)
    print(f"Wrote {args.output} ({audio.shape[0] / model.sample_rate:.2f}s)")


if __name__ == "__main__":
    main()
