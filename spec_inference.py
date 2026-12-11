#!/usr/bin/env python3
"""Breeze-TTS-2 inference with speculative depth decoding (depth drafter).

Text in, wav out. Uses the backbone and depth decoder of ``breeze_tts.py`` unchanged, but replaces the
15 sequential depth-decoder steps per frame with draft-and-verify: a small drafter
(``depth_drafter_model.safetensors``, trained in ``claude_drafter.ipynb``) guesses the next ``k`` codes,
and one depth-decoder call checks them all. This is standard speculative sampling, so the output
distribution is exactly the depth decoder's.

Examples:
    python spec_inference.py --text "The old lighthouse keeper climbed the stairs every evening." -o out.wav
    python spec_inference.py --text "Hello there." --k 2 --voice S3 --seed 0
    python spec_inference.py --text "Hello there." --compare        # orig vs compiled baseline vs spec, same seed

Dependencies: mlx, numpy, tokenizers, plus ``breeze_tts.py`` next to this file.
"""

import argparse
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_unflatten

import breeze_tts as bt

HERE = Path(__file__).resolve().parent
TAP_LAYERS = (3, 7)   # intermediate depth layers fed to the drafter, besides the final output
CACHE_SIZE = 16       # a frame never has more than 16 depth positions / 14 drafter positions
LAST_CODEBOOK = 15    # codes 0..15 per frame: code 0 comes from the backbone, 1..15 from the depth decoder


# =============================================================================
# Shared model handles (filled in by `setup`)
# =============================================================================

model = None              # the loaded BreezeTTS
depth_model = None        # model.depth_decoder.model
depth_heads = None        # (15, hidden, vocab): head j predicts code j+1
vocab_size = None         # 2051 codes per codebook
num_codebooks = None      # 16


def setup(loaded_model):
    global model, depth_model, depth_heads, vocab_size, num_codebooks
    model = loaded_model
    depth_model = loaded_model.depth_decoder.model
    depth_heads = loaded_model.depth_decoder.codebooks_head.weight
    vocab_size = depth_model.vocab_size
    num_codebooks = depth_model.num_codebooks


# =============================================================================
# Sampling helpers
# =============================================================================


def sampling_probs(logits, temperature, top_k):
    """The exact distribution model._sample draws from: reserved ids masked, top-k, temperature. fp32."""
    logits = model._mask_reserved(logits.astype(mx.float32))

    if temperature == 0:
        is_max = logits == logits.max(axis=-1, keepdims=True)
        return is_max.astype(mx.float32)

    log_probs = nn.log_softmax(logits, axis=-1)
    if top_k:
        kth_largest = mx.sort(log_probs, axis=-1)[..., -top_k][..., None]
        log_probs = mx.where(log_probs >= kth_largest, log_probs, -mx.inf)
    return mx.softmax(log_probs / temperature, axis=-1)


def gumbel_sample(probs, noise):
    """Sample from probs (..., V) using uniform noise (..., V): argmax(log p + Gumbel noise).

    Taking the noise as an input (instead of drawing it inside) lets the sampling live inside mx.compile.
    """
    noise = mx.clip(noise, 1e-12, 1.0 - 1e-7)
    gumbel = -mx.log(-mx.log(noise))
    return mx.argmax(mx.log(probs) + gumbel, axis=-1).astype(mx.int32)


def uniform_noise(*shape):
    return mx.random.uniform(shape=shape)


def embed_codes(codes, codebooks):
    """Depth-decoder input embedding of `codes` (1, n), where codes[:, i] belongs to codebook codebooks[i]."""
    return depth_model.embed_tokens(codes + codebooks * vocab_size)


# =============================================================================
# The drafter (inference parts only)
# =============================================================================
# Drafter position i (0..13) gets code i+1 and the depth feature after code i, and predicts code i+2
# with depth head i+1. Its "true feature" fuses the final depth output with two intermediate layers
# (EAGLE-3 style). When it drafts on its own, it feeds back its own normed output instead.


class DepthDrafter(nn.Module):
    def __init__(self, cfg, num_taps=len(TAP_LAYERS), num_layers=1):
        super().__init__()
        dim, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        self.tap_norms = [nn.RMSNorm(dim, eps=eps) for _ in range(num_taps)]
        self.fuse = nn.Linear(dim * (1 + num_taps), dim, bias=False)
        self.fc = nn.Linear(2 * dim, dim, bias=False)
        self.layers = [bt.TransformerBlock(cfg, qk_norm=False) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(dim, eps=eps)

    def fuse_depth_features(self, depth_out, taps):
        """Combine the depth decoder's final output with its tapped intermediate layers."""
        normed_taps = [norm(tap) for norm, tap in zip(self.tap_norms, taps)]
        return self.fuse(mx.concatenate([depth_out, *normed_taps], axis=-1))

    def input_from(self, code_embeds, features):
        """Drafter input: the embedded code next to the feature it follows."""
        code_embeds = depth_model.inputs_embeds_projector(code_embeds).astype(features.dtype)
        return self.fc(mx.concatenate([code_embeds, features], axis=-1))

    def __call__(self, x, keys, values, offset):
        new_keys, new_values = [], []
        for layer, layer_keys, layer_values in zip(self.layers, keys, values):
            x, layer_keys, layer_values = attention_block(layer, x, layer_keys, layer_values, offset)
            new_keys.append(layer_keys)
            new_values.append(layer_values)
        return self.norm(x), new_keys, new_values


def load_drafter(path, num_taps=2, num_layers=1):
    """Load the drafter in bf16. It shares the depth decoder's embedding, input projector and heads."""
    cfg = dict(model.config["depth_decoder_config"])
    drafter = DepthDrafter(cfg, num_taps=num_taps, num_layers=num_layers)
    drafter.update(tree_unflatten(list(mx.load(str(path)).items())))
    drafter.set_dtype(mx.bfloat16)
    # set_dtype is lazy: without this eval, every compiled draft call would re-read and convert fp32 weights
    mx.eval(drafter.parameters())
    drafter.eval()
    return drafter


# =============================================================================
# Compiled, static-cache speculative depth decoding
# =============================================================================
# KV caches are fixed (1, n_kv, 16, head_dim) buffers written with mx.slice_update. A position mask hides
# stale entries, so rolling back after a rejected draft is free: just write over them next round.
# Draft, verify and accept/resample are each one mx.compile'd graph with sampling inside,
# so one speculative round = 1 draft call + 1 verify call + 1 host sync.


def attention_block(layer, x, keys, values, offset):
    """One transformer block over x (1, n, dim) at positions offset..offset+n-1, with a static KV cache."""
    attn = layer.self_attn
    batch, n, _ = x.shape

    x_normed = layer.input_layernorm(x)
    q = attn.q_proj(x_normed).reshape(batch, n, attn.n_heads, -1).transpose(0, 2, 1, 3)
    k = attn.k_proj(x_normed).reshape(batch, n, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    v = attn.v_proj(x_normed).reshape(batch, n, attn.n_kv_heads, -1).transpose(0, 2, 1, 3)
    q = attn.rope(q, offset=offset)
    k = attn.rope(k, offset=offset)

    # write the new keys / values into the cache at `offset`
    keys = mx.slice_update(keys, k.astype(keys.dtype), offset.reshape(1), axes=(2,))
    values = mx.slice_update(values, v.astype(values.dtype), offset.reshape(1), axes=(2,))

    # causal mask over the whole buffer: query i sees cache slots 0..offset+i
    slot = mx.arange(keys.shape[2])[None, :]
    query_pos = (offset + mx.arange(n))[:, None]
    mask = slot <= query_pos

    out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=attn.scale, mask=mask)
    h = x + attn.o_proj(out.transpose(0, 2, 1, 3).reshape(batch, n, -1))
    h = h + layer.mlp(layer.post_attention_layernorm(h))
    return h, keys, values


def empty_cache(num_layers, num_kv_heads, head_dim, dtype=mx.bfloat16):
    zeros = mx.zeros((1, num_kv_heads, CACHE_SIZE, head_dim), dtype)
    return [zeros] * num_layers, [zeros] * num_layers


class SpecDecoder:
    """Compiled baseline + speculative depth decoding. The drafter weights are baked into the compiled graphs."""

    def __init__(self, drafter=None, k=3, temperature=0.9, top_k=50):
        self.drafter = drafter
        self.k = k
        self.temperature = temperature
        self.top_k = top_k

        depth_cfg = model.config["depth_decoder_config"]
        self.depth_cache = empty_cache(len(depth_model.layers), depth_cfg["num_key_value_heads"],
                                       depth_cfg["head_dim"])
        if drafter is not None:
            self.draft_cache = empty_cache(len(drafter.layers), depth_cfg["num_key_value_heads"],
                                           depth_cfg["head_dim"])

        self._start = mx.compile(self.start_frame)
        self._plain_step = mx.compile(self.plain_step)
        self._verify = mx.compile(self.verify)
        if drafter is not None:
            self._draft = mx.compile(self.draft)

    def probs(self, logits):
        return sampling_probs(logits, self.temperature, self.top_k)

    # ---- graphs that get compiled -------------------------------------------

    def depth_forward(self, codes, codebooks, offset, keys, values, prefix=None):
        """Run the depth decoder on codes (1, n), where codes[:, i] is of codebook codebooks[i],
        starting at depth position `offset`. `prefix` (the backbone hidden state) is prepended if given.

        Returns the normed output, the tapped layers, logits from head codebooks[i] at each position,
        and the updated cache.
        """
        x = embed_codes(codes, codebooks[None])
        if prefix is not None:
            x = mx.concatenate([prefix, x], axis=1)
        x = depth_model.inputs_embeds_projector(x)

        taps, new_keys, new_values = [], [], []
        for i, layer in enumerate(depth_model.layers):
            x, layer_keys, layer_values = attention_block(layer, x, keys[i], values[i], offset)
            new_keys.append(layer_keys)
            new_values.append(layer_values)
            if i in TAP_LAYERS:
                taps.append(x)
        out = depth_model.norm(x)

        if prefix is not None:  # drop the prefix position, only code positions produce logits
            out = out[:, 1:]
            taps = [tap[:, 1:] for tap in taps]

        heads = mx.take(depth_heads, codebooks, axis=0)                     # (n, hidden, vocab)
        logits = (out.transpose(1, 0, 2) @ heads).transpose(1, 0, 2)          # (1, n, vocab)
        return out, taps, logits, new_keys, new_values

    def start_frame(self, hidden, code0, keys, values, noise):
        """Prefill [backbone hidden, code 0] and sample code 1."""
        prefix = hidden[:, None, :].astype(mx.bfloat16)
        out, taps, logits, keys, values = self.depth_forward(
            code0, mx.array([0]), mx.array(0), keys, values, prefix=prefix)
        code1 = gumbel_sample(self.probs(logits), noise)
        return out, taps, code1, keys, values

    def plain_step(self, code, codebook, keys, values, noise):
        """Feed code of `codebook` (at depth position codebook+1) and sample the next code."""
        _, _, logits, keys, values = self.depth_forward(code, codebook.reshape(1), codebook + 1, keys, values)
        next_code = gumbel_sample(self.probs(logits), noise)
        return next_code, keys, values

    def draft(self, depth_out, taps, codes, draft_pos, keys, values, noise):
        """Draft len(noise) codes on top of the known ones.

        depth_out / taps: depth features for the drafter positions draft_pos..last-1 that are not in
        the drafter cache yet, and codes are the matching known codes (codebooks draft_pos+1..last).
        Returns the drafted codes for codebooks last+1.., their draft probabilities, and the cache.
        """
        num_new, num_drafts = depth_out.shape[1], noise.shape[1]
        last = draft_pos + num_new  # the last known codebook

        # catch the drafter up on the true depth features
        codebooks = draft_pos + 1 + mx.arange(num_new)
        features = self.drafter.fuse_depth_features(depth_out, taps)
        x = self.drafter.input_from(embed_codes(codes, codebooks[None]), features)
        g, keys, values = self.drafter(x, keys, values, draft_pos)
        g = g[:, -1:]

        # then draft one code at a time, feeding back the drafter's own output
        drafts, draft_probs = [], []
        for j in range(num_drafts):
            head = mx.take(depth_heads, last + j, axis=0)
            q = self.probs(g @ head)                                           # (1, 1, vocab)
            code = gumbel_sample(q, noise[:, j : j + 1])                      # (1, 1)
            drafts.append(code)
            draft_probs.append(q)
            if j < num_drafts - 1:
                x = self.drafter.input_from(embed_codes(code, last + 1 + j), g)
                g, keys, values = self.drafter(x, keys, values, last + j)

        return mx.concatenate(drafts, axis=1), mx.concatenate(draft_probs, axis=1), keys, values

    def verify(self, codes, last, keys, values, drafts, draft_probs, accept_noise, resample_noise):
        """Check the drafts with one depth-decoder call (standard speculative sampling).

        codes = [code `last`, drafts...] (the final draft is left out if nothing follows it).
        Returns the depth features, the cache, how many drafts were accepted, and a candidate code for
        each position: the resampled replacement at the first rejection, or a bonus code if all pass.
        """
        num_drafts, num_fed = drafts.shape[1], codes.shape[1]
        codebooks = last + mx.arange(num_fed)
        out, taps, logits, keys, values = self.depth_forward(codes, codebooks, last + 1, keys, values)
        target_probs = self.probs(logits)                                        # (1, num_fed, vocab)
        target_at_drafts = target_probs[:, :num_drafts]

        # accept draft i with probability min(1, p(draft) / q(draft)), stop at the first rejection
        p = mx.take_along_axis(target_at_drafts, drafts[..., None], axis=-1)[..., 0]
        q = mx.take_along_axis(draft_probs, drafts[..., None], axis=-1)[..., 0]
        accepted = (accept_noise * q < p).astype(mx.int32)
        num_accepted = mx.cumprod(accepted, axis=1).sum(axis=1)                  # (1,)

        # on rejection, resample from the residual max(0, p - q), normalized
        residual = mx.maximum(target_at_drafts - draft_probs, 0.0)
        residual_sum = residual.sum(-1, keepdims=True)
        resample_probs = mx.where(residual_sum > 0,
                                  residual / mx.maximum(residual_sum, 1e-20),
                                  target_at_drafts)

        # if every draft was accepted, the extra fed position gives a bonus code for free
        if num_fed > num_drafts:
            resample_probs = mx.concatenate([resample_probs, target_probs[:, num_drafts:]], axis=1)

        candidates = gumbel_sample(resample_probs, resample_noise[:, : resample_probs.shape[1]])
        return out, taps, keys, values, num_accepted, candidates

    # ---- per-frame drivers ---------------------------------------------------

    def baseline(self, code0, hidden):
        """Plain depth decoding (no drafter), compiled: 15 depth calls, no host sync until the end."""
        keys, values = self.depth_cache
        code0 = mx.array([[code0]], dtype=mx.int32)
        _, _, code, keys, values = self._start(hidden, code0, keys, values, uniform_noise(1, 1, vocab_size))
        codes = [code0, code]
        for codebook in range(1, LAST_CODEBOOK):
            code, keys, values = self._plain_step(code, mx.array(codebook), keys, values,
                                                  uniform_noise(1, 1, vocab_size))
            codes.append(code)
        return mx.concatenate(codes, axis=1)[0].tolist()

    def spec(self, code0, hidden, k=None, stats=None):
        """Speculative depth decoding for one frame: code 0 (from the backbone) + hidden (1, 2048) -> 16 codes."""
        k = k or self.k
        keys, values = self.depth_cache
        draft_keys, draft_values = self.draft_cache

        code0 = mx.array([[code0]], dtype=mx.int32)
        out, taps, code1, keys, values = self._start(hidden, code0, keys, values, uniform_noise(1, 1, vocab_size))
        codes = [code0, code1]

        # depth features the drafter has not seen yet, starting at drafter position draft_pos
        pending_out = out[:, -1:]
        pending_taps = [tap[:, -1:] for tap in taps]
        draft_pos = 0
        last = 1   # the last known codebook
        rounds = 0

        while last < LAST_CODEBOOK:
            rounds += 1
            num_drafts = min(k, LAST_CODEBOOK - last)

            known_codes = mx.concatenate(codes[draft_pos + 1 : last + 1], axis=1)
            drafts, draft_probs, draft_keys, draft_values = self._draft(
                pending_out, pending_taps, known_codes, mx.array(draft_pos), draft_keys, draft_values,
                uniform_noise(1, num_drafts, vocab_size))

            # feed code `last` and the drafts, but never code 15 (nothing comes after it)
            if last + num_drafts < LAST_CODEBOOK:
                num_fed = num_drafts + 1
            else:
                num_fed = num_drafts
            fed_codes = mx.concatenate([codes[last], drafts], axis=1)[:, :num_fed]

            out, taps, keys, values, num_accepted, candidates = self._verify(
                fed_codes, mx.array(last), keys, values, drafts, draft_probs,
                uniform_noise(1, num_drafts), uniform_noise(1, num_fed, vocab_size))
            num_accepted = int(num_accepted.item())   # the one host sync per round

            # keep the accepted drafts, plus the resampled code (or the bonus code)
            for j in range(num_accepted):
                codes.append(drafts[:, j : j + 1])
            if num_accepted < candidates.shape[1]:
                codes.append(candidates[:, num_accepted : num_accepted + 1])

            # the verified positions become the drafter's next true features
            pending_out = out[:, : num_accepted + 1]
            pending_taps = [tap[:, : num_accepted + 1] for tap in taps]
            draft_pos = last
            last = len(codes) - 1

            if stats is not None:
                stats["accepted"] = stats.get("accepted", 0) + num_accepted
                stats["drafted"] = stats.get("drafted", 0) + num_drafts

        if stats is not None:
            stats["rounds"] = stats.get("rounds", 0) + rounds
            stats["frames"] = stats.get("frames", 0) + 1
        return mx.concatenate(codes, axis=1)[0].tolist()


# =============================================================================
# End-to-end generation
# =============================================================================


def generate_segment(text, decoder=None, k=None, mode="spec", voice="S0", max_tokens=750, temperature=0.9,
                     top_k=50, stats=None, timings=None):
    """model.generate_segment (no CFG / cloning) with the depth step swapped. mode is one of:
    'spec' (drafter + verify), 'baseline' (compiled, no drafter) or 'orig' (model._depth_tokens).
    Returns the audio and the number of frames generated. If `timings` is a dict, the seconds spent in
    each stage ('prompt', 'frames', 'decode') are added to it."""
    timings = {} if timings is None else timings

    # text encoder (T5Gemma) + backbone prefill
    start = time.perf_counter()
    speaker = voice if voice.startswith("[") else f"[{voice}]"
    prompt = model._prompt_embeddings(text, speaker, None, None, None)
    cache = model.backbone_model.make_cache()
    hidden = model.backbone_model(input_embeddings=prompt, cache=cache)[:, -1, :]
    mx.eval(hidden)   # MLX is lazy: force the prompt work to happen here, not inside the first frame
    timings["prompt"] = timings.get("prompt", 0.0) + time.perf_counter() - start

    # backbone + depth decoder, one frame at a time
    start = time.perf_counter()
    frames = []
    for _ in range(max_tokens):
        logits = model._mask_reserved(model.lm_head(hidden))
        code0 = int(model._sample(logits, temperature, 1.0, top_k, allow_eos=True).item())
        if code0 == model.vocab_size:  # backbone EOS
            break

        if mode == "spec":
            frame = decoder.spec(code0, hidden, k=k, stats=stats)
        elif mode == "baseline":
            frame = decoder.baseline(code0, hidden)
        else:
            frame = model._depth_tokens(code0, hidden, None, 1.0, temperature, 1.0, top_k)
        frames.append(frame)

        frame_ids = mx.array(frame, dtype=mx.int32)[None, None, :]
        hidden = model.backbone_model(input_ids=frame_ids, cache=cache)[:, -1, :]

    timings["frames"] = timings.get("frames", 0.0) + time.perf_counter() - start

    # codec decoder: codes -> waveform
    start = time.perf_counter()
    num_frames = len(frames)
    if not frames:  # EOS before any audio: decode a dummy frame, like breeze_tts
        frames = [[1] * num_codebooks]
    audio = model.audio_tokenizer.decode(mx.array(frames, dtype=mx.int32)[None])
    mx.eval(audio)
    timings["decode"] = timings.get("decode", 0.0) + time.perf_counter() - start
    return audio, num_frames


def generate(text, decoder=None, k=None, mode="spec", voice="S0", max_tokens=750, temperature=0.9, top_k=50,
             seed=None, stats=None):
    """Newlines split segments (long ones are split further), like breeze_tts.generate.
    Returns the audio and a dict of timing info."""
    if seed is not None:
        mx.random.seed(seed)
    lines = [line.strip() for line in re.split("\n", text) if line.strip()]
    segments = [chunk for line in lines for chunk in bt.split_long_segment(line)] or [text]

    start = time.perf_counter()
    pieces, num_frames, timings = [], 0, {}
    for segment in segments:
        audio, n = generate_segment(segment, decoder, k, mode, voice, max_tokens, temperature, top_k, stats,
                                    timings)
        pieces.append(audio)
        num_frames += n
    audio = mx.concatenate(pieces) if len(pieces) > 1 else pieces[0]
    mx.eval(audio)
    seconds = time.perf_counter() - start

    info = {
        "frames": num_frames,
        "seconds": seconds,                    # everything: text encoder -> backbone/depth -> codec decode
        "prompt_s": timings["prompt"],         # text encoder + backbone prefill
        "frames_s": timings["frames"],         # backbone + depth decoder, all frames
        "decode_s": timings["decode"],         # codec decoder
        "ms_per_frame": 1000 * timings["frames"] / max(num_frames, 1),
        "audio_s": audio.shape[0] / model.sample_rate,
    }
    return audio, info


def warmup(decoder, k, voice, temperature, top_k):
    """mx.compile traces once per input shape (prefill length x number of drafts). Pay that up front."""
    mx.random.seed(1234)
    mode = "spec" if decoder.drafter is not None else "baseline"
    generate("Warm up.", decoder, k=k, mode=mode, voice=voice, max_tokens=30,
             temperature=temperature, top_k=top_k)


# =============================================================================
# CLI
# =============================================================================


def main():
    p = argparse.ArgumentParser(description="Breeze-TTS-2 MLX inference with a speculative depth drafter")
    p.add_argument("--text", required=True, help="text to speak; newlines split segments")
    p.add_argument("--model", default=str(HERE / "Breeze-TTS-2-mlx"), help="Breeze-TTS-2 MLX model dir")
    p.add_argument("--drafter", default=str(HERE / "depth_drafter_model.safetensors"), help="drafter weights")
    p.add_argument("--mode", choices=["spec", "baseline", "orig"], default="spec",
                   help="spec: drafter + verify | baseline: compiled, no drafter | orig: breeze_tts _depth_tokens")
    p.add_argument("--k", type=int, default=3, help="drafts per round")
    p.add_argument("--voice", default="S0", help="speaker tag, e.g. S0..S9")
    p.add_argument("--temperature", type=float, default=0.9)
    p.add_argument("--top-k", type=int, default=50)
    p.add_argument("--max-tokens", type=int, default=750, help="max frames per segment (12.5 frames = 1s)")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--no-warmup", action="store_true", help="skip the compile warm-up (first frames will be slow)")
    p.add_argument("--compare", action="store_true", help="run orig, baseline and spec with the same seed")
    p.add_argument("-o", "--output", default="output.wav")
    args = p.parse_args()

    start = time.perf_counter()
    setup(bt.load(args.model))
    drafter = None
    if args.mode == "spec" or args.compare:
        drafter = load_drafter(args.drafter)
    decoder = SpecDecoder(drafter, k=args.k, temperature=args.temperature, top_k=args.top_k)
    print(f"loaded model + drafter in {time.perf_counter() - start:.1f}s")

    if not args.no_warmup and args.mode != "orig":
        start = time.perf_counter()
        warmup(decoder, args.k, args.voice, args.temperature, args.top_k)
        print(f"compile warm-up {time.perf_counter() - start:.1f}s")

    modes = ["orig", "baseline", "spec"] if args.compare else [args.mode]
    seed = args.seed
    if seed is None and args.compare:
        seed = 0
    output = Path(args.output)

    for mode in modes:
        stats = {}
        start = time.perf_counter()
        audio, info = generate(args.text, decoder, k=args.k, mode=mode, voice=args.voice,
                               max_tokens=args.max_tokens, temperature=args.temperature, top_k=args.top_k,
                               seed=seed, stats=stats)
        path = output.with_name(f"{output.stem}_{mode}{output.suffix}") if args.compare else output
        bt.save_wav(path, audio, model.sample_rate)
        total = time.perf_counter() - start   # text in -> wav file written

        rtf = info["seconds"] / max(info["audio_s"], 1e-6)
        line = f"{mode:8s} {info['frames']} frames, {info['ms_per_frame']:.1f} ms/frame (backbone+depth), RTF {rtf:.2f}"
        if stats:
            accept_rate = stats["accepted"] / max(stats["drafted"], 1)
            depth_calls = 1 + stats["rounds"] / max(stats["frames"], 1)
            line += f" | accept {accept_rate:.2f} | depth calls/frame {depth_calls:.1f} (plain: 15)"
        print(f"{line} -> {path}")
        print(f"{'':8s} total {total:.2f}s for {info['audio_s']:.2f}s of audio "
              f"(text encoder + prefill {info['prompt_s']:.2f}s, frames {info['frames_s']:.2f}s, "
              f"codec decode {info['decode_s']:.2f}s, wav write {total - info['seconds']:.2f}s)")


if __name__ == "__main__":
    main()
