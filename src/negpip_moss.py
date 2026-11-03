"""NegPiP for native ComfyUI MOSS-Image, including SFT + Turbo/DMD LoRAs.

Negative spans are encoded separately using MOSS's own Qwen3.5 chat template.
Only their attention V projections receive the signed magnitude. Projection
wrappers preserve native Q/K normalization, RoPE, attention backends and LoRAs,
including fused QKV weights. No model weights or global forwards are replaced.
"""

from __future__ import annotations

import copy
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial
import math
import re

import torch


PATCH_KEY = "cyberdelia_negpip_moss"
ENCODER = "qwen35_9b"
TOKENS_KEY = PATCH_KEY + "_tokens"
STRENGTH_KEY = PATCH_KEY + "_strength"
SUFFIX_KEY = PATCH_KEY + "_suffix_length"
_ORIGINAL = "_cyberdelia_moss_negpip_original"

CHAT_PREFIX = "<|im_start|>user\n"
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
_WEIGHTED_SPAN = re.compile(
    r"(?<!\\)\(([^()]*?):\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*\)"
)


class _MossTokens(list):
    """Carry separately tokenized negative spans to the encoder patch."""


def has_negative_weights(text):
    return any(float(match[2]) < 0 for match in _WEIGHTED_SPAN.finditer(text))


def make_moss_tokenizer(original):
    def tokenize(text, return_word_ids=False, **kwargs):
        spans = []
        removed = False

        def extract(match):
            nonlocal removed
            weight = float(match[2])
            if not math.isfinite(weight):
                raise ValueError("MOSS NegPiP weights must be finite.")
            if weight <= 0:
                removed = True
                if weight < 0 and match[1].strip():
                    spans.append((match[1].strip(), weight))
                return " "
            return match[0]

        clean = _WEIGHTED_SPAN.sub(extract, text)
        if removed:
            clean = re.sub(r",\s*(?=,)", "", clean).strip(" ,\n\t")
        result = original(clean, return_word_ids=return_word_ids, **kwargs)
        if not spans:
            return result
        if ENCODER not in result:
            raise ValueError("MOSS NegPiP requires CLIPLoader type 'moss_image'.")
        tokens = _MossTokens(result[ENCODER])
        tokens.negative_spans = [
            (original(span, **kwargs)[ENCODER], weight) for span, weight in spans
        ]
        result = {**result, ENCODER: tokens}
        return result

    return tokenize


def moss_encode_token_weights(original_encode, encoder, hf_tokenizer, token_pairs):
    # The normal positive-only path is left bit-for-bit unchanged.
    result = original_encode(token_pairs)
    spans = getattr(token_pairs, "negative_spans", ())
    if not spans:
        return result

    prefix = hf_tokenizer.encode(CHAT_PREFIX, add_special_tokens=False)
    suffix = hf_tokenizer.encode(CHAT_SUFFIX, add_special_tokens=False)
    if not prefix or not suffix:
        raise ValueError("Unable to identify the MOSS Qwen3.5 chat template.")
    if len(token_pairs) != 1:
        raise ValueError("MOSS NegPiP requires a single native MOSS text-encoder sequence.")
    positive_ids = [pair[0] for pair in token_pairs[0]]
    if positive_ids[:len(prefix)] != prefix or positive_ids[-len(suffix):] != suffix:
        raise ValueError("MOSS NegPiP requires the native MOSS thinking-enabled chat template.")
    embeddings = result[0]
    negatives, strengths = [], []
    for rows, weight in spans:
        if len(rows) != 1:
            raise ValueError("MOSS NegPiP negative spans must fit in one text-encoder sequence.")
        ids = [pair[0] for pair in rows[0]]
        if ids[:len(prefix)] != prefix or ids[-len(suffix):] != suffix:
            raise ValueError("MOSS NegPiP requires the native MOSS thinking-enabled chat template.")
        end = len(ids) - len(suffix)
        if end <= len(prefix):
            raise ValueError("MOSS NegPiP negative span has no content tokens.")
        encoded = encoder.encode([ids])[0]
        if encoded.shape[1] != len(ids):
            raise ValueError("MOSS NegPiP text encoding changed the token sequence length.")
        content = encoded[:1, len(prefix):end].to(embeddings)
        negatives.append(content)
        strengths.extend([weight] * content.shape[1])

    extra = dict(result[2]) if len(result) > 2 and result[2] else {}
    extra[TOKENS_KEY] = torch.cat(negatives, dim=1)
    extra[STRENGTH_KEY] = torch.tensor(strengths, dtype=torch.float32,
                                      device=embeddings.device).unsqueeze(0)
    extra[SUFFIX_KEY] = len(suffix)
    # The original attention mask describes the untouched positive embeddings.
    # Injection and any attention-bias extension happen together in the DiT.
    return (result[0], result[1], extra)


def validate_moss_conditioning(conditioning):
    for _, metadata in conditioning:
        tokens, strength = metadata.get(TOKENS_KEY), metadata.get(STRENGTH_KEY)
        if (torch.is_tensor(tokens) and tokens.ndim == 3 and tokens.shape[1] > 0
                and torch.is_tensor(strength) and strength.shape == tokens.shape[:2]
                and torch.isfinite(strength).all() and (strength < 0).all()
                and isinstance(metadata.get(SUFFIX_KEY), int)):
            return
    raise RuntimeError(
        "MOSS NegPiP negative-token metadata was lost during text encoding. "
        "Connect this node's conditioning directly to the sampler; do not re-encode compiled_prompt."
    )


def _repeat_batch(tensor, count):
    if tensor.shape[0] < 1:
        raise ValueError("MOSS NegPiP received an empty conditioning batch.")
    if tensor.shape[0] == count:
        return tensor
    return tensor.repeat((math.ceil(count / tensor.shape[0]),) +
                         (1,) * (tensor.ndim - 1))[:count]


@dataclass
class _Runtime:
    text_scales: torch.Tensor
    image_tokens: int


_RUNTIME = ContextVar("cyberdelia_moss_negpip_runtime", default=None)


def _original_callable(fn):
    return getattr(fn, "__dict__", {}).get(_ORIGINAL, fn)


def _scale_values(output, fused, text_only):
    runtime = _RUNTIME.get()
    if runtime is None:
        return output
    scales = runtime.text_scales
    start = 0 if text_only else runtime.image_tokens
    if (output.ndim != 3 or output.shape[0] != scales.shape[0]
            or output.shape[1] != start + scales.shape[1]):
        raise ValueError("MOSS NegPiP projection shape does not match the text/image token layout.")
    result = output.clone()
    if fused:
        if output.shape[-1] % 3:
            raise ValueError("MOSS NegPiP expected a fused QKV projection with three equal parts.")
        value_start = output.shape[-1] * 2 // 3
    else:
        value_start = 0
    result[:, start:, value_start:] *= scales.to(device=output.device, dtype=output.dtype)[..., None]
    return result


def make_projection_forward(original, *, fused, text_only):
    # A shared model may still have the previous prompt's object patches loaded
    # while another clone is being prepared. Never wrap our own V flip twice.
    original = _original_callable(original)

    def forward(*args, **kwargs):
        return _scale_values(original(*args, **kwargs), fused, text_only)
    setattr(forward, _ORIGINAL, original)
    return forward


def moss_diffusion_wrapper(executor, *args, **kwargs):
    # ContextVar state belongs to this call, including nested calls and failures.
    token = _RUNTIME.set(None)
    try:
        negatives = kwargs.pop(TOKENS_KEY, None)
        strength = kwargs.pop(STRENGTH_KEY, None)
        suffix = kwargs.pop(SUFFIX_KEY, None)
        if negatives is None:
            if strength is not None or suffix is not None:
                raise ValueError("MOSS NegPiP received incomplete negative-token metadata.")
            return executor(*args, **kwargs)
        if (kwargs.get("ref_latents") is not None and len(kwargs["ref_latents"])) or kwargs.get("ref_kv") is not None:
            raise ValueError("MOSS NegPiP currently supports text-to-image and latent refinement, not reference-image editing.")

        mutable = list(args)
        options = mutable[3] if len(mutable) > 3 else kwargs.get("transformer_options", {})
        groups = options.get("cond_or_uncond", ()) if options is not None else ()
        if groups and all(group == 1 for group in groups):
            return executor(*args, **kwargs)
        if any(group == 1 for group in groups):
            raise ValueError("MOSS NegPiP expects separate positive and negative conditioning batches.")
        x = mutable[0] if mutable else kwargs.get("x")
        context = mutable[2] if len(mutable) > 2 else kwargs.get("context")
        if not torch.is_tensor(x) or x.ndim != 4 or not torch.is_tensor(context) or context.ndim != 3:
            raise ValueError("MOSS NegPiP requires native MOSS image latents and text conditioning.")
        batch, length, width = context.shape
        if x.shape[0] != batch or not isinstance(suffix, int) or not 0 < suffix < length:
            raise ValueError("MOSS NegPiP conditioning batch or template suffix is invalid.")
        if (not torch.is_tensor(negatives) or negatives.ndim != 3
                or negatives.shape[-1] != width or negatives.shape[1] < 1
                or not torch.is_tensor(strength) or strength.shape != negatives.shape[:2]):
            raise ValueError("MOSS NegPiP negative embeddings and strengths have incompatible shapes.")
        negatives = _repeat_batch(negatives, batch).to(context)
        strength = _repeat_batch(strength, batch).to(device=context.device)
        if not torch.isfinite(strength).all() or not (strength < 0).all():
            raise ValueError("MOSS NegPiP strengths must be finite negative numbers.")
        count = negatives.shape[1]
        insert_at = length - suffix
        context = torch.cat((context[:, :insert_at], negatives, context[:, insert_at:]), dim=1)
        if len(mutable) > 2:
            mutable[2] = context
        else:
            kwargs["context"] = context

        bias = kwargs.get("context_attention_bias")
        if bias is not None:
            if bias.ndim != 2 or bias.shape[1] != length:
                raise ValueError("MOSS NegPiP attention bias does not match the positive prompt length.")
            zeros = bias.new_zeros((bias.shape[0], count))
            kwargs["context_attention_bias"] = torch.cat((bias[:, :insert_at], zeros, bias[:, insert_at:]), dim=1)

        scales = context.new_ones((batch, context.shape[1]))
        scales[:, insert_at:insert_at + count] = strength.to(scales)
        _RUNTIME.set(_Runtime(scales, x.shape[-2] * x.shape[-1]))
        return executor(*mutable, **kwargs)
    finally:
        _RUNTIME.reset(token)


def patch_moss_negpip(model, clip):
    """Clone and patch a native MOSS MODEL and matching Qwen3.5 CLIP."""
    import comfy.conds
    import comfy.patcher_extension

    model_patched = bool(model.model_options.get(PATCH_KEY))
    clip_patched = bool(clip.patcher.model_options.get(PATCH_KEY))
    if model_patched != clip_patched:
        raise ValueError("Connect a matching MOSS model and CLIP; one input already carries a MOSS NegPiP patch.")
    if model_patched:
        return model.clone(), clip.clone()
    if model.model_options.get("ppm_negpip") or clip.patcher.model_options.get("ppm_negpip"):
        raise ValueError("Do not combine MOSS NegPiP with a separate upstream NegPiP patch.")

    m, c = model.clone(), clip.clone()
    encoder = getattr(c.patcher.model, ENCODER, None)
    tokenizer = getattr(c.tokenizer, ENCODER, None)
    hf_tokenizer = getattr(tokenizer, "tokenizer", None)
    if encoder is None or hf_tokenizer is None:
        raise ValueError("MOSS NegPiP requires Qwen3.5-9B loaded with CLIPLoader type 'moss_image'.")
    c.tokenizer = copy.copy(c.tokenizer)
    c.tokenizer.tokenize_with_weights = make_moss_tokenizer(c.tokenizer.tokenize_with_weights)
    original_encode = _original_callable(encoder.encode_token_weights)
    encode_patch = partial(moss_encode_token_weights, original_encode, encoder, hf_tokenizer)
    setattr(encode_patch, _ORIGINAL, original_encode)
    c.patcher.add_object_patch(f"{ENCODER}.encode_token_weights", encode_patch)

    diffusion = m.get_model_object("diffusion_model")
    patched_main = patched_text = 0
    for name, block in diffusion.named_modules():
        if name.startswith("layers.") and name.count(".") == 1:
            projections = getattr(block, "proj", {})
            key = "qkv" if "qkv" in projections else "v"
            if key not in projections:
                raise ValueError(f"MOSS NegPiP cannot locate the V projection in {name}.")
            projection = projections[key]
            m.add_object_patch(f"diffusion_model.{name}.proj.{key}.forward",
                               make_projection_forward(projection.forward, fused=key == "qkv", text_only=False))
            patched_main += 1
        elif name.startswith("text_embedder.blocks.") and name.count(".") == 2:
            projection = getattr(block, "qkv", None)
            if projection is None:
                raise ValueError(f"MOSS NegPiP cannot locate the text-refiner QKV projection in {name}.")
            m.add_object_patch(f"diffusion_model.{name}.qkv.forward",
                               make_projection_forward(projection.forward, fused=True, text_only=True))
            patched_text += 1
    if not patched_main or not patched_text:
        raise ValueError("MOSS NegPiP requires ComfyUI's native MOSS transformer and text-refiner blocks.")

    original_extra_conds = _original_callable(m.model.extra_conds)

    def extra_conds(*args, **kwargs):
        out = original_extra_conds(*args, **kwargs)
        for key in (TOKENS_KEY, STRENGTH_KEY):
            if kwargs.get(key) is not None:
                out[key] = comfy.conds.CONDRegular(kwargs[key])
        if kwargs.get(SUFFIX_KEY) is not None:
            out[SUFFIX_KEY] = comfy.conds.CONDConstant(int(kwargs[SUFFIX_KEY]))
        return out

    setattr(extra_conds, _ORIGINAL, original_extra_conds)
    m.add_object_patch("extra_conds", extra_conds)
    m.add_wrapper_with_key(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
                           PATCH_KEY, moss_diffusion_wrapper)
    m.model_options[PATCH_KEY] = True
    c.patcher.model_options[PATCH_KEY] = True
    return m, c
