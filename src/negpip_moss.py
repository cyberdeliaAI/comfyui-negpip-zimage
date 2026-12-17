"""Single-pass NegPiP for native ComfyUI MOSS-Image and Turbo/DMD LoRAs."""

from __future__ import annotations

import math
from contextvars import ContextVar
from dataclasses import dataclass
from functools import partial

import torch

from .moss_prompt import compile_moss_prompt, parse_moss_prompt, token_scales

PATCH_KEY = "cyberdelia_negpip_moss"
ENCODER = "qwen35_9b"
STRENGTH_KEY = PATCH_KEY + "_strength"
_ORIGINAL = "_cyberdelia_moss_negpip_original"


def encode_moss_prompt(clip, positive, negative):
    """Use one native user turn for all spans, plus the sampler's empty branch."""
    compiled = compile_moss_prompt(positive, negative)
    text, scales = parse_moss_prompt(compiled)
    tokens = clip.tokenize(text)
    weights = None
    if scales:
        tokenizer = getattr(clip.tokenizer, ENCODER).tokenizer
        row = token_scales(tokenizer, tokens[ENCODER], text, scales)
        weights = torch.tensor([row], dtype=torch.float32)
        if not torch.isfinite(weights).all():
            raise ValueError("MOSS NegPiP weights must be finite.")

    conditioning = clip.encode_from_tokens_scheduled(tokens)
    if weights is not None:
        if not conditioning:
            raise RuntimeError("MOSS NegPiP received no conditioning from the text encoder.")
        for embeddings, metadata in conditioning:
            if embeddings.ndim != 3 or embeddings.shape[1] != weights.shape[1]:
                raise ValueError("MOSS NegPiP text encoding changed the token sequence length.")
            metadata[STRENGTH_KEY] = weights.to(embeddings.device)
    empty = clip.encode_from_tokens_scheduled(clip.tokenize(""))
    return conditioning, empty, compiled


def _repeat_batch(tensor, count):
    if tensor.shape[0] < 1:
        raise ValueError("MOSS NegPiP received an empty conditioning batch.")
    if tensor.shape[0] == count:
        return tensor
    return tensor.repeat((math.ceil(count / tensor.shape[0]),) + (1,) * (tensor.ndim - 1))[:count]


@dataclass
class _Runtime:
    text_scales: torch.Tensor
    image_tokens: int
    mean_weights: torch.Tensor | None = None


_RUNTIME = ContextVar("cyberdelia_moss_negpip_runtime", default=None)


def _original_callable(fn):
    return getattr(fn, "__dict__", {}).get(_ORIGINAL, fn)


def _scale_values(output, fused, text_only):
    runtime = _RUNTIME.get()
    if runtime is None:
        return output
    scales = runtime.text_scales
    start = 0 if text_only else runtime.image_tokens
    if output.ndim != 3 or output.shape[0] != scales.shape[0] or output.shape[1] != start + scales.shape[1]:
        raise ValueError("MOSS NegPiP projection shape does not match the text/image token layout.")
    result = output.clone()
    if fused:
        if output.shape[-1] % 3:
            raise ValueError("MOSS NegPiP expected a fused QKV projection with three equal parts.")
        value_start = output.shape[-1] * 2 // 3
    else:
        value_start = 0
    values = result[:, start:, value_start:]
    factors = scales.to(values)[..., None]
    if runtime.mean_weights is None:
        values.mul_(factors)
    else:
        # Scale around the mean of the unweighted text tokens. The mean is
        # different for each batch item and each block, including refiners.
        reference = torch.bmm(runtime.mean_weights.to(values), values)
        values.mul_(factors).addcmul_(reference, 1 - factors)
    return result


def make_projection_forward(original, *, fused, text_only):
    # A shared model may still have the previous prompt's object patches loaded
    # while another clone is being prepared. Never wrap our own V flip twice.
    original = _original_callable(original)

    def forward(*args, **kwargs):
        return _scale_values(original(*args, **kwargs), fused, text_only)

    setattr(forward, _ORIGINAL, original)
    return forward


def moss_diffusion_wrapper(executor, *args, prompt_mean=1.0, **kwargs):
    # ContextVar state belongs to this call, including nested calls and failures.
    token = _RUNTIME.set(None)
    try:
        strength = kwargs.pop(STRENGTH_KEY, None)
        if strength is None:
            return executor(*args, **kwargs)
        if kwargs.get("ref_latents") or kwargs.get("ref_kv") is not None:
            raise ValueError(
                "MOSS NegPiP currently supports text-to-image and latent refinement, not reference-image editing."
            )

        options = args[3] if len(args) > 3 else kwargs.get("transformer_options")
        groups = (options or {}).get("cond_or_uncond", ())
        if groups and all(group == 1 for group in groups):
            return executor(*args, **kwargs)
        if any(group == 1 for group in groups):
            raise ValueError("MOSS NegPiP expects separate positive and negative conditioning batches.")
        x = args[0] if args else kwargs.get("x")
        context = args[2] if len(args) > 2 else kwargs.get("context")
        if not torch.is_tensor(x) or x.ndim != 4 or not torch.is_tensor(context) or context.ndim != 3:
            raise ValueError("MOSS NegPiP requires native MOSS image latents and text conditioning.")
        batch, length, _ = context.shape
        if (
            x.shape[0] != batch
            or not torch.is_tensor(strength)
            or strength.ndim != 2
            or strength.shape[1] != length
        ):
            raise ValueError("MOSS NegPiP weights do not match the conditioning shape.")
        scales = _repeat_batch(strength, batch).to(context)
        if not torch.isfinite(scales).all():
            raise ValueError("MOSS NegPiP weights must be finite.")
        mean_weights = None
        if prompt_mean:
            neutral = (scales == 1).float()
            normalizer = neutral.sum(dim=1, keepdim=True).clamp_min(1)
            mean_weights = (neutral * (prompt_mean / normalizer)).unsqueeze(1).to(context)
        _RUNTIME.set(_Runtime(scales, x.shape[-2] * x.shape[-1], mean_weights))
        # The token sequence is already complete. Native masks, position IDs
        # and attention bias all describe the same sequence.
        return executor(*args, **kwargs)
    finally:
        _RUNTIME.reset(token)


def patch_moss_negpip(model, clip, *, text_refiners=False, prompt_mean=1.0):
    """Patch the native MOSS transformer, leaving the Qwen encoder intact."""
    import comfy.conds
    import comfy.patcher_extension

    if not 0 <= prompt_mean <= 1:
        raise ValueError("MOSS prompt mean must be between 0 and 1.")
    settings = (text_refiners, prompt_mean)
    existing = model.model_options.get(PATCH_KEY)
    if existing != clip.patcher.model_options.get(PATCH_KEY):
        raise ValueError("Connect a matching MOSS model and CLIP from the same branch.")
    if existing is not None:
        if existing != settings:
            raise ValueError("Change MOSS NegPiP settings on the original node instead of stacking nodes.")
        return model.clone(), clip.clone()
    if model.model_options.get("ppm_negpip") or clip.patcher.model_options.get("ppm_negpip"):
        raise ValueError("Do not combine MOSS NegPiP with a separate upstream NegPiP patch.")

    m, c = model.clone(), clip.clone()
    encoder = getattr(c.patcher.model, ENCODER, None)
    tokenizer = getattr(c.tokenizer, ENCODER, None)
    hf_tokenizer = getattr(tokenizer, "tokenizer", None)
    if encoder is None or hf_tokenizer is None:
        raise ValueError("MOSS NegPiP requires Qwen3.5-9B loaded with CLIPLoader type 'moss_image'.")
    diffusion = m.get_model_object("diffusion_model")
    patched_main = patched_text = 0
    for name, block in diffusion.named_modules():
        if name.startswith("layers.") and name.count(".") == 1:
            projections = getattr(block, "proj", {})
            key = "qkv" if "qkv" in projections else "v"
            if key not in projections:
                raise ValueError(f"MOSS NegPiP cannot locate the V projection in {name}.")
            path = f"diffusion_model.{name}.proj.{key}.forward"
            m.add_object_patch(
                path, make_projection_forward(m.get_model_object(path), fused=key == "qkv", text_only=False)
            )
            patched_main += 1
        elif text_refiners and name.startswith("text_embedder.blocks.") and name.count(".") == 2:
            projection = getattr(block, "qkv", None)
            if projection is None:
                raise ValueError(f"MOSS NegPiP cannot locate the text-refiner QKV projection in {name}.")
            path = f"diffusion_model.{name}.qkv.forward"
            m.add_object_patch(
                path, make_projection_forward(m.get_model_object(path), fused=True, text_only=True)
            )
            patched_text += 1
    if not patched_main or (text_refiners and not patched_text):
        raise ValueError("MOSS NegPiP requires ComfyUI's native MOSS transformer and text-refiner blocks.")

    original_extra_conds = _original_callable(m.get_model_object("extra_conds"))

    def extra_conds(*args, **kwargs):
        out = original_extra_conds(*args, **kwargs)
        if kwargs.get(STRENGTH_KEY) is not None:
            out[STRENGTH_KEY] = comfy.conds.CONDRegular(kwargs[STRENGTH_KEY])
        return out

    setattr(extra_conds, _ORIGINAL, original_extra_conds)
    m.add_object_patch("extra_conds", extra_conds)
    m.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
        PATCH_KEY,
        partial(moss_diffusion_wrapper, prompt_mean=prompt_mean),
    )
    m.model_options[PATCH_KEY] = settings
    c.patcher.model_options[PATCH_KEY] = settings
    return m, c
