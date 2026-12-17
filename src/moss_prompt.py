"""Preserve MOSS's native prompt and map explicit weights to its Qwen tokens."""

from __future__ import annotations

import json
import math
import re

from .prompt_merge import merge_prompts

CHAT_PREFIX = "<|im_start|>user\n"
CHAT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n"
_WEIGHT_END = re.compile(r"(?<!\\):\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*$")


def _layout_end(text):
    """Treat a leading JSON object, including captions and printable text, as data."""
    start = len(text) - len(text.lstrip())
    if not text.startswith("{", start):
        return 0
    try:
        _, end = json.JSONDecoder().raw_decode(text, start)
    except json.JSONDecodeError:
        return 0
    return end


def compile_moss_prompt(positive, negative):
    # The shared tag parser normalizes commas and newlines. Never round-trip
    # positive prose or a MOSS layout through it.
    neg = merge_prompts("", negative)
    if not neg:
        return positive
    if not positive.strip():
        return neg
    layout_end = _layout_end(positive)
    if layout_end and not positive[layout_end:].strip():
        return positive + "\n" + neg
    return positive + (" " if positive.rstrip().endswith((".", ",")) else ", ") + neg


def _groups(text, start):
    """Find balanced explicit groups, leaving ordinary parentheses literal."""
    stack, groups = [], {}
    for match in re.finditer(r"(?<!\\)[()]", text[start:]):
        index = start + match.start()
        if match[0] == "(":
            stack.append(index)
        elif stack:
            opening = stack.pop()
            suffix = _WEIGHT_END.search(text, opening + 1, index)
            if suffix:
                weight = float(suffix[1])
                if not math.isfinite(weight):
                    raise ValueError("MOSS NegPiP weights must be finite.")
                groups[opening] = (suffix.start(), index + 1, weight)
    return groups


def parse_moss_prompt(compiled):
    """Return plain text and one signed multiplier per character, before BPE."""
    layout_end = _layout_end(compiled)
    groups = _groups(compiled, layout_end)
    if not groups:
        return compiled, []

    chars = list(compiled[:layout_end])
    scales = [1.0] * layout_end
    stack = []
    weight = 1.0
    i = layout_end
    while i < len(compiled):
        if stack and i == stack[-1][0]:
            _, i, weight = stack.pop()
        elif i in groups:
            end, after, factor = groups[i]
            if factor == 0:
                # Remove only the delimiter adjacent to a deleted span.
                i = after
                while i < len(compiled) and compiled[i].isspace():
                    i += 1
                if i < len(compiled) and compiled[i] == ",":
                    i += 1
                    while i < len(compiled) and compiled[i].isspace():
                        i += 1
                elif i == len(compiled):
                    while len(chars) > layout_end and (chars[-1].isspace() or chars[-1] == ","):
                        chars.pop()
                        scales.pop()
                continue
            stack.append((end, after, weight))
            weight *= factor
            if not math.isfinite(weight):
                raise ValueError("MOSS NegPiP weights must be finite.")
            i += 1
        else:
            # Mirror ComfyUI's unescaping before Qwen tokenization.
            if compiled.startswith((r"\(", r"\)"), i):
                i += 1
            chars.append(compiled[i])
            scales.append(weight)
            i += 1

    text = "".join(chars)
    if all(scale == 1 for scale in scales):
        return text, []
    # The native thinking template strips the user turn at both ends.
    start = len(text) - len(text.lstrip())
    return text.strip(), scales[start : len(text.rstrip())]


def _token_offsets(tokenizer, text, ids):
    if getattr(tokenizer, "is_fast", False):
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        if encoded["input_ids"] != ids:
            raise ValueError("MOSS NegPiP cannot align Qwen tokens with the native prompt.")
        return encoded["offset_mapping"]

    # Older Transformers versions use the Python Qwen2 byte-level tokenizer.
    # A single Unicode character may span several tokens. Map every byte back
    # to its character instead of decoding incomplete UTF-8 fragments.
    raw = text.encode("utf-8")
    byte_chars = [i for i, char in enumerate(text) for _ in char.encode("utf-8")]
    offsets = []
    pos = 0
    for token in tokenizer.convert_ids_to_tokens(ids):
        piece = bytes(tokenizer.byte_decoder[c] for c in token)
        if not piece or not raw.startswith(piece, pos):
            raise ValueError("MOSS NegPiP cannot align Qwen bytes with the native prompt.")
        offsets.append((byte_chars[pos], byte_chars[pos + len(piece) - 1] + 1))
        pos += len(piece)
    if pos != len(raw):
        raise ValueError("MOSS NegPiP encountered a truncated text sequence.")
    return offsets


def token_scales(tokenizer, rows, text, scales):
    """Align the exact native token stream, including neutral chat markers."""
    if len(rows) != 1:
        raise ValueError("MOSS NegPiP requires one native MOSS text-encoder sequence.")
    ids = [pair[0] for pair in rows[0]]
    prefix = tokenizer.encode(CHAT_PREFIX, add_special_tokens=False)
    suffix = tokenizer.encode(CHAT_SUFFIX, add_special_tokens=False)
    if not prefix or not suffix or ids[: len(prefix)] != prefix or ids[-len(suffix) :] != suffix:
        raise ValueError("MOSS NegPiP requires the native MOSS thinking-enabled chat template.")
    content = ids[len(prefix) : -len(suffix)]
    offsets = _token_offsets(tokenizer, text, content)
    if len(offsets) != len(content) or len(scales) != len(text):
        raise ValueError("MOSS NegPiP token offsets do not match the prompt.")

    weights = [1.0] * len(prefix)
    for start, end in offsets:
        # Qwen frequently merges the preceding space with the next word.
        # Only non-space characters determine the token's weight.
        active = {scales[i] for i in range(start, end) if not text[i].isspace() and scales[i] != 1}
        if len(active) > 1:
            raise ValueError(
                "MOSS NegPiP found different weights in one token. Separate the words with a space."
            )
        weights.append(next(iter(active), 1.0))
    return weights + [1.0] * len(suffix)
