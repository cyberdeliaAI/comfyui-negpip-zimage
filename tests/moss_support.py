"""Small ComfyUI boundary doubles; projection/attention math uses real PyTorch."""
import copy
import importlib
import sys
import types
from contextlib import contextmanager
from unittest.mock import patch

import torch
from torch import nn

from src import negpip_moss as moss
from src.moss_prompt import CHAT_PREFIX, CHAT_SUFFIX


class HFTokenizer:
    is_fast = True

    def encode(self, text, add_special_tokens=False):
        return {CHAT_PREFIX: [1, 2, 3], CHAT_SUFFIX: [4, 5, 6, 7]}[text]

    def __call__(self, text, **kwargs):
        return {"input_ids": [100 + ord(c) for c in text],
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


class Tokenizer:
    def __init__(self):
        self.qwen35_9b = types.SimpleNamespace(tokenizer=HFTokenizer())
        self.seen = []

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        self.seen.append(text)
        ids = [1, 2, 3] + [100 + ord(c) for c in text.strip()] + [4, 5, 6, 7]
        return {moss.ENCODER: [[(i, 1.0) for i in ids]]}


class Encoder:
    def encode(self, rows):
        ids = torch.tensor(rows, dtype=torch.float32)
        out = ids[..., None] / 256 + torch.arange(4).reshape(1, 1, 4) / 8
        return out, torch.ones(1, 4), {"attention_mask": torch.ones_like(ids)}

    def encode_token_weights(self, pairs):
        return self.encode([[p[0] for p in row] for row in pairs])


class Patcher:
    def __init__(self, model):
        self.model = model
        self.model_options = {"user_patch": "preserved"}
        self.object_patches = {}
        self.wrappers = {}

    def clone(self):
        result = copy.copy(self)
        result.model_options = dict(self.model_options)
        result.object_patches = dict(self.object_patches)
        result.wrappers = dict(self.wrappers)
        return result

    def get_model_object(self, key):
        if key in self.object_patches:
            return self.object_patches[key]
        obj = self.model
        for attr in key.split("."):
            obj = getattr(obj, attr)
        return obj

    def add_object_patch(self, key, value):
        self.object_patches[key] = value

    def add_wrapper_with_key(self, kind, key, wrapper):
        self.wrappers[(kind, key)] = wrapper


class Clip:
    def __init__(self):
        self.patcher = Patcher(types.SimpleNamespace(qwen35_9b=Encoder()))
        self.tokenizer = Tokenizer()

    def clone(self):
        result = copy.copy(self)
        result.patcher = self.patcher.clone()
        return result

    def tokenize(self, text):
        return self.tokenizer.tokenize_with_weights(text)

    def encode_from_tokens_scheduled(self, tokens):
        with applied(self.patcher):
            result = self.patcher.model.qwen35_9b.encode_token_weights(tokens[moss.ENCODER])
        return [[result[0], dict(result[2])]]


@contextmanager
def applied(patcher):
    originals = []
    try:
        for path, value in patcher.object_patches.items():
            parts = path.split(".")
            obj = patcher.model
            for part in parts[:-1]:
                obj = getattr(obj, part)
            name = parts[-1]
            # Restore bound methods by removing the temporary instance override.
            existed = name in vars(obj)
            originals.append((obj, name, existed, getattr(obj, name)))
            setattr(obj, name, value)
        yield
    finally:
        for obj, name, existed, value in reversed(originals):
            if existed:
                setattr(obj, name, value)
            else:
                delattr(obj, name)


def attention(q, k, v):
    return torch.nn.functional.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]


class TextBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(4, 12)

    def forward(self, x):
        return x + attention(*self.qkv(x).chunk(3, dim=-1))


class MainBlock(nn.Module):
    def __init__(self, fused):
        super().__init__()
        self.fused = fused
        self.proj = nn.ModuleDict({"qkv": nn.Linear(4, 12)} if fused else
                                  {key: nn.Linear(4, 4) for key in ("q", "k", "v")})

    def forward(self, x):
        qkv = self.proj["qkv"](x).chunk(3, dim=-1) if self.fused else [self.proj[key](x) for key in ("q", "k", "v")]
        return x + attention(*qkv)


class Diffusion(nn.Module):
    def __init__(self, fused=True):
        super().__init__()
        self.layers = nn.ModuleList([MainBlock(fused), MainBlock(fused)])
        self.text_embedder = nn.Module()
        self.text_embedder.blocks = nn.ModuleList([TextBlock(), TextBlock()])

    def forward(self, x, timestep, context, transformer_options=None, **kwargs):
        for block in self.text_embedder.blocks:
            context = block(context)
        length = x.shape[-2] * x.shape[-1]
        seq = torch.cat((x.flatten(2).transpose(1, 2), context), dim=1)
        for block in self.layers:
            seq = block(seq)
        return seq[:, :length].transpose(1, 2).reshape_as(x)


class BaseModel:
    def extra_conds(self, **kwargs):
        return {"original": "preserved"}


class MOSSImage(BaseModel):
    def __init__(self, fused=True):
        self.diffusion_model = Diffusion(fused)


@contextmanager
def comfy_boundary():
    names = ["comfy", "comfy.conds", "comfy.model_base", "comfy.patcher_extension",
             "comfy.ldm", "comfy.ldm.lumina", "comfy.ldm.lumina.model",
             "comfy.model_patcher", "comfy.sd", "comfy_api", "comfy_api.latest"]
    modules = {name: types.ModuleType(name) for name in names}
    for name, module in modules.items():
        module.__path__ = []
        if "." in name:
            parent, attr = name.rsplit(".", 1)
            setattr(modules[parent], attr, module)
    base = modules["comfy.model_base"]
    base.BaseModel, base.MOSSImage = BaseModel, MOSSImage
    for name in ("Anima", "Flux", "Lumina2", "SDXL", "SDXLRefiner", "Krea2"):
        setattr(base, name, type(name, (BaseModel,), {}))
    modules["comfy.ldm.lumina.model"].JointAttention = object
    modules["comfy.ldm.lumina.model"].NextDiT = object
    modules["comfy.model_patcher"].ModelPatcher = Patcher
    modules["comfy.sd"].CLIP = Clip
    modules["comfy.conds"].CONDRegular = lambda x: ("regular", x)
    modules["comfy.conds"].CONDConstant = lambda x: ("constant", x)
    modules["comfy.patcher_extension"].WrappersMP = types.SimpleNamespace(DIFFUSION_MODEL="diffusion")
    port = types.SimpleNamespace(
        Input=lambda name, **options: types.SimpleNamespace(id=name, **options),
        Output=types.SimpleNamespace,
    )
    modules["comfy_api.latest"].io = types.SimpleNamespace(
        ComfyNode=object, NodeOutput=lambda *args: args, Schema=types.SimpleNamespace,
        Model=port, Clip=port, String=port, Boolean=port, Float=port, Conditioning=port,
    )
    helpers = {
        "advanced_encode_compat": ["patch_advanced_encode"],
        "cosmos_attention": ["patch_cosmos_attention"],
        "negpip_anima": ["anima_diffusion_negpip_wrapper", "anima_extra_conds_negpip"],
        "negpip_sd": ["encode_token_weights_negpip", "sd_attn2_negpip"],
        "negpip_zimage": ["NEGPIP_STRENGTH_KEY", "NEGPIP_SUFFIX_LENGTH_KEY", "NEGPIP_TOKENS_KEY",
                           "lumina_diffusion_negpip_wrapper", "make_joint_attention_forward_negpip",
                           "make_zimage_tokenize_with_weights", "zimage_encode_token_weights_negpip"],
    }
    for name, attrs in helpers.items():
        module = types.ModuleType("src." + name)
        for attr in attrs:
            setattr(module, attr, None)
        modules[module.__name__] = module
    with patch.dict(sys.modules, modules):
        previous = sys.modules.pop("src.nodes", None)
        try:
            nodes = importlib.import_module("src.nodes")
            yield types.SimpleNamespace(nodes=nodes, model_base=base)
        finally:
            sys.modules.pop("src.nodes", None)
            if previous is not None:
                sys.modules["src.nodes"] = previous
