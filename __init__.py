from comfy_api.latest import ComfyExtension, io
from typing_extensions import override

from .src.nodes import NODES

WEB_DIRECTORY = "./web"


class NegPipPromptExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return list(NODES)


async def comfy_entrypoint():
    return NegPipPromptExtension()
