"""Register both MiniMax H3 packages from a single ComfyUI checkout."""
from importlib import import_module

memory = import_module(".ComfyUI-H3-ExactMasterMemory", __name__)
longedit = import_module(".ComfyUI-H3RD-LongEdit", __name__)

NODE_CLASS_MAPPINGS = {**memory.NODE_CLASS_MAPPINGS, **longedit.NODE_CLASS_MAPPINGS}
NODE_DISPLAY_NAME_MAPPINGS = {
    **memory.NODE_DISPLAY_NAME_MAPPINGS,
    **longedit.NODE_DISPLAY_NAME_MAPPINGS,
}
WEB_DIRECTORY = "./web"
