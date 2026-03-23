from .dpt_hf import DPTHuggingFaceConverter

REGISTRY: dict[str, type] = {
    c.id: c
    for c in [DPTHuggingFaceConverter]
}

__all__ = ["REGISTRY"]
