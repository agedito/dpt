from __future__ import annotations

import onnx
import onnxruntime as ort
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable

LogFn = Callable[[str], None]


@dataclass
class ParamDef:
    name: str
    type: str        # "file" | "string" | "int" | "float" | "bool" | "select"
    label: str
    default: Any
    description: str = ""
    options: list[str] = field(default_factory=list)   # for "select"
    required: bool = False


class BaseConverter(ABC):
    id: str
    name: str
    description: str
    params: list[ParamDef]

    @abstractmethod
    def convert(self, params: dict, log: LogFn) -> list[str]:
        """Run conversion. Call log() for progress. Return list of output paths."""
        ...

    # ── Shared helpers ────────────────────────────────────────────────────────

    @staticmethod
    def simplify(path: str, log: LogFn) -> None:
        try:
            import onnxsim
            log("Simplifying with onnxsim ...")
            m = onnx.load(path)
            m_sim, ok = onnxsim.simplify(m)
            if ok:
                onnx.save(m_sim, path)
                log("Simplification OK.")
            else:
                log("Simplification: no changes.")
        except ImportError:
            log("WARNING: onnxsim not installed — skipping simplification.")

    @staticmethod
    def verify(path: str, feed: dict, log: LogFn) -> None:
        log("Verifying with onnxruntime ...")
        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        outs = sess.run(None, feed)
        shapes = [o.shape for o in outs]
        log(f"OK  outputs: {shapes}")
