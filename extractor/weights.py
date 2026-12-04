"""Read a .safetensors file with numpy only (format: u64 header length, JSON header, raw bytes)."""
import json
import struct
from pathlib import Path

import numpy as np

_DTYPES = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32}


def load_safetensors(path) -> dict[str, np.ndarray]:
    path = Path(path)
    with open(path, "rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(n))
    base = 8 + n
    buf = np.memmap(path, dtype=np.uint8, mode="r", offset=base)
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        lo, hi = meta["data_offsets"]
        arr = buf[lo:hi].view(_DTYPES[meta["dtype"]]).reshape(meta["shape"])
        out[name] = arr
    return out
