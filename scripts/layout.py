"""Prepare the text-only GGUF and the native bank layout for the pinned checkpoint."""
import json
import struct
import sys
from pathlib import Path

weight = Path(sys.argv[1]).resolve()
with weight.open("rb") as stream:
    length = struct.unpack("<Q", stream.read(8))[0]
    header = json.loads(stream.read(length))
base = 8 + length
assert weight.stat().st_size == 19526019168
with Path("experts.layout").open("w") as manifest:
    print(weight, file=manifest)
    for layer in range(24):
        for projection, stem in enumerate(("w13", "w2")):
            name = f"model.llm.layers.{layer}.mlp.experts.{stem}_weight"
            cols = 2304 if projection == 0 else 1152
            low = layer < 20
            def offset(suffix, dtype, shape):
                item = header[name + suffix]
                assert item["dtype"] == dtype and item["shape"] == shape, name + suffix
                return base + item["data_offsets"][0]
            packed = offset("", "U8" if low else "F8_E4M3", [128, 2304, cols // (2 if low else 1)])
            scale = offset("_scale", "F8_E4M3" if low else "U8", [128, 2304, cols // (16 if low else 32)])
            amax = offset("_amax","F32",[128]) if low else 0
            denominator = offset("_outer_scale_denominator","F32",[1]) if low else 0
            print(layer, projection, packed, scale, amax, denominator, file=manifest)
