"""Read one task at a time. Row zero anchors the last prompt token."""
import json
from pathlib import Path
import numpy as np

STEP = np.dtype([("hidden","<f2",2304),("logits","<f2",128),("scores","<f4",128),("ids","u1",8)])
ROW = np.dtype([("token","<i4"),("embedding","<f2",2304),("layer",STEP,48)])
assert ROW.itemsize == 263044

def read_task(folder):
    folder=Path(folder)
    info=json.loads((folder/"response.json").read_text())
    rows=np.memmap(folder/"trace.bin",mode="r",dtype=ROW)
    np.testing.assert_array_equal(rows["token"],[info["prompt_ids"][-1],*info["generated_ids"]])
    return rows,info

def lookahead_examples(rows,target_step):
    """48 chronological applications. At steps 0/1 no same-token two-step history exists."""
    if not 2 <= target_step < 48: raise ValueError("target_step must be between 2 and 47")
    return (rows["embedding"][1:], rows["layer"]["hidden"][:-1,target_step],
            rows["layer"]["hidden"][1:,target_step-2], rows["layer"]["ids"][1:,target_step])

def validate(folder):
    rows,info=read_task(folder)
    for start in range(0,len(rows),32):
        segment=rows[start:start+32]
        for field in [segment["embedding"],*[segment["layer"][key] for key in ("hidden","logits","scores")]]:
            if not np.isfinite(field).all(): raise ValueError("nonfinite trace feature")
    return info
