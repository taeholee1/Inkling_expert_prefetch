"""Prepare the dense text GGUF and locate the original packed expert banks."""
import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
REV = "7a67ae2314b44ef05c87fd1d4d311c58aaeb18f6"
SHARD = "model-00001-of-00001.safetensors"
SHA = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Use a local copy of the pinned checkpoint")
    args = parser.parse_args()
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve()
    else:
        from huggingface_hub import snapshot_download
        checkpoint = Path(snapshot_download("thinkingmachines/Inkling-2-Mini", revision=REV,
            local_dir=ROOT/"work"/REV, allow_patterns=[SHARD, "*.json", "chat_template.jinja", "tiktoken/*"]))
    shard = checkpoint/SHARD
    with shard.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA:
            raise ValueError("Main shard differs from the pinned checkpoint")
    output = ROOT/"work"/"model"
    output.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, str(ROOT/"scripts/layout.py"), str(shard)], cwd=output, check=True)
    target = output/"dense.gguf"
    temp = output/"dense.partial.gguf"
    subprocess.run([sys.executable, str(ROOT/"work/llama.cpp/convert_hf_to_gguf.py"),
                    str(checkpoint), "--outtype", "auto", "--outfile", str(temp)],
                   env={**os.environ, "INKLING_NATIVE_EXPORT":"1"}, check=True)
    temp.replace(target)
    print(target)

if __name__ == "__main__":
    main()
