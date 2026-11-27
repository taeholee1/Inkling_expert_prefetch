"""Recreate the frozen 50-task suite from the public sanitized MBPP dataset."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen

SOURCE = "https://raw.githubusercontent.com/google-research/google-research/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/sanitized-mbpp.json"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", type=Path, help="Use a previously downloaded sanitized-mbpp.json")
    args = parser.parse_args()
    selection = json.loads(Path(__file__).with_name("selection.json").read_text())
    raw = args.source.read_bytes() if args.source else urlopen(SOURCE, timeout=60).read()
    assert hashlib.sha256(raw).hexdigest() == selection["source_sha256"]
    source = {t["task_id"]: t for t in json.loads(raw)}
    rows = []
    for num in selection["selected"]:
        x = source[num]
        code = x["code"].replace("\r\n","\n").strip()+"\n"
        called = {n.func.id for test in x["test_list"] for n in ast.walk(ast.parse(test))
                  if isinstance(n,ast.Call) and isinstance(n.func,ast.Name)}
        fn, = [n for n in ast.parse(code).body if isinstance(n,ast.FunctionDef) and n.name in called]
        sig = f"def {fn.name}({ast.unparse(fn.args)})"
        prompt = ("\n<|message_user|><|content_text|>"+x["prompt"].strip()+
                  "\nImplement "+sig+" in Python. Return the complete Python code in one code block."+
                  "<|end_message|><|message_model|><|content_text|>```python\n")
        rows.append(dict(name=f"MBPP/{num}",id=num,entry_point=fn.name,prompt=prompt,reference=code,
                         tests=x["test_list"],test_imports=x["test_imports"]))
    encoded = (json.dumps(rows,indent=2)+"\n").encode()
    assert hashlib.sha256(encoded).hexdigest() == selection["suite_sha256"]
    args.output.mkdir(parents=True,exist_ok=True)
    (args.output/"suite.json").write_bytes(encoded)
    for i in range(2):
        block=args.output/f"block-{i}"
        block.mkdir(exist_ok=True)
        (block/"suite.json").write_text(json.dumps(rows[i*25:(i+1)*25],indent=2)+"\n")

if __name__=="__main__":
    main()
