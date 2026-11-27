"""Aggregate a live run or recompute the published numbers from the per-task measurements."""
import argparse
import json
from pathlib import Path
import numpy as np

MODES = ("exact","forced8","drop10","drop20")
HERE = Path(__file__).resolve().parent

def collect(folder):
    rows=[]
    for b in range(2):
        block=folder/f"block-{b}"
        tasks=json.loads((block/"suite.json").read_text())
        data={m:json.loads((block/f"{m}-quality.json").read_text()) for m in MODES}
        grades={m:json.loads((block/f"{m}-grades.json").read_text()) for m in MODES}
        for i,t in enumerate(tasks):
            exact=data["exact"][i]
            row={"id":t["id"],"reference_tokens":len(exact["reference_ids"]),"prompt_tokens":exact["prompt_tokens"]}
            for mode in MODES:
                x=data[mode][i]
                assert x["name"]==t["name"] and x["reference_ids"]==exact["reference_ids"]
                assert len(x["kl"])==len(x["nll"])==row["reference_tokens"]
                row[mode]=dict(passed=grades[mode][t["name"]]["passed"], matched_seconds=x["matched_seconds"],
                               generated_seconds=x["generated_seconds"],generated_tokens=x["generated_forwards"],
                               kl_sum=sum(x["kl"]),nll_sum=sum(x["nll"]))
            rows.append(row)
    return rows

def summarize(rows):
    selection=json.loads((HERE/"selection.json").read_text())
    assert [r["id"] for r in rows]==selection["selected"]
    n=np.array([r["reference_tokens"] for r in rows])
    draws=np.random.default_rng(selection["seed"]).integers(len(n),size=(30000,len(n)))
    base=sum(r["exact"]["matched_seconds"] for r in rows)
    summary={}
    for mode in MODES:
        a=[r[mode] for r in rows]
        kl=np.array([x["kl_sum"] for x in a])
        elapsed=sum(x["matched_seconds"] for x in a)
        change=[int(x["passed"])-int(r["exact"]["passed"]) for x,r in zip(a,rows)]
        summary[mode]=dict(passed=sum(x["passed"] for x in a),gained=change.count(1),lost=change.count(-1),
            matched_tps=float(n.sum()/elapsed),gain_pct=100*(base/elapsed-1),
            generated_tps=sum(x["generated_tokens"] for x in a)/sum(x["generated_seconds"] for x in a),
            kl=float(kl.sum()/n.sum()),kl95=np.quantile(kl[draws].sum(1)/n[draws].sum(1),[.025,.975]).tolist(),
            reference_nll=sum(x["nll_sum"] for x in a)/float(n.sum()))
    return summary

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run",type=Path)
    p.add_argument("--write",type=Path,help="Write numeric per-task measurements")
    args=p.parse_args()
    rows=collect(args.run) if args.run else json.loads((HERE.parent/"results/per-task.json").read_text())
    summary=summarize(rows)
    if args.write: args.write.write_text(json.dumps(rows,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
