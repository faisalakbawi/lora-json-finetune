"""Evaluate base or fine-tuned model on the holdout split.

Usage: python eval/run_eval.py [--adapter results/adapter] [--out results/x.json]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lorajson.prompts import render_completion, render_prompt  # noqa: F401
from lorajson.scoring import score_rows

ROOT = Path(__file__).resolve().parent.parent
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip", type=int, default=0)
    args = ap.parse_args()

    holdout = json.load(open(ROOT / "data" / "holdout.json"))
    holdout = holdout[args.skip:][: args.limit]

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows = []
    for i, ex in enumerate(holdout):
        prompt = render_prompt(tok, ex["text"])
        ids = tok(prompt, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(**ids, max_new_tokens=120, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        text = tok.decode(out[0][ids["input_ids"].shape[1]:],
                          skip_special_tokens=True)
        rows.append({"text": ex["text"], "output": text, "gold": ex["gold"]})
        print(f"[{i+1}/{len(holdout)}]", flush=True)

    metrics = score_rows(rows)
    metrics["model"] = MODEL
    metrics["adapter"] = args.adapter or "none"
    payload = {"metrics": metrics, "rows": rows}
    if args.out:
        json.dump(payload, open(args.out, "w"), indent=1)
        print("wrote", args.out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
