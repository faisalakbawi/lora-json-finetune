"""LoRA fine-tuning, chunked for short-lived shells.

State lives in results/ckpt/: adapter weights + step counter. Each invocation
trains on the next --steps examples and re-saves. Re-run until step >= total.

Usage: python train_lora.py --steps 3   (trains 3 examples, ~2 min)
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from lorajson.prompts import render_completion, render_prompt

ROOT = Path(__file__).resolve().parent
MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
CKPT = ROOT / "results" / "ckpt"
CFG = {"lr": 5e-4, "r": 8, "alpha": 16, "max_len": 224}


def build_example(tok, ex):
    prompt = render_prompt(tok, ex["text"])
    completion = render_completion(ex["gold"]) + tok.eos_token
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    c_ids = tok(completion, add_special_tokens=False)["input_ids"]
    ids = (p_ids + c_ids)[: CFG["max_len"]]
    labels = ([-100] * len(p_ids) + c_ids)[: CFG["max_len"]]
    return ids, labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3)
    args = ap.parse_args()

    train = json.load(open(ROOT / "data" / "train.json"))
    total = len(train)
    CKPT.mkdir(parents=True, exist_ok=True)
    state_path = CKPT / "state.json"
    step = json.load(open(state_path))["step"] if state_path.exists() else 0
    if step >= total:
        print(f"done: {step}/{total}")
        return

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16)
    cfg = LoraConfig(r=CFG["r"], lora_alpha=CFG["alpha"],
                     target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    if (CKPT / "adapter_model.safetensors").exists():
        model.load_adapter(CKPT, adapter_name="default")
    model.train()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=CFG["lr"])

    end = min(step + args.steps, total)
    for i in range(step, end):
        ex = train[i]
        ids, labels = build_example(tok, ex)
        t_ids = torch.tensor([ids])
        t_lab = torch.tensor([labels])
        out = model(input_ids=t_ids, labels=t_lab)
        out.loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        print(f"step {i+1}/{total} loss {float(out.loss):.4f}", flush=True)

    model.save_pretrained(CKPT)
    json.dump({"step": end, "total": total}, open(state_path, "w"))
    print(f"saved ckpt at step {end}/{total}", flush=True)


if __name__ == "__main__":
    main()
