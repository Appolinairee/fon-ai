#!/usr/bin/env python3
"""Bench traduction fon->fr sur CPU. Usage: python bench_mt.py <model_id> [n_sentences]"""
import json, sys, time, os
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import sacrebleu

DATA = "data_test/flores_dev.parquet"
OUT = "data_test/preds"
os.makedirs(OUT, exist_ok=True)

def load():
    df = pd.read_parquet(DATA)
    return df["source"].tolist(), df["target"].tolist()

def src_tok(model_id, tok):
    """Return function mapping raw sentence -> tokenized source string."""
    name = model_id.lower()
    if "nllb" in name:
        return lambda s: "fon_Latn", lambda s: s
    if "madlad" in name:
        return lambda s: "<2fr> " + s, lambda s: s
    if "m2m100" in name:
        return lambda s: "fon", lambda s: "__fra__ " + s  # src prefix; tgt prefix unused here
    return lambda s: s, lambda s: s

def run(model_id, n=997):
    srcs, tgts = load()
    srcs, tgts = srcs[:n], tgts[:n]
    name = model_id.lower()
    tok = AutoTokenizer.from_pretrained(model_id)
    dtype = torch.bfloat16 if any(s in name for s in ("3b", "7b", "10b", "7.2", "10.7")) else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(model_id, dtype=dtype)
    model.eval()
    preds = []
    t0 = time.time()
    BS = 8
    for i in range(0, len(srcs), BS):
        batch = srcs[i:i+BS]
        if "nllb" in name:
            tok.src_lang = "fon_Latn"
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        elif "madlad" in name:
            enc = tok(["<2fr> " + s for s in batch], return_tensors="pt", padding=True, truncation=True, max_length=256)
        elif "m2m100" in name:
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        else:
            enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        kwargs = {}
        if "nllb" in name:
            tok.src_lang = "fon_Latn"
            tok.tgt_lang = "fra_Latn"
            bos = tok.convert_tokens_to_ids("fra_Latn")
            if bos is not None and bos >= 0:
                kwargs["forced_bos_token_id"] = bos
        if "m2m100" in name:
            bos = tok.convert_tokens_to_ids("__fra__")
            if bos is not None and bos >= 0:
                kwargs["forced_bos_token_id"] = bos
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=160, do_sample=False, **kwargs)
        dec = tok.batch_decode(out, skip_special_tokens=True)
        preds.extend(dec)
        if (i // BS) % 10 == 0:
            print(f"{i}/{len(srcs)} elapsed {time.time()-t0:.0f}s", flush=True)

    safe = model_id.replace("/", "_")
    with open(f"{OUT}/{safe}.jsonl", "w") as f:
        for s, p, t in zip(srcs, preds, tgts):
            f.write(json.dumps({"src": s, "pred": p, "ref": t}, ensure_ascii=False) + "\n")

    bleu = sacrebleu.corpus_bleu(preds, [tgts]).score
    chrf = sacrebleu.corpus_chrf(preds, [tgts]).score
    print(f"RESULT {model_id} n={n} BLEU={bleu:.2f} chrF={chrf:.2f} time={time.time()-t0:.0f}s")

if __name__ == "__main__":
    run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 997)
