# Bench esacodeorg/trad-fon (MADLAD-3B FT) sur FLORES-200 dev fon->fr, n=997
# Version CT2 (int8) pour CPU local — même protocole que bench_mt.py
import json, time, os, sys
import pandas as pd
import ctranslate2
from transformers import AutoTokenizer
import sacrebleu

REPO = "esacodeorg/trad-fon"
CT2_DIR = os.path.expanduser("~/.cache/huggingface/hub/models--esacodeorg--trad-fon/snapshots")
N = 997

def ct2_path():
    snaps = sorted(os.listdir(CT2_DIR))
    for s in reversed(snaps):
        p = os.path.join(CT2_DIR, s, "ct2")
        if os.path.exists(os.path.join(p, "model.bin")):
            return p
    raise RuntimeError("ct2 model.bin not downloaded yet")

def main():
    df = pd.read_parquet("data_test/flores_dev.parquet")
    srcs, tgts = df["source"].tolist()[:N], df["target"].tolist()[:N]

    tok = AutoTokenizer.from_pretrained(REPO)
    tr = ctranslate2.Translator(ct2_path(), device="cpu", inter_threads=4)

    preds, t0 = [], time.time()
    BS = 8
    for i in range(0, len(srcs), BS):
        batch = [f"<2fr> {s}" for s in srcs[i:i+BS]]
        results = tr.translate_batch(batch, beam_size=4, max_decoding_length=128)
        preds += [r.hypotheses[0] for r in results]
        if (i // BS) % 25 == 0:
            print(f"{i}/{len(srcs)} {time.time()-t0:.0f}s", flush=True)

    bleu = sacrebleu.corpus_bleu(preds, [tgts]).score
    chrf = sacrebleu.corpus_chrf(preds, [tgts]).score
    print(json.dumps({"model": REPO, "n": len(preds), "bleu": round(bleu, 2), "chrf": round(chrf, 2), "sec": round(time.time()-t0)}))

    os.makedirs("data_test/preds", exist_ok=True)
    with open("data_test/preds/esacodeorg_trad-fon.jsonl", "w") as f:
        for s, p, t in zip(srcs, preds, tgts):
            f.write(json.dumps({"src": s, "pred": p, "tgt": t}, ensure_ascii=False) + "\n")

if __name__ == "__main__":
    main()
