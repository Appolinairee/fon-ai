#!/usr/bin/env python3
"""Google Translate fon->fr via endpoint gratuit client=gtx (sans clé API).
Usage: python bench_google.py [n] [delay]"""
import json, sys, time, os
import pandas as pd
import urllib.request, urllib.parse
import sacrebleu

N = int(sys.argv[1]) if len(sys.argv) > 1 else 997
DELAY = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3
URL = "https://translate.googleapis.com/translate_a/single?client=gtx&sl=fon&tl=fr&dt=t&q={}"

df = pd.read_parquet("data_test/flores_dev.parquet")
srcs, tgts = df["source"].tolist()[:N], df["target"].tolist()[:N]

preds, errs = [], 0
t0 = time.time()
for i, s in enumerate(srcs):
    q = urllib.parse.quote(s)
    try:
        req = urllib.request.Request(URL.format(q), headers={"User-Agent": "Mozilla/5.0"})
        data = json.loads(urllib.request.urlopen(req, timeout=20).read())
        pred = "".join(seg[0] for seg in data[0] if seg[0])
    except Exception as e:
        pred, errs = "", errs + 1
        time.sleep(2)
    preds.append(pred)
    if i % 50 == 0:
        print(f"{i}/{N} errs={errs} {time.time()-t0:.0f}s", flush=True)
    time.sleep(DELAY)

os.makedirs("data_test/preds", exist_ok=True)
with open("data_test/preds/google_translate_gtx.jsonl", "w") as f:
    for s, p, t in zip(srcs, preds, tgts):
        f.write(json.dumps({"src": s, "pred": p, "ref": t}, ensure_ascii=False) + "\n")

ok = [p for p in preds if p]
bleu = sacrebleu.corpus_bleu(ok, [[t for p, t in zip(preds, tgts) if p]]).score
chrf = sacrebleu.corpus_chrf(ok, [[t for p, t in zip(preds, tgts) if p]]).score
print(f"RESULT google-gtx n={len(ok)}/{N} errs={errs} BLEU={bleu:.2f} chrF={chrf:.2f} time={time.time()-t0:.0f}s")
