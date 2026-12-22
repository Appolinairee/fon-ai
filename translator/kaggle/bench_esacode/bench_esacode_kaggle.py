# Bench esacodeorg/trad-fon (MADLAD-3B FT) sur FLORES-200 dev fon->fr, n=997
# GPU T4. HF_TOKEN via Kaggle secret "HF_TOKEN".
import json, os, sys, time, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sacrebleu", "pandas", "pyarrow"], check=False)
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import sacrebleu

REPO = "esacodeorg/trad-fon"
DATA_URL = "https://huggingface.co/datasets/amaniopia/flores-200-fon-fra/resolve/main/data/dev-00000-of-00001.parquet"
N = 997
BS = 8

# HF_TOKEN via dataset privé /kaggle/input/hf-token-secure/hf_token.txt
_tok_path = "/kaggle/input/hf-token-secure/hf_token.txt"
if os.path.exists(_tok_path):
    os.environ["HF_TOKEN"] = open(_tok_path).read().strip()
else:
    print("token file not found at", _tok_path)

os.makedirs("preds", exist_ok=True)
df = pd.read_parquet(DATA_URL)
srcs, tgts = df["source"].tolist()[:N], df["target"].tolist()[:N]

tok = AutoTokenizer.from_pretrained(REPO)
dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model = AutoModelForSeq2SeqLM.from_pretrained(REPO, dtype=dtype).cuda().eval()

preds, t0 = [], time.time()
for i in range(0, len(srcs), BS):
    batch = srcs[i:i+BS]
    enc = tok([f"<2fr> {s}" for s in batch], return_tensors="pt", padding=True, truncation=True, max_length=256)
    enc = {k: v.cuda() for k, v in enc.items()}
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=128, num_beams=4, do_sample=False)
    preds += tok.batch_decode(out, skip_special_tokens=True)
    if (i // BS) % 20 == 0:
        print(f"{i}/{len(srcs)} {time.time()-t0:.0f}s", flush=True)

bleu = sacrebleu.corpus_bleu(preds, [tgts]).score
chrf = sacrebleu.corpus_chrf(preds, [tgts]).score
print(json.dumps({"model": REPO, "n": len(preds), "bleu": round(bleu, 2), "chrf": round(chrf, 2), "sec": round(time.time()-t0)}))

with open("scores_esacode.csv", "w") as f:
    f.write(f"model,n,bleu,chrf,sec\n{REPO},{len(preds)},{bleu:.2f},{chrf:.2f},{time.time()-t0:.0f}\n")
with open("preds/esacode_trad-fon.jsonl", "w") as f:
    for s, p, t in zip(srcs, preds, tgts):
        f.write(json.dumps({"src": s, "pred": p, "tgt": t}, ensure_ascii=False) + "\n")
