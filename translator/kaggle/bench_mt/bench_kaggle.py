# Bench v2: NLLB corrigé (src_lang/tgt_lang) + MADLAD-7B batch réduit
import json, os, time, subprocess, sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "sacrebleu", "pandas", "pyarrow"], check=False)

import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
import sacrebleu

DATA_URL = "https://huggingface.co/datasets/amaniopia/flores-200-fon-fra/resolve/main/data/dev-00000-of-00001.parquet"
N = 997
# (model_id, batch_size)
MODELS = [
    ("masakhane/mbart50_fon_fr_news", 16),
    ("masakhane/afribyt5_fon_fr_news", 16),
    ("masakhane/mt5_fon_fr_news", 16),
    ("masakhane/byt5_fon_fr_news", 16),
    ("Zelyanoth/traduction_fon_french", 8),
    ("Zelyanoth/my_fon_translation_model", 8),
    ("Leonel-Maia/nllb_fon_fr", 16),
    ("finanfa-tech/nllb-fr-fon-v1", 16),
    ("nelaw/nllb-fongbe-french-translation", 8),
]

os.makedirs("preds", exist_ok=True)
df = pd.read_parquet(DATA_URL)
srcs, tgts = df["source"].tolist()[:N], df["target"].tolist()[:N]

results = []
for mid, BS in MODELS:
    name = mid.lower()
    try:
        tok = AutoTokenizer.from_pretrained(mid)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForSeq2SeqLM.from_pretrained(mid, dtype=dtype).cuda().eval()
        preds, t0 = [], time.time()
        for i in range(0, len(srcs), BS):
            batch = srcs[i:i+BS]
            kw = {}
            if "nllb" in name:
                tok.src_lang = "fon_Latn"
                tok.tgt_lang = "fra_Latn"
                bos = tok.convert_tokens_to_ids("fra_Latn")
                if bos is not None and bos >= 0:
                    kw["forced_bos_token_id"] = bos
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            elif "madlad" in name:
                enc = tok(["<2fr> " + s for s in batch], return_tensors="pt", padding=True, truncation=True, max_length=256)
            else:
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
            enc = {k: v.cuda() for k, v in enc.items()}
            with torch.no_grad():
                out = model.generate(**enc, max_new_tokens=160, do_sample=False, **kw)
            preds.extend(tok.batch_decode(out, skip_special_tokens=True))
            del enc, out
            torch.cuda.empty_cache()
        safe = mid.replace("/", "_")
        with open(f"preds/{safe}.jsonl", "w") as f:
            for s, p, t in zip(srcs, preds, tgts):
                f.write(json.dumps({"src": s, "pred": p, "ref": t}, ensure_ascii=False) + "\n")
        bleu = sacrebleu.corpus_bleu(preds, [tgts]).score
        chrf = sacrebleu.corpus_chrf(preds, [tgts]).score
        dt = time.time() - t0
        results.append({"model": mid, "n": len(preds), "bleu": round(bleu, 2), "chrf": round(chrf, 2), "sec": round(dt)})
        print(f"RESULT {mid} BLEU={bleu:.2f} chrF={chrf:.2f} {dt:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    except Exception as e:
        results.append({"model": mid, "error": str(e)[:200]})
        print(f"FAIL {mid}: {e}", flush=True)

pd.DataFrame(results).to_csv("scores_v3.csv", index=False)
print("DONE")
