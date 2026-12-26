# Fine-tune NLLB-200 BIDIRECTIONNEL fon<->fr sur le dataset curé.
# Chaque paire produit 2 exemples : fon->fr ET fr->fon, mélangés.
# Éval BLEU/chrF dans les 2 sens sur val.parquet + FLORES-200 dev.
# Sortie : /kaggle/working/fongbe-nllb-ft-bi/ (modèle + metrics.json)
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json, time
import numpy as np
import pandas as pd
import torch

MODEL_ID = "facebook/nllb-200-distilled-600M"   # itération 1 : 600M rapide
# MODEL_ID = "facebook/nllb-200-distilled-1.3B" # itération 2 : meilleur open source
MAX_LEN = 128
EPOCHS = 1
MAX_STEPS = 0            # 0 = epoch complet
LR = 2e-5
BS = 8
ACCUM = 4
SEED = 42

# données : parquets publics sur GitHub (pas de dataset Kaggle requis)
import urllib.request, time
DATA = "/kaggle/working/data"
os.makedirs(DATA, exist_ok=True)
URLS = [
    "https://raw.githubusercontent.com/Appolinairee/fon-ai-data/main/{f}",
    "https://github.com/Appolinairee/fon-ai-data/raw/main/{f}",
]
for fname in ("train.parquet", "train_clean.parquet", "val.parquet"):
    dst = os.path.join(DATA, fname)
    if os.path.exists(dst):
        continue
    ok = False
    for attempt in range(5):
        for tpl in URLS:
            try:
                print("download", fname, "via", tpl.split("/")[2], flush=True)
                urllib.request.urlretrieve(tpl.format(f=fname), dst)
                ok = True
                break
            except Exception as e:
                print("  fail:", str(e)[:120], flush=True)
                time.sleep(5)
        if ok:
            break
        time.sleep(10)
    if not ok:
        raise RuntimeError(f"download impossible: {fname}")

# optionnel : distillation Google (absent = run sans)
try:
    dst = os.path.join(DATA, "distill.parquet")
    if not os.path.exists(dst):
        for tpl in URLS:
            try:
                print("download distill.parquet via", tpl.split("/")[2], flush=True)
                urllib.request.urlretrieve(tpl.format(f="distill.parquet"), dst)
                break
            except Exception as e:
                print("  distill fail:", str(e)[:100], flush=True)
except Exception as e:
    print("pas de distill.parquet:", str(e)[:100], flush=True)
OUT = "/kaggle/working/fongbe-nllb-ft-bi"
os.makedirs(OUT, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "sacrebleu"], check=False)

from datasets import Dataset, concatenate_datasets
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, DataCollatorForSeq2Seq)

print("modèle:", MODEL_ID, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
model.config.forced_bos_token_id = None
model.config.forced_eos_token_id = None
model.generation_config.forced_bos_token_id = None

# ---------- dataset bidirectionnel ----------
print("data files:", os.listdir(DATA), flush=True)

train_path = os.path.join(DATA, "train_clean.parquet")
if not os.path.exists(train_path):
    train_path = os.path.join(DATA, "train.parquet")
print("train file:", train_path, flush=True)
df = pd.read_parquet(train_path)
print("train paires:", len(df), flush=True)

# fon->fr
df_a = df[["fon", "fr"]].rename(columns={"fon": "src", "fr": "tgt"})
# fr->fon
df_b = df[["fr", "fon"]].rename(columns={"fr": "src", "fon": "tgt"})

FON, FRA = "fon_Latn", "fra_Latn"

def make_ds(pdf, src_lang, tgt_lang):
    d = Dataset.from_pandas(pdf[["src", "tgt"]])
    def feats(batch):
        tok.src_lang = src_lang
        src = tok(batch["src"], truncation=True, max_length=MAX_LEN)
        tok.src_lang = tgt_lang
        tgt = tok(batch["tgt"], truncation=True, max_length=MAX_LEN)
        tok.src_lang = src_lang
        batch["input_ids"] = src["input_ids"]
        batch["attention_mask"] = src["attention_mask"]
        batch["labels"] = tgt["input_ids"]
        return batch
    return d.map(feats, batched=True, batch_size=1000,
                 remove_columns=["src", "tgt"], desc=f"tok {src_lang}->{tgt_lang}")

# optionnel : distillation Google (distill.parquet = colonnes fon, fr propres)
distill_path = os.path.join(DATA, "distill.parquet")
if os.path.exists(distill_path):
    dd = pd.read_parquet(distill_path)
    print("distill:", len(dd), flush=True)
    # sur-échantillonnage x3 : les cibles Google propres doivent dominer
    # l'apprentissage de la génération (orthographe + sens)
    dd = pd.concat([dd] * 3, ignore_index=True)
    df_a = pd.concat([df_a, dd.rename(columns={"fon": "src", "fr": "tgt"})], ignore_index=True)
    df_b = pd.concat([df_b, dd.rename(columns={"fr": "src", "fon": "tgt"})], ignore_index=True)

ds_a = make_ds(df_a, FON, FRA)   # fon -> fr
ds_b = make_ds(df_b, FRA, FON)   # fr -> fon
ds = concatenate_datasets([ds_a, ds_b]).shuffle(seed=SEED)
print("train exemples (2 sens):", len(ds), flush=True)

# val tokenisée dans les 2 sens
vdf_raw = pd.read_parquet(os.path.join(DATA, "val.parquet"))
vdf_a = vdf_raw[["fon", "fr"]].rename(columns={"fon": "src", "fr": "tgt"})
vdf_b = vdf_raw[["fr", "fon"]].rename(columns={"fr": "src", "fon": "tgt"})
vds = concatenate_datasets([
    make_ds(vdf_a, FON, FRA),
    make_ds(vdf_b, FRA, FON),
]).shuffle(seed=SEED)

# sanity : un forward sur 8 exemples
model.cuda().train()
_sanity = ds.select(range(8))
_b = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)(_sanity)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    _out = model(**{k: v.cuda() for k, v in _b.items() if k in ("input_ids", "attention_mask", "labels")})
print("SANITY loss init:", round(_out.loss.item(), 3), flush=True)
del _out, _b
model.zero_grad(set_to_none=True)
torch.cuda.empty_cache()

try:
    import bitsandbytes  # noqa
    OPTIM = "adamw_bnb_8bit"
except Exception:
    OPTIM = "adamw_torch_fused"
print("optim:", OPTIM, flush=True)

args = Seq2SeqTrainingArguments(
    output_dir="/kaggle/working/ckpt",
    per_device_train_batch_size=BS,
    gradient_accumulation_steps=ACCUM,
    learning_rate=LR,
    num_train_epochs=EPOCHS,
    max_steps=MAX_STEPS if MAX_STEPS > 0 else -1,
    fp16=True,
    optim=OPTIM,
    logging_steps=20,
    save_strategy="steps",
    save_steps=2000,
    save_total_limit=2,
    eval_strategy="steps",
    eval_steps=1000,
    per_device_eval_batch_size=16,
    report_to=[],
    dataloader_num_workers=2,
    predict_with_generate=False,
    gradient_checkpointing=True,
    warmup_steps=50 if MAX_STEPS > 0 else 500,
    lr_scheduler_type="cosine",
    seed=SEED,
    remove_unused_columns=False,
)

trainer = Seq2SeqTrainer(
    model=model, args=args, train_dataset=ds, eval_dataset=vds,
    data_collator=DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100),
)
t0 = time.time()
trainer.train()
print("train sec:", round(time.time() - t0), flush=True)

# sauvegarde IMMÉDIATE
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print("modèle sauvegardé dans", OUT, flush=True)

# ---------- éval ----------
model.eval()

def translate(texts, src_lang, tgt_lang, bs=32):
    bos = tok.convert_tokens_to_ids(tgt_lang)
    tok.src_lang = src_lang
    outs = []
    for i in range(0, len(texts), bs):
        enc = tok(texts[i:i+bs], return_tensors="pt", padding=True,
                  truncation=True, max_length=MAX_LEN).to(model.device)
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=96, num_beams=2,
                               forced_bos_token_id=bos)
        outs += tok.batch_decode(o, skip_special_tokens=True)
    return outs

import sacrebleu
res = {"model": MODEL_ID, "train_rows": len(ds), "train_sec": round(time.time()-t0)}

# val : les 2 sens
vdf = vdf_raw
p_f2f = translate(vdf["fon"].tolist(), FON, FRA)
p_r2f = translate(vdf["fr"].tolist(), FRA, FON)
res["val_fon2fr"] = {
    "bleu": sacrebleu.corpus_bleu(p_f2f, [vdf["fr"].tolist()]).score,
    "chrf": sacrebleu.corpus_chrf(p_f2f, [vdf["fr"].tolist()]).score,
}
res["val_fr2fon"] = {
    "bleu": sacrebleu.corpus_bleu(p_r2f, [vdf["fon"].tolist()]).score,
    "chrf": sacrebleu.corpus_chrf(p_r2f, [vdf["fon"].tolist()]).score,
}
print("val fon->fr:", res["val_fon2fr"], flush=True)
print("val fr->fon:", res["val_fr2fon"], flush=True)

# FLORES dev : fon->fr ET fr->fon (on inverse src/tgt)
try:
    from datasets import load_dataset
    fl = load_dataset("amaniopia/flores-200-fon-fra", split="dev")
    fon_txt = fl["fon_Latn"] if "fon_Latn" in fl.column_names else fl[fl.column_names[0]]
    fra_txt = fl["fra_Latn"] if "fra_Latn" in fl.column_names else fl[fl.column_names[-1]]
    p1 = translate(fon_txt, FON, FRA)
    p2 = translate(fra_txt, FRA, FON)
    res["flores_fon2fr"] = {
        "bleu": sacrebleu.corpus_bleu(p1, [fra_txt]).score,
        "chrf": sacrebleu.corpus_chrf(p1, [fra_txt]).score,
    }
    res["flores_fr2fon"] = {
        "bleu": sacrebleu.corpus_bleu(p2, [fon_txt]).score,
        "chrf": sacrebleu.corpus_chrf(p2, [fon_txt]).score,
    }
    print("flores fon->fr:", res["flores_fon2fr"], flush=True)
    print("flores fr->fon:", res["flores_fr2fon"], flush=True)
    pd.DataFrame({"fon": fon_txt, "pred_fr": p1, "ref_fr": fra_txt}).to_json(
        os.path.join(OUT, "flores_preds_f2f.jsonl"), orient="records", lines=True, force_ascii=False)
    pd.DataFrame({"fr": fra_txt, "pred_fon": p2, "ref_fon": fon_txt}).to_json(
        os.path.join(OUT, "flores_preds_r2f.jsonl"), orient="records", lines=True, force_ascii=False)
except Exception as e:
    res["flores_error"] = str(e)[:300]
    print("flores err:", e, flush=True)

model.save_pretrained(OUT)
tok.save_pretrained(OUT)
with open(os.path.join(OUT, "metrics.json"), "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print("TERMINE", res, flush=True)
