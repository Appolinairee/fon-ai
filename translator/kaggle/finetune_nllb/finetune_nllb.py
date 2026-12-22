# Fine-tune NLLB fon->fr sur le dataset curé (train.parquet)
# + éval BLEU/chrF sur val.parquet et FLORES-200 dev
# Sortie : /kaggle/working/fongbe-nllb-ft/ (modèle + metrics.json)
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import json, math, time
import numpy as np
import pandas as pd
import torch

MODEL_ID = "facebook/nllb-200-distilled-600M"   # itération 1 : 600M rapide
# MODEL_ID = "facebook/nllb-200-distilled-1.3B" # itération 2 : meilleur open source
MAX_LEN = 128
EPOCHS = 1
MAX_STEPS = 0            # 0 = epoch complet (~6h sur T4)
LR = 2e-5
BS = 8
ACCUM = 4
SEED = 42

DATA = "/kaggle/input/datasets/appolinaireadande/fongbe-mt-train"
OUT = "/kaggle/working/fongbe-nllb-ft"
os.makedirs(OUT, exist_ok=True)

torch.manual_seed(SEED)
np.random.seed(SEED)

import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes", "sacrebleu"], check=False)

from datasets import Dataset
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments, DataCollatorForSeq2Seq)

print("modèle:", MODEL_ID, flush=True)
tok = AutoTokenizer.from_pretrained(MODEL_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID)
model.config.forced_bos_token_id = None
model.config.forced_eos_token_id = None
model.generation_config.forced_bos_token_id = None
SRC, TGT = "fon_Latn", "fra_Latn"
tok.src_lang = SRC

def to_features(batch):
    src = tok(batch["fon"], truncation=True, max_length=MAX_LEN)
    tok.src_lang = TGT
    tgt = tok(batch["fr"], truncation=True, max_length=MAX_LEN)
    tok.src_lang = SRC
    batch["input_ids"] = src["input_ids"]
    batch["attention_mask"] = src["attention_mask"]
    batch["labels"] = tgt["input_ids"]
    return batch

print("input:", os.listdir("/kaggle/input"), flush=True)
for root, dirs, files in os.walk("/kaggle/input"):
    print(root, files[:5], flush=True)

df = pd.read_parquet(os.path.join(DATA, "train.parquet"))
print("train:", len(df), flush=True)
ds = Dataset.from_pandas(df[["fon", "fr"]])
ds = ds.map(to_features, batched=True, batch_size=1000,
            remove_columns=["fon", "fr"], desc="tokenize")

# val tokenisée pour eval_loss
vdf_raw = pd.read_parquet(os.path.join(DATA, "val.parquet"))
vds = Dataset.from_pandas(vdf_raw[["fon", "fr"]])
vds = vds.map(to_features, batched=True, batch_size=1000,
              remove_columns=["fon", "fr"], desc="tokenize val")

# sanity : un forward sur 8 exemples -> loss de départ attendu ~4-12
model.cuda().train()
_sanity = ds.select(range(8))
_b = DataCollatorForSeq2Seq(tok, model=model, label_pad_token_id=-100)(_sanity)
with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
    _out = model(**{k: v.cuda() for k, v in _b.items() if k in ("input_ids","attention_mask","labels")})
print("SANITY loss init:", round(_out.loss.item(), 3), flush=True)
del _out, _b
model.zero_grad(set_to_none=True)
torch.cuda.empty_cache()

# optim 8-bit si dispo (sinon adamw standard)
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

# sauvegarde IMMÉDIATE avant toute éval (ne plus jamais perdre le run)
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
print("modèle sauvegardé dans", OUT, flush=True)

# ---------- éval ----------
model.eval()
bos = tok.convert_tokens_to_ids(TGT)

def translate(texts, bs=32):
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
res = {"model": MODEL_ID, "train_rows": len(df), "train_sec": round(time.time()-t0)}

# val parquet
vdf = vdf_raw
preds = translate(vdf["fon"].tolist())
res["val"] = {
    "n": len(vdf),
    "bleu": sacrebleu.corpus_bleu(preds, [vdf["fr"].tolist()]).score,
    "chrf": sacrebleu.corpus_chrf(preds, [vdf["fr"].tolist()]).score,
}
print("val:", res["val"], flush=True)

# FLORES dev (HF)
try:
    from datasets import load_dataset
    fl = load_dataset("amaniopia/flores-200-fon-fra", split="dev")
    src = fl["source"] if "source" in fl.column_names else fl[fl.column_names[0]]
    tgt = fl["target"] if "target" in fl.column_names else fl[fl.column_names[-1]]
    preds = translate(src)
    res["flores"] = {
        "n": len(src),
        "bleu": sacrebleu.corpus_bleu(preds, [tgt]).score,
        "chrf": sacrebleu.corpus_chrf(preds, [tgt]).score,
    }
    print("flores:", res["flores"], flush=True)
    pd.DataFrame({"src": src, "pred": preds, "ref": tgt}).to_json(
        os.path.join(OUT, "flores_preds.jsonl"), orient="records", lines=True, force_ascii=False)
except Exception as e:
    res["flores_error"] = str(e)[:300]
    print("flores err:", e, flush=True)

# sauvegarde modèle
model.save_pretrained(OUT)
tok.save_pretrained(OUT)
with open(os.path.join(OUT, "metrics.json"), "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)
print("TERMINE", res, flush=True)
