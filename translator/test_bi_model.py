#!/usr/bin/env python3
"""Test rapide du modèle bidirectionnel NLLB-600M FT (checkpoint Kaggle).
Usage: python test_bi_model.py [model_dir]"""
import sys
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

MODEL_DIR = sys.argv[1] if len(sys.argv) > 1 else "/tmp/kout600m/ckpt/checkpoint-8000"
TOK_ID = "facebook/nllb-200-distilled-600M"  # même tokenizer, déjà en cache

tok = AutoTokenizer.from_pretrained(TOK_ID)
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_DIR)
model.eval()
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(dev)
print("device:", dev)

TESTS = [
    # (source_lang, target_lang, texte)
    ("fon_Latn", "fra_Latn", "A ɖó sɔ́, é nɔ wa nú awiwe ɔ"),
    ("fon_Latn", "fra_Latn", "Mí ɖó xwé ɖokpo gudo me danu sin byɔ nu hwenu ɔ"),
    ("fra_Latn", "fon_Latn", "Bonjour, comment allez-vous ?"),
    ("fra_Latn", "fon_Latn", "Je voudrais un peu d'eau s'il vous plaît."),
    ("fra_Latn", "fon_Latn", "Les enfants vont à l'école tous les jours."),
]

for src_l, tgt_l, text in TESTS:
    tok.src_lang = src_l
    enc = tok(text, return_tensors="pt", truncation=True, max_length=128).to(dev)
    bos = tok.convert_tokens_to_ids(tgt_l)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=64, num_beams=4,
                             forced_bos_token_id=bos)
    print(f"[{src_l}->{tgt_l}] {text}")
    print(f"  -> {tok.batch_decode(out, skip_special_tokens=True)[0]}\n")
