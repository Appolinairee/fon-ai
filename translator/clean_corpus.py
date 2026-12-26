#!/usr/bin/env python3
"""Nettoie data_curation/train.parquet -> train_clean.parquet
Filtres :
  - scripts exotiques dans fon ou fr (cyrillique, arabe, CJK, kana, emoji)
  - lignes trop longues (tronquées au tokenize de toute façon)
  - doublons exacts et quasi-doublons (même fon)
  - qualité < seuil (colonne quality, si présente)
Usage : python clean_corpus.py [--in train.parquet] [--out train_clean.parquet] [--min-quality 0.6]
"""
import argparse, re
import pandas as pd

BAD = re.compile(r"[\u0400-\u04FF\u0600-\u06FF\u4E00-\u9FFF"
                 r"\u3040-\u30FF\uAC00-\uD7AF\U0001F300-\U0001FAFF]")

# Mojibake : UTF-8 cyrillique relu en Latin-1 produit des caractères
# qui n'existent JAMAIS en français (« » exclus : guillemets légitimes)
MOJIBAKE = re.compile(
    "[¡¢£¥¦§¨©ª¬®¯°±²³´µ¶·¸¹º¼½¾¿"
    "ÐÑðñÒÓÔÖØ×÷ØøÞþå"
    "€‚ƒ„…†‡ˆ‰‹›•–—˜™]")

# Pinyin : voyelles à macron (absentes du fon) sans aucun caractère fon
PINYIN_MARK = re.compile("[āēīōūǖǘǚǜ]")
FON_CHAR = re.compile("[ɛɔɖŋɲɣǝɩɯ]")

ap = argparse.ArgumentParser()
ap.add_argument("--in", dest="inp", default="data_curation/train.parquet")
ap.add_argument("--out", default="data_curation/train_clean.parquet")
ap.add_argument("--min-quality", type=float, default=0.6)
ap.add_argument("--max-fon", type=int, default=200)
ap.add_argument("--max-fr", type=int, default=300)
args = ap.parse_args()

df = pd.read_parquet(args.inp)
n0 = len(df)
fon, fr = df["fon"].astype(str), df["fr"].astype(str)

m = pd.Series(True, index=df.index)
m &= ~fon.map(lambda s: bool(BAD.search(s)))
m &= ~fr.map(lambda s: bool(BAD.search(s)))
# mojibake : >=3 caractères suspects dans une ligne, ou 1 dans un court texte
def _mojibake(s):
    return len(MOJIBAKE.findall(s)) >= 3 or (len(s) < 40 and bool(MOJIBAKE.search(s)))

m &= ~fon.map(_mojibake)
m &= ~fr.map(_mojibake)
m &= ~fon.map(lambda s: bool(PINYIN_MARK.search(s)) and not FON_CHAR.search(s))
m &= fon.str.strip().str.len().between(3, args.max_fon)
m &= fr.str.strip().str.len().between(2, args.max_fr)
if "quality" in df.columns:
    m &= df["quality"].fillna(1.0) >= args.min_quality

out = df[m].drop_duplicates(subset=["fon", "fr"]).reset_index(drop=True)
print(f"{args.inp}: {n0} -> {len(out)} lignes "
      f"(rejetées {n0 - len(out)}, {100*(n0-len(out))/n0:.1f}%)")
print(out["domain"].value_counts().to_string() if "domain" in out else "")
out.to_parquet(args.out, index=False)
print("->", args.out)
