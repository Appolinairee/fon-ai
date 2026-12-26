#!/usr/bin/env python3
"""Distillation Google Translate (endpoint gtx gratuit) pour le corpus fon<->fr.

Produit distill.parquet (colonnes fon, fr) consommé par kaggle/finetune_nllb_bi :
  --direction f2f : pour chaque paire, re-traduit fon->fr via Google.
                   Garde le fon original + le fr de Google (cible plus propre).
  --direction r2f : traduit fr->fon via Google.
                   Garde le fr original + le fon de Google (orthographe propre).
  --direction both : les deux (2x le nombre d'appels).

Filtres qualité sur la sortie Google :
  - non vide, longueur ratio source/cible dans [0.25, 4]
  - pas de répétition dégénérée (même token 4x+)
  - déduplication sur le texte cible

Usage :
  python distill_google.py --in data_curation/train.parquet --out distill.parquet \
      --direction both --limit 50000 --delay 0.25
"""
import argparse, json, os, re, sys, time
import urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

GTX = "https://translate.googleapis.com/translate_a/single?client=gtx&sl={sl}&tl={tl}&dt=t&q={q}"
C5 = "https://clients5.google.com/translate_a/t?client=dict-chrome-ex&sl={sl}&tl={tl}&q={q}"


def _parse_gtx(data):
    return "".join(seg[0] for seg in data[0] if seg[0]).strip()


def _parse_c5(data):
    # clients5 renvoie une liste de segments (str ou [str, ...])
    parts = []
    for seg in data:
        if isinstance(seg, str):
            parts.append(seg)
        elif isinstance(seg, list) and seg and isinstance(seg[0], str):
            parts.append(seg[0])
    return "".join(parts).strip()


def gtx(text, sl, tl, retries=4):
    q = urllib.parse.quote(text)
    endpoints = [(C5, _parse_c5), (GTX, _parse_gtx)]
    for attempt in range(retries):
        for tpl, parse in endpoints:
            try:
                req = urllib.request.Request(
                    tpl.format(sl=sl, tl=tl, q=q),
                    headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"})
                data = json.loads(urllib.request.urlopen(req, timeout=20).read())
                out = parse(data)
                if out:
                    return out
            except Exception:
                pass
        time.sleep(1.5 * (attempt + 1) ** 2)  # backoff exponentiel (rate-limit)
    return ""


def ok_pair(src, tgt):
    """Filtres anti-bruit sur une paire source->cible."""
    if not tgt or len(tgt) < 2:
        return False
    if tgt.strip().lower() == src.strip().lower():
        return False
    r = len(tgt) / max(len(src), 1)
    if r < 0.25 or r > 4.0:
        return False
    # cible doit être en script latin (fon et fr le sont) :
    # rejette cyrillique, arabe, CJK, émoji dans la sortie
    if re.search(r"[\u0400-\u04FF\u0600-\u06FF\u4E00-\u9FFF"
                 r"\u3040-\u30FF\U0001F300-\U0001FAFF]", tgt):
        return False
    # répétition dégénérée : même mot de 4+ lettres répété >= 4 fois
    words = re.findall(r"\w+", tgt.lower())
    if words and max(words.count(w) for w in set(words)) >= max(4, len(words) // 3):
        return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--direction", choices=["f2f", "r2f", "both"], default="both")
    ap.add_argument("--limit", type=int, default=0, help="0 = tout")
    ap.add_argument("--delay", type=float, default=0.25)
    ap.add_argument("--resume", action="store_true",
                    help="reprend là où le fichier --out en est (par index)")
    ap.add_argument("--final", default="",
                    help="écrit aussi le parquet final (colonnes fon, fr) au format du kernel")
    ap.add_argument("--workers", type=int, default=1,
                    help="threads parallèles pour les appels Google")
    args = ap.parse_args()

    df = pd.read_parquet(args.inp)
    if args.limit:
        df = df.head(args.limit)
    n = len(df)
    print(f"input {args.inp}: {n} paires, direction={args.direction}", flush=True)

    # reprise : lit les index déjà faits (sortie finale + checkpoint partiel)
    done, prev_rows = set(), []
    if args.resume:
        for p in (args.out, args.out + ".partial"):
            if os.path.exists(p):
                prev = pd.read_parquet(p)
                done |= set(prev["idx"].tolist())
                prev_rows.append(prev)
        if done:
            print(f"reprise: {len(done)} déjà faits", flush=True)

    both = args.direction == "both"

    def process(idx, fon, fr):
        rec = {"idx": int(idx), "fon": fon, "fr": fr}
        if args.direction in ("f2f", "both"):
            g = gtx(fon, "fon", "fr")
            if g:
                rec["fr_g"] = g
                rec["f2f_ok"] = ok_pair(fon, g)
            time.sleep(args.delay)
        if args.direction in ("r2f", "both"):
            g = gtx(fr, "fr", "fon")
            if g:
                rec["fon_g"] = g
                rec["r2f_ok"] = ok_pair(fr, g)
            time.sleep(args.delay)
        return rec

    pending = [(i, str(r["fon"]), str(r["fr"]))
               for i, r in df.iterrows() if i not in done]
    total = len(pending)
    print(f"à traiter: {total} paires "
          f"({total * (2 if both else 1)} appels, workers={args.workers})", flush=True)

    rows, errs, t0 = [], 0, time.time()
    if args.workers > 1:
        it = ThreadPoolExecutor(max_workers=args.workers).map(
            lambda t: process(*t), pending)
    else:
        it = (process(*t) for t in pending)
    for rec in it:
        rows.append(rec)
        if "fr_g" not in rec and "fon_g" not in rec:
            errs += 1
        if len(rows) % 200 == 0:
            el = time.time() - t0
            rate = len(rows) / max(el, 1)
            eta = (total - len(rows)) / max(rate, 0.01)
            print(f"{len(rows)}/{total} errs={errs} {el:.0f}s "
                  f"eta~{eta/60:.0f}min", flush=True)
            # checkpoint cumulatif : permet --resume si interruption
            _ck = pd.concat([pd.concat(prev_rows, ignore_index=True),
                             pd.DataFrame(rows)], ignore_index=True) \
                if prev_rows else pd.DataFrame(rows)
            _ck.to_parquet(args.out + ".partial", index=False)

    out = pd.DataFrame(rows)
    if prev_rows:
        out = pd.concat([pd.concat(prev_rows, ignore_index=True), out],
                        ignore_index=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    out.to_parquet(args.out, index=False)
    if os.path.exists(args.out + ".partial"):
        os.remove(args.out + ".partial")
    print(f"TERMINE -> {args.out} ({len(out)} lignes, errs={errs})", flush=True)

    # résumé : combien passent les filtres
    for c in ("f2f_ok", "r2f_ok"):
        if c in out.columns:
            print(f"{c}: {int(out[c].sum())}/{len(out)}", flush=True)

    # parquet final au format kernel : colonnes fon, fr
    #  - f2f_ok  -> (fon réel, fr_google)      : cible FR plus propre
    #  - r2f_ok  -> (fon_google, fr réel)      : cible FON plus propre
    if args.final:
        parts = []
        if "f2f_ok" in out.columns:
            parts.append(out.loc[out["f2f_ok"], ["fon", "fr_g"]]
                         .rename(columns={"fr_g": "fr"}))
        if "r2f_ok" in out.columns:
            parts.append(out.loc[out["r2f_ok"], ["fon_g", "fr"]]
                         .rename(columns={"fon_g": "fon"}))
        fin = (pd.concat(parts, ignore_index=True)
               .dropna()
               .drop_duplicates(subset=["fon", "fr"]))
        fin.to_parquet(args.final, index=False)
        print(f"final -> {args.final} ({len(fin)} paires propres)", flush=True)


if __name__ == "__main__":
    main()
