#!/usr/bin/env python3
"""Curature des corpus fon<->fr pour le fine-tuning MT.

Techniques (OpusFilter / Nodalida 2023 / WMT24 low-resource) :
- dédup exact sur le fon normalisé, inter-corpus (priorité licence propre)
- filtres shallow : tokens min, ratio de longueur, ratio alphabétique, src==tgt
- score qualité heuristique par paire + tags source/license/domain
- sortie parquet compact + rapport markdown

Usage: .venv/bin/python curate.py [--max-per-corpus N]
"""
import os, re, json, unicodedata, argparse, urllib.request, urllib.parse
from collections import Counter, defaultdict

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data_curation")

# (hf_id, license, domaine, priorité dédup)
CORPORA = [
    ("Joahnne/fonassist-corpus",            "CC-BY-4.0",   "juridique-admin", 0),
    ("Flex1-tech/fon-french-parallel-corpus","CC-BY-4.0",   "dialogue",        1),
    ("beethogedeon/fr_fon",                  "Apache-2.0",  "dialogue",        2),
    ("aiana94/polynews-parallel",            "CC-BY-NC",    "actualites",      3),
    ("jonathansuru/fr_fon",                  "sans licence","dialogue",        4),
    ("CapitainVigs/mece-fongbe-corpus",      "other",       "conversation",    5),
    ("michsethowusu/fon-french_sentence-pairs","sans licence","religieux-jw",  6),
    ("amaniopia/fon_french_translation",     "sans licence","mixte",           7),
    ("masakhane/mafand",                     "CC-BY-NC",    "divers",          8),
]

FON_CHARS = set("ɛɔɖŋɣƑƒƉƲƥ")
PUNCT = re.compile(r"[^\w\s]", re.UNICODE)


def norm_key(t):
    t = unicodedata.normalize("NFC", t or "").lower()
    t = PUNCT.sub("", t)
    return re.sub(r"\s+", " ", t).strip()


def pick_pair(row):
    """Extrait (fon, fr) d'une ligne à schéma variable."""
    fon = fr = None
    for k, v in row.items():
        if v is None:
            continue
        kl = str(k).lower()
        s = str(v).strip()
        if not s or s.lower() in ("none", "nan"):
            continue
        if fon is None and any(t in kl for t in ("fon", "fongbe", "src", "source", "sentence_fon", "fongbe")):
            fon = s
        elif fr is None and any(t in kl for t in ("fr", "fra", "french", "tgt", "target", "trad", "translation")):
            fr = s
    if fon is None or fr is None:
        # fallback : deux premières colonnes texte
        vals = [str(v).strip() for v in row.values()
                if v is not None and str(v).strip().lower() not in ("none", "nan")]
        if len(vals) >= 2 and fon is None:
            fon, fr = vals[0], vals[1] if fr is None else fr
    return fon, fr


def alpha_ratio(t):
    if not t:
        return 0.0
    letters = sum(1 for c in t if c.isalpha() or c in "ɛɔɖŋɣƑƒƉƲƥ")
    return letters / len(t)


NON_LATIN_OK = set("ɣɁƓƔ")  # lettres fon d'origine greek runique, acceptées


def latin_ratio(t):
    letters = [c for c in t if c.isalpha()]
    if not letters:
        return 0.0
    ok = sum(1 for c in letters
             if "LATIN" in unicodedata.name(c, "") or c in NON_LATIN_OK)
    return ok / len(letters)


def quality_score(fon, fr):
    """Score 0-1 : plausibilité stats (pas une vérité)."""
    lf, lt = len(fon), len(fr)
    if not lf or not lt:
        return 0.0
    # ratio de longueur caractères : le français est en moyenne plus long
    r = lf / lt
    score = 1.0 - min(abs(r - 0.62) / 0.62, 1.0) * 0.5  # optimum ~0.62, dégradé symétrique
    # ponctuation : présence de phrase complète côté FR
    if any(c in fr for c in ".!?"):
        score += 0.15
    # longueur moyenne des mots FR raisonnable (3-8)
    wl = lt / max(len(fr.split()), 1)
    score += 0.15 if 3 <= wl <= 8 else 0.0
    # caractères spécifiques fon = signal orthographique (léger bonus, pas filtre)
    if any(c in FON_CHARS for c in fon):
        score += 0.1
    return round(min(score, 1.0), 3)


def filters_ok(fon, fr):
    """Retourne (ok, raison_rejet)."""
    if not fon or not fr:
        return False, "vide"
    wf, wr = fon.split(), fr.split()
    if len(wf) < 2 or len(wr) < 2:
        return False, "trop_court"
    if len(wf) <= 3 and len(wr) <= 3:
        return False, "les_deux<=3tokens"
    if len(wf) > 120 or len(wr) > 120:
        return False, "trop_long"
    if norm_key(fon) == norm_key(fr):
        return False, "identique"
    lf, lt = len(fon), len(fr)
    r = lf / lt
    if not (0.25 <= r <= 2.8):
        return False, "ratio_longueur"
    if alpha_ratio(fon) < 0.6 or alpha_ratio(fr) < 0.6:
        return False, "non_alphabetique"
    if latin_ratio(fon) < 0.8:
        return False, "non_latin"
    wr_ = len(wr) / max(len(wf), 1)
    if not (0.3 <= wr_ <= 4.0):
        return False, "ratio_mots"
    return True, ""


def _ds_server_json(path):
    import urllib.request, urllib.parse
    return json.loads(urllib.request.urlopen(
        f"https://datasets-server.huggingface.co{path}", timeout=30).read())


def ngrams(t, n=3):
    w = norm_key(t).split()
    return set(tuple(w[i:i+n]) for i in range(len(w) - n + 1)) if len(w) >= n else {tuple(w)}


class LeakIndex:
    """Index n-grammes -> ids de phrases test (anti-fuite FLORES)."""

    def __init__(self, texts):
        self.ngrams = {}          # ngram -> set(ids)
        self.sent_ngrams = []     # id -> set(ngrams)
        for i, t in enumerate(texts):
            gs = ngrams(t)
            self.sent_ngrams.append(gs)
            for g in gs:
                self.ngrams.setdefault(g, set()).add(i)

    def best_jaccard(self, text):
        gs = ngrams(text)
        if not gs:
            return 0.0
        counts = Counter()
        for g in gs:
            for i in self.ngrams.get(g, ()):
                counts[i] += 1
        if not counts:
            return 0.0
        best = 0.0
        for i, inter in counts.most_common(3):
            union = len(gs) + len(self.sent_ngrams[i]) - inter
            best = max(best, inter / union if union else 0.0)
        return best


def build_flores_index():
    """Charge FLORES dev (fon + fr) -> 2 LeakIndex."""
    import pandas as pd
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "data_test", "flores_dev.parquet")
    df = pd.read_parquet(path)
    cols = list(df.columns)
    sc = "source" if "source" in cols else cols[0]
    tc = "target" if "target" in cols else cols[-1]
    return LeakIndex(df[sc].tolist()), LeakIndex(df[tc].tolist())


def iter_corpus(hf_id, max_rows=None):
    """Stream un dataset HF -> lignes dict. 3 stratégies : auto, config HF, fichier direct."""
    from datasets import load_dataset
    ds = None
    try:
        ds = load_dataset(hf_id, streaming=True, split="train")
    except Exception:
        pass
    if ds is None:
        # config multi-langues : choisir celle contenant 'fon'
        try:
            sp = _ds_server_json(f"/splits?dataset={urllib.parse.quote(hf_id)}")
            splits = sp.get("splits", [])
            cfg = next((s["config"] for s in splits if "fon" in s["config"].lower()),
                       splits[0]["config"] if splits else None)
            if cfg:
                split = next((s["split"] for s in splits if s["config"] == cfg and s["split"] == "train"),
                             next(s["split"] for s in splits if s["config"] == cfg))
                ds = load_dataset(hf_id, cfg, split=split, streaming=True)
        except Exception:
            pass
    if ds is None:
        # fichier tabulaire direct dans le repo (csv/jsonl/parquet < 60 Mo)
        tree = json.loads(urllib.request.urlopen(
            f"https://huggingface.co/api/datasets/{urllib.parse.quote(hf_id)}/tree/main?recursive=true",
            timeout=30).read())
        cands = [(t["path"], t.get("size", 0)) for t in tree if t.get("type") == "file"
                 and t["path"].rsplit(".", 1)[-1].lower() in ("csv", "jsonl", "parquet", "json")]
        cands = [c for c in cands if c[1] < 60_000_000]
        if not cands:
            raise RuntimeError(f"aucune source de données pour {hf_id}")
        path, _ = cands[0]
        url = f"https://huggingface.co/datasets/{urllib.parse.quote(hf_id)}/resolve/main/{urllib.parse.quote(path, safe='()/ ')}"
        ext = path.rsplit(".", 1)[-1].lower()
        builder = {"csv": "csv", "jsonl": "json", "json": "json", "parquet": "parquet"}[ext]
        ds = load_dataset(builder, data_files=url, split="train", streaming=True)
    n = 0
    for row in ds:
        yield row
        n += 1
        if max_rows and n >= max_rows:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-per-corpus", type=int, default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    seen = set()                      # clés de dédup inter-corpus
    stats = defaultdict(Counter)      # source -> Counter kept/rejected
    kept_rows = []                    # (fon, fr, source, license, domain, score)

    # index anti-fuite FLORES (fon et fr)
    print("Chargement index FLORES dev (anti-fuite)…", flush=True)
    idx_fon, idx_fr = build_flores_index()
    LEAK = 0.7

    for hf_id, lic, domain, prio in CORPORA:
        print(f"\n=== {hf_id} ({lic}, {domain}) ===", flush=True)
        try:
            for row in iter_corpus(hf_id, args.max_per_corpus):
                fon, fr = pick_pair(row)
                if not fon or not fr:
                    stats[hf_id]["rejete:extraction"] += 1
                    continue
                fon, fr = fon.strip(), fr.strip()
                ok, why = filters_ok(fon, fr)
                if not ok:
                    stats[hf_id][f"rejete:{why}"] += 1
                    continue
                # anti-fuite : similarité forte avec une phrase du test FLORES
                if (idx_fon.best_jaccard(fon) >= LEAK
                        or idx_fr.best_jaccard(fr) >= LEAK):
                    stats[hf_id]["rejete:fuite_flores"] += 1
                    continue
                key = norm_key(fon)
                if key in seen:
                    stats[hf_id]["rejete:doublon"] += 1
                    continue
                seen.add(key)
                stats[hf_id]["garde"] += 1
                kept_rows.append((fon, fr, hf_id, lic, domain, quality_score(fon, fr)))
        except Exception as e:
            print(f"  ERREUR {hf_id}: {str(e)[:200]}", flush=True)
            stats[hf_id]["erreur"] += 1
        print(f"  gardés={stats[hf_id]['garde']} rejetés={sum(v for k,v in stats[hf_id].items() if k!='garde')}", flush=True)

    # écriture parquet
    import pyarrow as pa, pyarrow.parquet as pq
    table = pa.table({
        "fon": [r[0] for r in kept_rows],
        "fr": [r[1] for r in kept_rows],
        "source": [r[2] for r in kept_rows],
        "license": [r[3] for r in kept_rows],
        "domain": [r[4] for r in kept_rows],
        "quality": [r[5] for r in kept_rows],
    })
    pq.write_table(table, os.path.join(OUT, "pairs_v1.parquet"), compression="zstd")

    # rapport
    lines = ["# Rapport curature MT fon↔fr\n",
             f"Total gardé : **{len(kept_rows)}** paires après dédup + filtres.\n",
             "| Corpus | Licence | Domaine | Gardés | Rejets principaux |",
             "|---|---|---|---|---|"]
    for hf_id, lic, domain, _ in CORPORA:
        c = stats[hf_id]
        rej = ", ".join(f"{k.replace('rejete:','')}={v}" for k, v in c.most_common(4) if k != "garde")
        lines.append(f"| {hf_id} | {lic} | {domain} | {c['garde']} | {rej} |")
    dist = Counter(r[3] for r in kept_rows)
    lines += ["\n## Répartition licences", ""]
    lines += [f"- {k}: {v}" for k, v in dist.most_common()]
    qdist = Counter(round(r[5], 1) for r in kept_rows)
    lines += ["\n## Distribution score qualité", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(qdist.items())]
    with open(os.path.join(OUT, "rapport.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"\nTerminé : {len(kept_rows)} paires -> {OUT}/pairs_v1.parquet")


if __name__ == "__main__":
    main()
