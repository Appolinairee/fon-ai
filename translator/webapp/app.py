import os, sys, json, time, urllib.request, urllib.parse
import torch
from flask import Flask, request, jsonify, send_from_directory
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
app = Flask(__name__)

MODELS = {
    "nllb-600m": "facebook/nllb-200-distilled-600M",
    "nllb-1.3b": "facebook/nllb-200-distilled-1.3B",
    "m2m100": "masakhane/m2m100_418M_fon_fr_rel_news",
    "nllb-ft": os.path.join(ROOT, "models", "nllb-ft"),
    "nllb-ft-bi": os.path.join(ROOT, "models", "nllb-ft-bi"),
    "nllb-ft-bi-v2": os.path.join(ROOT, "models", "nllb-ft-bi-v2"),
    "google": None,
}
_loaded = {"key": None, "tok": None, "model": None}
MODEL_DIRECTIONS = {
    "nllb-1.3b": ["f2f", "r2f"], "nllb-600m": ["f2f", "r2f"],
    "m2m100": ["f2f"], "nllb-ft": ["f2f"], "nllb-ft-bi": ["f2f", "r2f"],
    "nllb-ft-bi-v2": ["f2f", "r2f"], "google": ["f2f", "r2f"],
}


def get_model(key):
    if _loaded["key"] == key and _loaded.get("model") is not None:
        return _loaded["tok"], _loaded["model"]
    _loaded["model"] = None
    import gc; gc.collect()
    mid = MODELS[key]
    name = mid.lower()
    tok = AutoTokenizer.from_pretrained(mid)
    dtype = torch.bfloat16 if any(s in name for s in ("3b", "7b")) else torch.float32
    model = AutoModelForSeq2SeqLM.from_pretrained(mid, dtype=dtype).eval()
    _loaded.update(key=key, tok=tok, model=model)
    return tok, model


_bad_ids_cache = {}

# Caractères Latin-1 légitimes pour fr/fon : toutes les lettres accentuées
# (fr: é è à… / fon: á í ó ú ã õ…) + ponctuation courante.
# Les scripts non-latins (cyrillique, CJK, arabe) restent bloqués par les plages.
_LATIN1_OK = set(
    "àáâãäåæçèéêëìíîïðñòóôõöøùúûüýþÿ"
    "ÀÁÂÃÄÅÆÇÈÉÊËÌÍÎÏÐÑÒÓÔÕÖØÙÚÛÜÝÞß"
    "«»°§ªºµ·¸¿¡¢£¤¥¦¨©¬®¯±²³´¹²³Œœ"
)


def _fon_ok_char(c):
    o = ord(c)
    if c in " \t\n\r":
        return True
    if 0x20 <= o <= 0x7E:
        return True
    # Latin-1 : uniquement les lettres accentuées fr + ponctuation courante
    if chr(o) in _LATIN1_OK:
        return True
    if 0x0100 <= o <= 0x024F:   # Latin Extended-A/B
        return True
    if 0x0250 <= o <= 0x02AF:   # IPA (ɛ ɔ ɖ ɲ ŋ ɣ…)
        return True
    if 0x02B0 <= o <= 0x02FF:   # modifier letters
        return True
    if 0x0300 <= o <= 0x036F:   # combining diacritics (tons)
        return True
    if 0x1E00 <= o <= 0x1EFF:   # Latin Extended Additional
        return True
    return not c.isalpha()     # chiffres/ponctuation non-latins tolérés


def _latin_only_mask(tok):
    """Masque booléen [vocab] : True = token interdit (non-latin)."""
    key = id(tok)
    if key not in _bad_ids_cache:
        n = len(tok)
        mask = torch.zeros(n, dtype=torch.bool)
        for piece, tid in tok.get_vocab().items():
            s = piece.replace("▁", " ")
            if any(not _fon_ok_char(c) for c in s):
                mask[tid] = True
        _bad_ids_cache[key] = mask
    return _bad_ids_cache[key]


class _LatinOnlyProcessor:
    def __init__(self, mask):
        self.mask = mask

    def __call__(self, input_ids, scores):
        m = self.mask.to(scores.device)
        if m.shape[0] > scores.shape[1]:
            m = m[:scores.shape[1]]
        elif m.shape[0] < scores.shape[1]:
            m = torch.cat([m, torch.zeros(scores.shape[1] - m.shape[0], dtype=torch.bool, device=scores.device)])
        scores.masked_fill_(m, -float("inf"))
        return scores


def translate_hf(key, text, direction="f2f"):
    tok, model = get_model(key)
    name = MODELS[key].lower()
    kwargs = {}
    if "nllb" in name:
        if direction == "r2f":
            tok.src_lang = "fra_Latn"; tok.tgt_lang = "fon_Latn"
            bos = tok.convert_tokens_to_ids("fon_Latn")
        else:
            tok.src_lang = "fon_Latn"; tok.tgt_lang = "fra_Latn"
            bos = tok.convert_tokens_to_ids("fra_Latn")
        if bos is not None and bos >= 0:
            kwargs["forced_bos_token_id"] = bos
        kwargs["logits_processor"] = [_LatinOnlyProcessor(_latin_only_mask(tok))]
        enc = tok(text, return_tensors="pt", padding=True, truncation=True, max_length=256)
    elif "m2m100" in name:
        enc = tok(text, return_tensors="pt", padding=True, truncation=True, max_length=256)
        bos = tok.convert_tokens_to_ids("__fra__")
        if bos is not None and bos >= 0:
            kwargs["forced_bos_token_id"] = bos
    else:
        enc = tok(text, return_tensors="pt", padding=True, truncation=True, max_length=256)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=160, do_sample=False,
                             no_repeat_ngram_size=3, repetition_penalty=1.2, **kwargs)
    return tok.decode(out[0], skip_special_tokens=True)


def translate_google(text, direction="f2f"):
    sl, tl = ("fon", "fr") if direction == "f2f" else ("fr", "fon")
    q = urllib.parse.quote(text)
    urls = [
        f"https://clients5.google.com/translate_a/t?client=dict-chrome-ex&sl={sl}&tl={tl}&q={q}",
        f"https://translate.googleapis.com/translate_a/single?client=gtx&sl={sl}&tl={tl}&dt=t&q={q}",
    ]
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
    for url in urls:
        for attempt in range(2):
            try:
                req = urllib.request.Request(url, headers=headers)
                data = json.loads(urllib.request.urlopen(req, timeout=30).read())
                if "clients5" in url:
                    parts = [s if isinstance(s, str) else s[0] for s in data if s]
                    return "".join(parts)
                return "".join(seg[0] for seg in data[0] if seg[0])
            except Exception:
                time.sleep(1.5)
    raise RuntimeError("google injoignable")


@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.route("/api/models")
def models():
    models = [
        ("nllb-1.3b", "NLLB-200 1.3B (open, CC-BY-NC)", True),
        ("nllb-600m", "NLLB-200 600M (open, CC-BY-NC, rapide)", True),
        ("m2m100", "Masakhane M2M-100 418M (fine-tuné)", True),
        ("nllb-ft", "NLLB-600M fine-tuné fon→fr (notre corpus 273k)", True),
        ("nllb-ft-bi", "NLLB-600M fine-tuné BIDIRECTIONNEL fon↔fr", True),
        ("nllb-ft-bi-v2", "NLLB-600M bidirectionnel v2 (corpus propre 125k)", True),
        ("google", "Google Translate (endpoint gratuit)", False),  # directions fixées ci-dessous
    ]
    return jsonify({"models": [
        {"id": k, "label": lbl, "local": loc, "directions": MODEL_DIRECTIONS[k]}
        for k, lbl, loc in models
    ]})


@app.route("/api/bench")
def bench():
    import csv, re
    path = os.path.join(ROOT, "..", "experiments.csv")
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not (r.get("bleu") or r.get("chrf")):
                continue
            m = re.search(r"n=(\d+)", r.get("remarques", "") or "")
            rows.append({
                "systeme": r.get("systeme", ""), "modele": r.get("modele", ""),
                "bleu": float(r["bleu"]) if r.get("bleu") else None,
                "chrf": float(r["chrf"]) if r.get("chrf") else None,
                "n": int(m.group(1)) if m else None,
                "remarques": r.get("remarques", ""), "date": r.get("date", ""),
            })
    rows.sort(key=lambda x: (x["n"] or 0, x["chrf"] or 0), reverse=True)
    return jsonify({"rows": rows})


_df_cache = {}
_ext_cfg = {}


def _test_df():
    if "df" not in _df_cache:
        import pandas as pd
        _df_cache["df"] = pd.read_parquet(os.path.join(ROOT, "..", "data_test", "flores_dev.parquet"))
    return _df_cache["df"]


def _pred_path(model):
    for d in [os.path.join(ROOT, "..", "data_test", "preds"),
              os.path.join(ROOT, "..", "kaggle", "out_v2", "preds"),
              os.path.join(ROOT, "..", "kaggle", "out_v4", "preds"),
              os.path.join(ROOT, "..", "kaggle", "out_esacode", "preds"),
              os.path.join(ROOT, "..", "kaggle", "out_zelyanoth", "preds")]:
        p = os.path.join(d, model + ".jsonl")
        if os.path.exists(p):
            return p
    return None


def _ext_split(ds_id):
    if ds_id not in _ext_cfg:
        base = "https://datasets-server.huggingface.co"
        sp = json.loads(urllib.request.urlopen(f"{base}/splits?dataset={urllib.parse.quote(ds_id)}", timeout=20).read())
        splits = sp.get("splits", [])
        cfg = splits[0]["config"]
        split = next((s["split"] for s in splits if s["config"] == cfg and s["split"] == "train"), splits[0]["split"])
        _ext_cfg[ds_id] = (cfg, split)
    return _ext_cfg[ds_id]


def _pick_pair(row):
    fon = fr = None
    for k, v in row.items():
        kl = str(k).lower()
        if fon is None and any(t in kl for t in ("fon", "fongbe", "source", "src", "sentence_fon")):
            fon = str(v)
        if fr is None and any(t in kl for t in ("fr", "fra", "french", "target", "tgt", "trad")):
            fr = str(v)
    if fon is None:
        vals = [str(v) for v in row.values() if v is not None]
        fon = vals[0] if vals else ""
    return fon, fr or ""


_curated_cache = {}


def _curated_df():
    if "df" not in _curated_cache:
        import pandas as pd
        _curated_cache["df"] = pd.read_parquet(
            os.path.join(ROOT, "..", "data_curation", "pairs_v1.parquet"))
    return _curated_cache["df"]


@app.route("/api/pairs")
def pairs():
    src = request.args.get("src", "test")
    q = (request.args.get("q") or "").strip().lower()
    off = max(0, int(request.args.get("offset", 0)))
    lim = min(300, int(request.args.get("limit", 100)))
    out = {"rows": [], "total": None, "has_more": False}

    if src == "test":
        df = _test_df()
        cols = list(df.columns)
        sc = "source" if "source" in cols else cols[0]
        tc = "target" if "target" in cols else cols[-1]
        sub = df
        if q:
            mask = df[sc].str.lower().str.contains(q, regex=False) | df[tc].str.lower().str.contains(q, regex=False)
            sub = df[mask]
        total = len(sub)
        page = sub.iloc[off:off + lim]
        out["rows"] = [{"fon": r[sc], "fr": r[tc]} for _, r in page.iterrows()]
        out["total"] = total
        out["has_more"] = off + lim < total

    elif src.startswith("pred:"):
        path = _pred_path(src[5:])
        if not path:
            return jsonify({"error": "prédictions introuvables"}), 404
        rows = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                fon = r.get("src", "")
                pred = r.get("pred", r.get("prediction", ""))
                ref = r.get("ref", r.get("tgt", ""))
                if q and q not in (fon + " " + pred + " " + ref).lower():
                    continue
                rows.append({"fon": fon, "fr": pred, "ref": ref})
        out["total"] = len(rows)
        out["rows"] = rows[off:off + lim]
        out["has_more"] = off + lim < len(rows)

    elif src.startswith("ext:"):
        ds_id = src[4:]
        try:
            cfg, split = _ext_split(ds_id)
            base = "https://datasets-server.huggingface.co"
            if q:
                url = (f"{base}/search?dataset={urllib.parse.quote(ds_id)}&config={urllib.parse.quote(cfg)}"
                       f"&split={urllib.parse.quote(split)}&query={urllib.parse.quote(q)}&offset={off}&length={lim}")
            else:
                url = (f"{base}/rows?dataset={urllib.parse.quote(ds_id)}&config={urllib.parse.quote(cfg)}"
                       f"&split={urllib.parse.quote(split)}&offset={off}&length={lim}")
            req = urllib.request.Request(url, headers={"User-Agent": "fongbe-translator/1.0"})
            data = json.loads(urllib.request.urlopen(req, timeout=30).read())
        except Exception as e:
            # fallback : téléchargement direct du fichier (datasets-server ne convertit pas tout)
            try:
                import pandas as pd, io
                tree = json.loads(urllib.request.urlopen(
                    f"https://huggingface.co/api/datasets/{urllib.parse.quote(ds_id)}/tree/main", timeout=20).read())
                files = [(t["path"], t.get("size", 0)) for t in tree
                         if t.get("type") == "file" and t["path"].rsplit(".", 1)[-1] in ("csv", "jsonl", "parquet")]
                files = [f for f in files if f[1] < 60_000_000]
                if not files:
                    raise RuntimeError("pas de fichier tabulaire <60MB")
                fname = files[0][0]
                raw = urllib.request.urlopen(
                    f"https://huggingface.co/datasets/{urllib.parse.quote(ds_id)}/resolve/main/{fname}", timeout=60).read()
                df = pd.read_parquet(io.BytesIO(raw)) if fname.endswith("parquet") else pd.read_csv(io.BytesIO(raw)) if fname.endswith("csv") else pd.read_json(io.BytesIO(raw), lines=True)
                sub = df
                if q:
                    txt = sub.astype(str).apply(lambda r: " ".join(r), axis=1).str.lower()
                    sub = sub[txt.str.contains(q, regex=False)]
                out["total"] = len(sub)
                page = sub.iloc[off:off + lim]
                for _, r in page.iterrows():
                    fon, fr = _pick_pair({str(k): v for k, v in r.items()})
                    out["rows"].append({"fon": fon, "fr": fr})
                out["has_more"] = off + lim < len(sub)
                return jsonify(out)
            except Exception as e2:
                return jsonify({"error": f"datasets-server: {str(e)[:100]} | fallback: {str(e2)[:100]}"}), 502
        num_rows = data.get("num_rows_total")
        for r in data.get("rows", []):
            fon, fr = _pick_pair(r.get("row", {}))
            out["rows"].append({"fon": fon, "fr": fr})
        out["total"] = num_rows
        out["has_more"] = off + lim < (num_rows or 0)

    elif src.startswith("curated:"):
        tier = src[8:]
        df = _curated_df()
        if tier == "propre":
            df = df[df["license"].isin(["CC-BY-4.0", "Apache-2.0"])]
        elif tier == "nc":
            df = df[df["license"].str.contains("NC", na=False)]
        if q:
            mask = (df["fon"].str.lower().str.contains(q, regex=False)
                    | df["fr"].str.lower().str.contains(q, regex=False))
            df = df[mask]
        out["total"] = len(df)
        page = df.iloc[off:off + lim]
        out["rows"] = [{"fon": r["fon"], "fr": r["fr"],
                        "meta": f"{r['source']} · {r['license']} · score {r['quality']:.2f}"}
                       for _, r in page.iterrows()]
        out["has_more"] = off + lim < len(df)

    elif src.startswith("challenge:"):
        import pandas as pd
        which = src[10:] or "Train_reliable"
        path = f"/home/appolinaire/Projects/fongbe-challenge/data/{which}.csv"
        try:
            df = pd.read_csv(path, usecols=lambda c: "transcription" in c.lower() or c.lower() in ("id", "filename"))
        except Exception:
            df = pd.read_csv(path)
        tcol = next((c for c in df.columns if "transcription" in c.lower()), df.columns[-1])
        sub = df[df[tcol].astype(str).str.lower().str.contains(q, regex=False)] if q else df
        out["total"] = len(sub)
        page = sub.iloc[off:off + lim]
        out["rows"] = [{"fon": r[tcol], "fr": ""} for _, r in page.iterrows()]
        out["has_more"] = off + lim < len(sub)

    else:
        return jsonify({"error": "source inconnue"}), 400
    return jsonify(out)


@app.route("/api/datasets")
def datasets():
    import pandas as pd
    out = {"test": None, "predictions": [], "external": [], "challenge": None}

    # Corpus de test FLORES (local)
    try:
        df = pd.read_parquet(os.path.join(ROOT, "..", "data_test", "flores_dev.parquet"))
        cols = list(df.columns)
        src_col = "source" if "source" in cols else cols[0]
        tgt_col = "target" if "target" in cols else cols[-1]
        rows = df.head(2000)
        out["test"] = {
            "name": "FLORES-200 dev (amaniopia/flores-200-fon-fra)",
            "n": len(rows), "license": "CC-BY-SA-4.0",
            "source": "https://huggingface.co/datasets/amaniopia/flores-200-fon-fra",
            "samples": [{"src": r[src_col], "tgt": r[tgt_col]} for _, r in rows.head(5).iterrows()],
        }
    except Exception as e:
        out["test"] = {"error": str(e)[:200]}

    # Prédictions par modèle (local + kaggle)
    pred_dirs = [os.path.join(ROOT, "..", "data_test", "preds"),
                 os.path.join(ROOT, "..", "kaggle", "out_v2", "preds"),
                 os.path.join(ROOT, "..", "kaggle", "out_v4", "preds"),
                 os.path.join(ROOT, "..", "kaggle", "out_esacode", "preds"),
                 os.path.join(ROOT, "..", "kaggle", "out_zelyanoth", "preds")]
    seen = set()
    for d in pred_dirs:
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if not fn.endswith(".jsonl"):
                continue
            path = os.path.join(d, fn)
            name = fn[:-6]
            if name in seen:
                continue
            seen.add(name)
            try:
                lines = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
                s0 = lines[0]
                out["predictions"].append({
                    "model": name, "n": len(lines),
                    "sample": {"src": s0.get("src", ""), "pred": s0.get("pred", s0.get("prediction", "")), "ref": s0.get("ref", s0.get("tgt", ""))},
                })
            except Exception:
                pass

    # Corpus d'entraînement externes (streaming HF, 3 exemples chacun)
    external = [
        ("Flex1-tech/fon-french-parallel-corpus", "57 458 paires fon↔fr — Daily Dialogues/Zenodo", "CC-BY-4.0"),
        ("michsethowusu/fon-french_sentence-pairs", "504 712 paires fon↔fr — contenu JW", "sans licence HF"),
        ("FrancophonIA/FFR", "80 125 lignes FFRv2 + Daily Dialogues", "CC-BY-NC-SA"),
        ("CapitainVigs/mece-fongbe-corpus", "140 814 paires SFT conversations", "licence other"),
        ("jonathansuru/fr_fon", "54 749 paires fr→fon — même source Daily Dialogues", "sans licence"),
        ("Joahnne/fonassist-corpus", "747 paires relues humainement, non-religieuses", "CC-BY-4.0"),
        ("beethogedeon/fr_fon", "4 158 paires fr↔fon Daily Dialogues", "Apache-2.0"),
        ("masakhane/mafand", "5 443 phrases alignées africaines", "CC-BY-NC"),
        ("aiana94/polynews-parallel", "2 609 paires actualités AFP", "CC-BY-NC"),
        ("amaniopia/fon_french_translation", "23 915 paires — back-translation synthétique", "sans licence"),
    ]
    base = "https://datasets-server.huggingface.co"
    meta_only = request.args.get("meta") == "1"
    for ds_id, desc, lic in external:
        entry = {"id": ds_id, "desc": desc, "license": lic, "url": f"https://huggingface.co/datasets/{ds_id}", "samples": []}
        if meta_only:
            out["external"].append(entry)
            continue
        try:
            sp = json.loads(urllib.request.urlopen(
                f"{base}/splits?dataset={urllib.parse.quote(ds_id)}", timeout=20).read())
            splits = sp.get("splits", [])
            if not splits:
                raise RuntimeError("aucun split")
            cfg = splits[0]["config"]
            split = next((s["split"] for s in splits if s["config"] == cfg and s["split"] == "train"), splits[0]["split"])
            rows = json.loads(urllib.request.urlopen(
                f"{base}/first-rows?dataset={urllib.parse.quote(ds_id)}&config={urllib.parse.quote(cfg)}&split={urllib.parse.quote(split)}",
                timeout=30).read())
            for r in rows.get("rows", [])[:3]:
                entry["samples"].append({k: str(v)[:300] for k, v in r.get("row", {}).items()})
        except Exception as e:
            entry["error"] = str(e)[:150]
        out["external"].append(entry)

    # Données challenge ASR (transcriptions fon mono-langue)
    try:
        ch = "/home/appolinaire/Projects/fongbe-challenge/data/Train_reliable.csv"
        cdf = pd.read_csv(ch, nrows=20000)
        out["challenge"] = {
            "name": "fongbe-challenge Train_reliable (Zindi/JML ASR)",
            "n": len(cdf), "license": "données challenge",
            "note": "transcriptions fon mono-langue (audio→texte), pas de paires FR — utile pour back-translation et normalisation",
            "samples": [{"fon": r["transcription"]} for _, r in cdf.head(5).iterrows()],
        }
    except Exception as e:
        out["challenge"] = {"error": str(e)[:200]}

    return jsonify(out)


@app.route("/api/translate", methods=["POST"])
def translate():
    body = request.get_json(force=True)
    text = (body.get("text") or "").strip()
    key = body.get("model") or "nllb-600m"
    direction = body.get("direction") or "f2f"
    if not text:
        return jsonify({"error": "texte vide"}), 400
    if key not in MODELS:
        return jsonify({"error": "modèle inconnu"}), 400
    if direction not in ("f2f", "r2f"):
        return jsonify({"error": "direction invalide"}), 400
    if direction not in MODEL_DIRECTIONS.get(key, ["f2f"]):
        return jsonify({"error": f"{key} ne supporte que fon→fr"}), 400
    t0 = time.time()
    try:
        pred = translate_google(text, direction) if key == "google" else translate_hf(key, text, direction)
        return jsonify({"pred": pred, "model": key, "direction": direction,
                        "sec": round(time.time() - t0, 2)})
    except Exception as e:
        return jsonify({"error": str(e)[:300]}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8765, debug=False)
