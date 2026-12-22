# Bench finanfa-tech/nllb-fr-fon-v1 (NLLB-600M FT int8 CT2) sur FLORES fon->fr n=997
import json, os, time
import pandas as pd
import ctranslate2
from transformers import AutoTokenizer
import sacrebleu

REPO = "finanfa-tech/nllb-fr-fon-v1"
N = 997

def main():
    from huggingface_hub import snapshot_download
    path = snapshot_download(REPO)
    tok = AutoTokenizer.from_pretrained(path)
    tr = ctranslate2.Translator(path, device="cpu", inter_threads=4)

    df = pd.read_parquet("data_test/flores_dev.parquet")
    srcs, tgts = df["source"].tolist()[:N], df["target"].tolist()[:N]

    tok.src_lang = "fon_Latn"
    preds, t0 = [], time.time()
    BS = 16
    for i in range(0, len(srcs), BS):
        batch = srcs[i:i+BS]
        toks = [tok.convert_ids_to_tokens(tok.encode(s)) for s in batch]
        res = tr.translate_batch(toks, target_prefix=[["fra_Latn"]]*len(batch), beam_size=4, max_decoding_length=96)
        preds += [tok.decode(tok.convert_tokens_to_ids(r.hypotheses[0][1:]), skip_special_tokens=True) for r in res]
        if (i//BS) % 20 == 0:
            print(f"{i}/{len(srcs)} {time.time()-t0:.0f}s", flush=True)

    bleu = sacrebleu.corpus_bleu(preds, [tgts]).score
    chrf = sacrebleu.corpus_chrf(preds, [tgts]).score
    print(json.dumps({"model": REPO, "n": len(preds), "bleu": round(bleu,2), "chrf": round(chrf,2), "sec": round(time.time()-t0)}))
    os.makedirs("data_test/preds", exist_ok=True)
    with open("data_test/preds/finanfa_nllb-fr-fon-v1.jsonl","w") as f:
        for s,p,t in zip(srcs,preds,tgts):
            f.write(json.dumps({"src":s,"pred":p,"tgt":t},ensure_ascii=False)+"\n")

if __name__ == "__main__":
    main()
