# Bench MT fon→fr — résultats

> Corpus : FLORES-200 dev, 997 paires (ou 100 pour le run local CPU). Génération greedy, pas de beams. Métriques sacrebleu : BLEU + chrF.

## Résultats

| Modèle | n | BLEU | chrF | Temps | Notes |
|---|---|---|---|---|---|
| **Leonel-Maia/nllb_fon_fr** | 997 | **10.06** | **33.19** | 162s GPU | **meilleur open source** — fine-tune NLLB communautaire |
| **NLLB-200-1.3B** | 997 | 9.64 | 31.78 | 212s GPU | pic NLLB base ; 3.3B légèrement en dessous |
| NLLB-200-3.3B | 997 | 9.43 | 31.75 | 591s GPU | |
| NLLB-200-600M | 997 | 7.74 | 29.04 | 108s GPU | |
| finanfa-tech/nllb-fr-fon-v1 (NLLB-600M FT, 66k paires) | 997 | 8.25 | 31.14 | 1304s CPU int8 | meilleur fine-tune NLLB-600M |
| **Google Translate (gtx+at)** | **997** | **14.34** | **38.60** | HTTP | endpoint gratuit sans clé, n=997 complet |
| google/madlad400-3b-mt | 997 | 5.15 | 25.39 | 684s GPU | Apache-2.0 |
| masakhane/m2m100_418M_fon_fr_rel_news | 997 | 4.42 | 25.05 | 584s GPU | |
| masakhane/afribyt5_fon_fr_news | 997 | 2.50 | 19.59 | 271s GPU | |
| masakhane/mt5_fon_fr_news | 997 | 1.71 | 17.97 | 293s GPU | |
| masakhane/byt5_fon_fr_news | 997 | 1.79 | 17.88 | 271s GPU | |
| masakhane/mbart50_fon_fr_news | 997 | 0.08 | 17.64 | 287s GPU | quasi-vide |
| masakhane/afrimt5_fon_fr_news | 997 | 1.53 | 18.64 | 187s GPU | |
| masakhane/afrimbart_fon_fr_news | 997 | 1.17 | 22.67 | 855s GPU | |
| naziftoure/mbart-fr-fon-opus | 997 | 0.01 | 3.07 | 676s GPU | sortie chinoise, mapping cassé |
| Zelyanoth/traduction_fon_french | 997 | 3.46 | 26.66 | 1010s GPU | MADLAD-3B PEFT, fix torchao |
| Zelyanoth/my_fon_translation_model | — | — | — | — | modèle introuvable/privé |
| nellaw/nllb-fongbe-french-translation | — | — | — | — | modèle introuvable/privé |
| esacodeorg/trad-fon | 997 | 5.96 | 29.29 | 1660s GPU beam4 | **claim chrF++ 52.4 NON reproduit** sur FLORES — leur test 500 phrases est probablement plus facile/in-domain |
| NLLB 600M/1.3B/3.3B v1 | 997 | ~1 | ~14 | — | bug src_lang, invalidé |
| madlad-7b-mt-bt | — | — | — | — | OOM T4 (BS32), retest BS8 en file |
| ElFuegoX/fon-fr-lstm | — | — | — | — | tokenizer custom, non chargeable HF |

(kernel Kaggle v2 en file : NLLB 600M/1.3B/3.3B + MADLAD-7B sur 997 phrases)

## Protocole

- Test set : `data_test/flores_dev.parquet` (HF amaniopia/flores-200-fon-fra, 997 paires dev)
- Script local : `bench_mt.py` (transformers, CPU) ; kernel : `kaggle/bench_mt/bench_kaggle.py` (GPU T4)
- Une ligne par essai dans `experiments.csv`
- Limites : FLORES = domaine encyclopédique, pas la cible produit ; éval auto peu fiable pour le fon (MRL 2026) → compléter par éval native

## À faire ensuite

- [x] Tous les modèles HF publics de l'inventaire testés (kernel v4, 16/12)
- [x] esacode trad-fon — **fait 16/12** : BLEU 5.96 / chrF 29.29 sur FLORES, très en dessous de son claim (52.4) et de NLLB-1.3B. Son test set est in-domain/facile → métriques non transférables
- [x] Google Translate (endpoint gtx sans clé) — fait, pas besoin d'API
- [ ] LLMs zero-shot (Gemini/Claude — clés requises)
- [ ] Éval humaine native sur échantillon
