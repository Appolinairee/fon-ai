# Inventaire exhaustif — systèmes de traduction impliquant le fon

> Consolidé le 2026-12-14/16 à partir de recherches parallèles (HF API, littérature/ACL Anthology, services web, datasets) + bench propre sur FLORES-200 dev (997 paires fon→fr).
> Convention : **FT** = fine-tuning, **PEFT** = fine-tuning partiel (LoRA/adapters), **ZS** = zero-shot.
> Statut bench : ✅ testé sur nos 997 phrases / ⏳ en cours / 🔒 accès requis / ❌ non testable.

## A. Classement des scores publics (fon→fr)

| Rang | Système | Comment mis en place | Score rapporté | Accès | Bench nous |
|---|---|---|---|---|---|
| 1 | **esacodeorg/trad-fon** | FT complet de **MADLAD-400-3B** sur corpus propriétaire esacode (fon↔fr + 55 langues africaines, données CC-BY) | chrF++ **52.4**, BLEU 38.4 (500 phrases) | HF gated (accès obtenu 16/12) | ✅ 5.96/29.29 |
| 2 | **LIA/ELYADATA** (IWSLT 2025) | Cascade **ASR + NLLB-1.3B FT** : audio fon → texte fon (HuBERT/AfriHuBERT) puis NLLB fine-tuné fon→fra | ST BLEU **39.6** (audio→texte, pas texte→texte) | papier seul | — |
| 3 | **ElFuegoX/fon-fr-lstm** | **LSTM seq2seq from scratch** (pas de pré-entraînement), ~39k paires custom | BLEU 14.03, chrF 33.29 | HF public | ❌ tokenizer custom hors pipeline HF |
| 4 | **Claude Opus 4.6** | LLM **zero-shot** (prompt direct, pas de FT) | chrF ~34.7 (fon→eng) | API | — |
| 5 | **Gemini 3 Pro** | LLM **zero-shot** | SpBLEU 18.7 / chrF 41.5 (fon→eng) | API | — |
| 6 | **GMU** (IWSLT 2025) | **SeamlessM4T-v2 FT** end-to-end audio→texte français | BLEU 31.96 (ST) | GitHub `mct10/IWSLT2025_LowRes_ST` | — |
| 7 | **masakhane/m2m100_418M_fon_fr_rel_news** | FT de **M2M-100-418M** sur JW300 + LAFAND (news) | BLEU 7.81 (LAFAND) | HF public | ✅ BLEU 4.42 / chrF 25.05 |
| 8 | **nellaw/nllb-fongbe-french-translation** | FT de **NLLB-600M**, sens fr→fon | BLEU 10.29 (fr→fon) | HF public | ✅ en bench v4 |
| 9 | **NLLB-200 base** | Multilingue pré-entraîné (Meta), bitext miné + monolingue, distillé du 54B | ~BLEU 18 (MAFAND, autre corpus) | HF public | ✅ 600M/1.3B/3.3B |
| 10 | **Google Translate** | Système NMT **propriétaire** (fermé, non documenté) | non publié | web/API | ✅ BLEU 14.34 / chrF 38.60 |

## B. Modèles MT open source (HF) — liste complète

### B.1 Bases multilingues (pas de FT fon spécifique)

| Modèle | Architecture / méthode | Couverture fon | Taille | Licence | Bench nous |
|---|---|---|---|---|---|
| facebook/nllb-200-distilled-600M | Transformer enc-déc, distillation du 54B | fon_Latn↔fra_Latn (+198 langues) | 600M | CC-BY-NC ⚠️ | ✅ 7.74 / 29.04 |
| facebook/nllb-200-distilled-1.3B | idem | idem | 1.3B | CC-BY-NC | ✅ **9.64 / 31.78** |
| facebook/nllb-200-3.3B | idem (plus gros distilled) | idem | 3.3B | CC-BY-NC | ✅ 9.43 / 31.75 |
| google/madlad400-3b-mt | Transformer type T5, 3T tokens bitext+monolingue | fon↔450 langues | 3B | Apache-2.0 | ✅ 5.15 / 25.39 |
| google/madlad400-7b-mt-bt | idem, version back-translated | idem | 7B | Apache-2.0 | ❌ OOM T4 14.5 Go |
| google/madlad400-8b/10.7b(-lm) | base LM few-shot | idem | 8-10.7B | Apache-2.0 | non testé |
| jknafou/nllb-200-3.3B-ct2-float16 | NLLB-3.3B quantifié CTranslate2 | idem | 3.3B | CC-BY-NC | = NLLB-3.3B, ignoré |
| M2M-100 base, SeamlessM4T | multilingues Meta | **pas de fon natif** | — | CC-BY-NC | hors scope |

### B.2 Fine-tunés fon↔fr (communauté)

| Modèle | Base | Méthode | Données FT | Sens | Licence | Bench nous |
|---|---|---|---|---|---|---|
| **esacodeorg/trad-fon** | MADLAD-400-3B | FT complet | corpus esacode propriétaire (~136k+ paires CC-BY, 55 langues africaines) | bidirectionnel | Apache + CC-BY, gated (accès obtenu) | ✅ **5.96 / 29.29 — claim 52.4 non reproduit** |
| masakhane/m2m100_418M_{fon_fr,fr_fon}_rel_news (+_ft) | M2M-100-418M | FT complet | JW300 + LAFAND | 1 sens chacun | AFL-3.0 | ✅ fon→fr : 4.42/25.05 |
| masakhane/mbart50_fon_fr_news | mbart-50 | FT complet | MAFAND news | fon→fr | AFL-3.0 | ✅ 0.08 / 17.64 |
| masakhane/afribyt5_fon_fr_news | ByT5 | FT complet | MAFAND news | fon→fr | AFL-3.0 | ✅ 2.50 / 19.59 |
| masakhane/afrimt5_fon_fr_news | mT5 | FT complet | MAFAND news | fon→fr | AFL-3.0 | ✅ 1.53 / 18.64 |
| masakhane/afrimbart_fon_fr_news | mBART | FT complet | MAFAND news | fon→fr | AFL-3.0 | ✅ 1.17 / 22.67 |
| masakhane/{mt5,byt5}_fon_fr_news | mT5 / ByT5 | FT complet | MAFAND news | fon→fr | AFL-3.0 | ✅ 1.71-1.79 / ~18 |
| masakhane/{mbart50,afrimt5,afribyt5,mt5,byt5,m2m100}_fr_fon_* | idem | FT complet | MAFAND news | fr→fon | AFL-3.0 | hors sens |
| nellaw/nllb-fongbe-french-translation | NLLB-600M | FT complet | non documenté | fr→fon | CC-BY-NC | ❌ 404 supprimé |
| NazifToure/mbart-{fr-fon,french-fon}-opus | mbart-50 | FT complet | OPUS ~586k paires | fr→fon | MIT | ✅ sortie chinoise (bug mapping) |
| ElFuegoX/fon-fr-lstm (3 variantes) | **LSTM seq2seq from scratch** | pas de pré-entraînement | ~39k paires custom | fon→fr | non spécifiée | ❌ tokenizer custom |
| Zelyanoth/traduction_fon_french | MADLAD-3B | **PEFT** (adapters/LoRA) | non documenté | fon→fr | non spécifiée | ✅ 3.46 / 26.66 |
| Zelyanoth/my_fon_translation_model | NLLB ? | FT (détails inconnus) | non documenté | ? | non spécifiée | ❌ 404 supprimé |
| Leonel-Maia/nllb_fon_fr | NLLB-600M(?) | FT | non documenté | fon→fr | non spécifiée | ✅ **10.06 / 33.19** |
| finanfa-tech/nllb-fr-fon-v1 | NLLB-600M | FT complet + quantif. CT2 int8 | 66k paires (v9 privé) | fr↔fon | CC-BY-NC | ✅ **8.25 / 31.14** |

## C. Services / produits

### C.1 Grands acteurs

| Service | Fon ? | Implémentation | Note |
|---|---|---|---|
| Google Translate | ✅ | NMT propriétaire, ajouté 27/06/2024 (contributeurs IamYourClounon). Tons ignorés | API payante ; endpoint gtx gratuit non officiel |
| DeepL, Microsoft/Azure, Amazon, Yandex, Apple, PROMT, SYSTRAN, Lingvanex | ❌ | — | vérifié |
| IBM Watson LT | retiré déc. 2024 | — | — |
| Translate.com, Smartcat, Crowdin, Matecat | ❓ incertain | pas de liste publique | — |
| TranslateShell / Lingva / SimplyTranslate | ✅ indirect | frontends de Google Translate | — |
| LibreTranslate | ❓ | self-host, peut charger NLLB/MADLAD | dépend de l'instance |
| Firefox Translations (Bergamot) | ❌ | modèles OPUS-MT par paire | pas de modèle fon |

### C.2 Produits africains / dédiés fon

| Service | Sens | Implémentation | Accès | Note |
|---|---|---|---|---|
| **esacode** | fon↔fr | fine-tune MADLAD-3B, 55+ langues africaines | web + HF gated | collection "African languages" : reco-fon, reco-ewe, reco-peul |
| **IA TonCanva** | fr↔fon + TTS | produit dédié, techno non publique | web freemium | — |
| **JML Traduction** | fon↔fr speech+texte | projet J'aime Ma Langue | web démo | corpus FFSTC lié |
| **GBETCHE** | fon↔fr/en | pipeline Whisper (ASR) + OpenAI (LLM) | API REST + APK | hackathon |
| **Vambo AI** | fon↔50+ langues | API propriétaire | API payante | vambo.ai/languages/fon |
| **Yodi API** (Togo) | fon_Latn↔autres | API propriétaire | API payante | docs.yodi.tg |
| **Translate API 229 langues** | fon↔autres | API propriétaire | API freemium | api229langues.vercel.app |
| Parlons Fongbe Traducteur | fr↔fon | 2 moteurs parallèles | web gratuit | — |
| TranslatorMind / AnythingTranslate | en↔fon | génériques (probablement LLM) | web gratuit | — |
| Dictionnaires (Lexilogos, fongbebenin, apps) | fr↔fon | lexique statique, pas MT | web/app | — |

### C.3 Apps mobiles
FTranslator, LexiFɔngbè, Dictionnaire Fongbé-Français, Dico des Langues Béninoises (Play Store).

## D. LLMs généralistes (zero/few-shot)

| Modèle | Méthode | Score fon↔eng (FLORES+, 10 éch.) | Note |
|---|---|---|---|
| Gemini 3 Pro Preview | zero-shot | SpBLEU 18.7 / chrF 41.5 | meilleur LLM testé |
| Claude Opus 4.6 | zero-shot | SpBLEU 11.6 / chrF 34.7 | bon sur tons/diacritiques |
| Gemini 2.5 Pro | zero-shot | SpBLEU 12.2 / chrF 32.3 | |
| Claude Sonnet 4 | zero-shot | ~4.97 BLEU (autre étude) | |
| GPT-5 | zero-shot | faible (SAHARA ~2.8-3.2 SpBLEU) | |
| Gemini 2.5 Flash | zero-shot | très faible | |
| MaLA-LM mala-500-10b-v2, goldfish fon_latn_full, Qwen/Llama | open LLMs, couverture fon faible | non mesuré | à tester en few-shot |

**Attention papier** : "Evaluating LLMs for Hausa and Fongbe MT" (arXiv 2606.22269) — Fongbe ~3x pire que Hausa en BLEU ; métriques auto peu fiables pour le fon (MRL 2026) → **éval humaine native indispensable**.

## E. Recherche / speech→text fon→fra (IWSLT 2025)

| Équipe | Approche (implémentation) | ST BLEU test | Code |
|---|---|---|---|
| LIA/ELYADATA | cascade : ASR HuBERT/AfriHuBERT (audio→fon) puis **NLLB-1.3B FT** fon→fra | **39.6** | non |
| Organisateurs (FFSTC-2) | cascade + end-to-end comparés | 39.60 / 28.43 | non |
| GMU | **SeamlessM4T-v2 FT** end-to-end audio→texte | 31.96 | ✅ github.com/mct10/IWSLT2025_LowRes_ST |
| JHU | ensemble MBR | 5.60 | non |

Corpus : **FFSTC-2** (61h audio fon→fr, IMSP, restreint). ASR composants : MMS-300m-ft (WER 9.48%), AfriHuBERT, whisper-ft.

## F. Explicitement SANS fon

DeepL, Microsoft/Azure, Amazon, Yandex, Apple, PROMT, SYSTRAN, Lingvanex, Firefox/Bergamot, M2M-100 base, SeamlessM4T (pas de fon natif — seulement via fine-tune), OPUS-MT/Helsinki (pas de paire), Papago.

## G. État du bench propre (FLORES-200 dev, 997 paires)

| Modèle | BLEU | chrF | n | Source |
|---|---|---|---|---|
| Google Translate (gtx+at) | 14.34 | 38.60 | 997 | `experiments.csv` |
| NLLB-200-1.3B | 9.64 | 31.78 | 997 | Kaggle T4 |
| NLLB-200-3.3B | 9.43 | 31.75 | 997 | Kaggle T4 |
| NLLB-200-600M | 7.74 | 29.04 | 997 | Kaggle T4 |
| MADLAD-400-3B | 5.15 | 25.39 | 997 | Kaggle T4 |
| masakhane m2m100 fon_fr | 4.42 | 25.05 | 997 | Kaggle T4 |
| masakhane afrimt5 | 1.53 | 18.64 | 997 | Kaggle T4 |
| masakhane afrimbart | 1.17 | 22.67 | 997 | Kaggle T4 |
| NazifToure mbart-opus | 0.01 | 3.07 | 997 | sortie chinoise (bug) |
| MADLAD-7B | — | — | — | OOM T4 |
| esacode trad-fon | 997 | 5.96 | 29.29 | 1660s beam4 — claim non reproduit |
| finanfa nllb-fr-fon-v1 (CT2 int8) | 997 | 8.25 | 31.14 | 1304s CPU | NLLB-600M FT 66k |
| Zelyanoth traduction_fon_french | 997 | 3.46 | 26.66 | 1010s | MADLAD-3B PEFT |

Kernel Kaggle v4 terminé (16/12) : Leonel-Maia 10.06/33.19 = meilleur open source ; masakhane restants 0.08-2.5 ; 4 modèles non testables (erreur env / privés / CT2-only).

## H. Enseignements

1. **Les bases multilingues (NLLB) battent les fine-tunes communautaires** — les petits FT sur MAFAND (~dizaines de k paires) sous-performent la base sans FT fon.
2. **esacode revendiquait chrF++ 52.4 mais fait 29.3 chez nous** — ses scores sont sur test in-domain ; les claims publics ne sont pas transférables. NLLB-1.3B et Leonel-Maia restent les meilleurs open source mesurés.
3. **Google Translate reste le meilleur service** (14.34/38.60) mais est fermé ; NLLB-1.3B est le meilleur open source testable.
4. **Les scores auto (BLEU/chrF) sont peu fiables pour le fon** → éval native requise avant toute conclusion.
5. **Sens unique** : la plupart des FT communautaires sont fon→fr OU fr→fon, pas les deux — esacode est bidirectionnel.
