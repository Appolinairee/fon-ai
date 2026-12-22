# Datasets & benchmarks MT fon↔fr — inventaire

> Consolidé 2026-12-14. Détail des corpus parallèles, licences, et métriques de référence.

## Corpus parallèles (entraînement possible)

| Dataset | Paires | Licence | Domaine | Qualité | URL |
|---|---|---|---|---|---|
| **Flex1-tech/fon-french-parallel-corpus** | 57 458 | CC-BY-4.0 | consolidé Zenodo 4432712+4266935 | ⭐⭐⭐⭐⭐ audité, dédupliqué | HF datasets |
| **Zenodo 4266935** (Takwimu Lab) | ~53 366 fr-fon | CC-BY-4.0 | blogs, contes, journaux | ⭐⭐⭐⭐⭐ annoté NMT | zenodo.org/records/4266935 |
| **Zenodo 4432712** (Daily Dialogues) | 25 377 | CC-BY-4.0 | conversations quotidiennes | ⭐⭐⭐⭐⭐ | zenodo.org/records/4432712 |
| **FFR v1/v2** (Dossou) | 117k / 54k nettoyé | non spécifiée ⚠️ | JW300 + BeninLangues | ⭐⭐⭐⭐ v1 a des erreurs | github.com/bonaventuredossou/ffr-v1 |
| **MAFAND-MT / LAFAND** | 2 637 train (fr-fon) | CC-BY-NC ⚠️ | actualités (ORTB,Nation…) | ⭐⭐⭐⭐ | HF datasets/masakhane/mafand |
| **JW300** | ~36k en-fon / 28k fr-fon | ⚠️ ToS jw.org | religieux | ⭐⭐⭐ déconseillé | opus.nlpl.eu |
| **AI4D Takwimu** (=Zenodo 4266935) | 53 366 | CC-BY-4.0 | idem | challenge Zindi 2021 | zindi.world |
| **MMTAfrica** | 2 400 fon-fra | CC-BY-4.0 | varié | ⭐⭐⭐ | github.com/edaiofficial/mmtafrica |
| **Helsinki-en-fon-opus-20k** | ~20k | dérivé OPUS | varié | ⭐ MT-auto, douteux | HF datasets |
| **NLLB seed data** | ~915k en-fon (bruité) | Meta | web-mined | ⭐⭐⭐ 32% religieux | OPUS |
| **MƐCE corpus** | ~140k instr. | à vérifier | conversation | ⭐⭐⭐ licences sources | HF CapitaineVigs/mece-fongbe-corpus |

## Corpus parole (speech translation)

| Dataset | Durée | Licence | Note |
|---|---|---|---|
| **FFSTC / FFSTC-2** (IMSP) | 31h / **61h** | CC BY-NC ⚠️ | audio fon + traduction fr — base IWSLT 2025, restreint (contact Kponou) |
| **JML-fon-speech-v1** | 134h transcrites (+208h) | CC-BY-SA-4.0 | tons annotés, linguistes |
| ALFFA | ~6h | public | bench ASR |
| JML global | ~695h | CC-BY-SA | speech corpus |

## Benchmarks

| Benchmark | Contenu fon | Usage |
|---|---|---|
| **FLORES-200/200+** | fon_Latn↔fra_Latn, 997 paires dev (HF: amaniopia/flores-200-fon-fra) | éval standard, CC-BY-SA |
| **SAHARA** (ACL 2025) | MT fra→xx, eng→xx | LLMs, SpBLEU-1K |
| **LAFAND-MT** | fr-fon test 1 579 | news domain |
| **FonBench** | ASR only | WER tone-aware |
| **AI4D Takwimu** | fr→fon/ewe | Zindi 2021, BLEU gagnant ~0.35 |

## Scores de référence (à battre)

- esacode trad-fon : chrF++ **52.4** fon→fr (500 phrases privées)
- IWSLT 2025 ST : BLEU **39.6** (pipeline ASR+MT, audio→texte)
- Masakhane baseline : BLEU ~18-31 (en-fon JW300)
- LLMs : chrF ~34-41 fon→eng ; **éval auto peu fiable pour le fon** (MRL 2026, Adjovi et al.) → prévoyait éval native

## Orthographe / normalisation (rappels)

- Alphabet CENALA : ɖ, ɛ, ɔ, gb, kp, ny, hw, xw ; tons H/L notés ´/` (usage courant : souvent omis)
- Normalisation JML : NFD, minuscules, suppression ponctuation/chiffres
- Attention : tons critiques pour le sens → décider politique de conservation dans le corpus test
