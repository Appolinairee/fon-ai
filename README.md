# Fonverse

Suite d'outils et de modèles pour le **fongbe (fon)** — langue du Bénin — et le **français** : traduction texte, reconnaissance vocale, et assistant vocal complet (audio fon → réponse audio français).

## Applications

| App | Chemin | Description |
|---|---|---|
| **Traducteur** | `translator/webapp/` | Webapp Flask (:8765) — traduction fon ↔ fr avec 4 moteurs : NLLB-600M, NLLB-1.3B, NLLB fine-tuné (corpus 273k), Google |
| **Voice Studio** | `voice/` | Pipeline vocal (:8770) — audio fon → ASR → MT → LLM → TTS français, avec streaming SSE temps réel, mémoire conversationnelle, modes conversation/développeur |

## Pipeline vocal (`voice/`)

```
audio fon (wav/webm)
  → ASR    : w1-aug (wav2vec2-BERT ONNX int8 + KenLM beam) → transcription fon
  → MT     : Google Translate (fallback NLLB local)          → français
  → LLM    : DeepSeek (streaming SSE, historique 8 tours,
             entrée duale transcription+traduction)          → réponse française
  → TTS    : Kokoro-82M (streaming par phrase, PCM 24 kHz)   → audio français
```

Latences typiques à chaud : ASR ~6-17s · MT ~0.3s · LLM ~15-25s (streamé) · TTS ~15-25s (parallèle du LLM).

## Modèles

- **ASR fon** : `w1-aug` — système ONNX int8 + KenLM (packagé dans `zindi-fongbe-asr`, non commité ici)
- **MT fon→fr** : NLLB-200 (base + fine-tuné maison sur 273k paires), Google Translate, M2M100
- **LLM** : DeepSeek-V3 via API OpenAI-compatible (fournisseurs configurables : groq, gemini, openrouter)
- **TTS fr** : Kokoro-82M (Apache-2.0)

## Données & entraînement (`translator/`)

- `curate.py` : collecte 9 corpus HF, filtres shallow (longueur, ratios, latin), anti-fuite FLORES (Jaccard 3-grammes), dédup priorisée par licence, scoring qualité
- `split.py` : split stratifié par source → `train.parquet` (273k) / `val.parquet` (2.9k)
- `kaggle/` : kernels d'entraînement NLLB-600M (fp16, batch 8×4, checkpoints, éval FLORES)
- Résultats : FLORES BLEU 7.24 / chrF 27.38 (fine-tuné) vs 7.74 / 29.04 (base) — corpus dominé par données JW non licenciées, piste : fine-tune sur `curated:propre` (24k paires CC-BY/Apache)

## Structure

```
fonverse/
├── translator/          # traduction texte + curation + fine-tune
│   ├── webapp/          #   app Flask + modèles
│   ├── curate.py        #   collecte/filtrage corpus
│   ├── split.py         #   split train/val
│   ├── kaggle/          #   kernels Kaggle (finetune, bench, export)
│   ├── bench_*.py       #   benchmarks MT
│   └── research/        #   rapports et documentation
└── voice/               # assistant vocal
    ├── fonvoice/        #   modules asr/mt/llm/tts/pipeline/audio
    ├── app.py           #   webapp Flask + SSE
    ├── web/             #   UI (index, review), samples, icônes
    └── tests/           #   25 tests unitaires (pytest)
```

## Démarrage rapide

```bash
# Traducteur (depuis translator/webapp)
python app.py            # → http://127.0.0.1:8765

# Voice (depuis voice/, venv avec kokoro+misaki+onnxruntime)
python app.py            # → http://127.0.0.1:8770
```

Variables d'environnement : `FONVOICE_LLM_*`, `FONVOICE_TTS_VOICE`, clés API dans `.env` (non commité).

## Feuille de route

- [ ] Fine-tune **bidirectionnel** fr↔fon (données inversées dans le même run — pratique standard, un seul modèle deux sens)
- [ ] Fine-tune sur `curated:propre` (24k paires licences propres)
- [ ] ASR : bench whisper vs w1-aug sur audios jamais vus ; denoise audio
- [ ] Voix : réponse LLM encore plus courte / TTS plus rapide

## Notes

- Poids de modèles et datasets volumineux **non commités** (règle projet) — voir `.gitignore`
- Code sous licences respectives des dépendances ; datasets : voir `translator/research/data/`
