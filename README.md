# Emotion Classification with Attention

<img width="1920" height="1080" alt="Screenshot 2026-07-20 020426" src="https://github.com/user-attachments/assets/7628d311-e80d-4151-ab81-38d2817b206b" />

<img width="1920" height="1080" alt="Screenshot 2026-07-20 020450" src="https://github.com/user-attachments/assets/74c0b1bb-0fa3-4fe7-9e26-b96935006bda" />


A reproducible six-class emotion-classification project using GoEmotions. It compares LSTM, GRU, BiLSTM with additive attention, and a fine-tuned DistilBERT model, then exposes the validated artifacts through Streamlit.

## Storage policy

All project-owned work stays under this repository on `D:`:

- `.venv` holds the Python environment.
- `.cache` holds pip, Hugging Face, and temporary files.
- `data` holds processed GoEmotions splits.
- `checkpoints` holds resumable training states.
- `artifacts` holds deployable models and evaluation output.

The cache setup is handled by `emotion_classifier.config.configure_d_local_caches()` in Python and by [`scripts/install_on_d.ps1`](scripts/install_on_d.ps1) during installation. Do not relocate these directories to `C:`.

## Setup

From the repository root in PowerShell:

```powershell
.\scripts\install_on_d.ps1
```

The installer deliberately redirects `TEMP`, `TMP`, pip, and Hugging Face cache directories into this D: workspace. It may take a while because PyTorch is a large dependency.

## Data policy

GoEmotions is a multi-label dataset. This project builds a defensible six-class softmax dataset by retaining only rows with exactly one raw label and only when that label is one of:

`joy`, `sadness`, `anger`, `fear`, `surprise`, or `disgust`.

Rows with mixed labels, unsupported labels, blank text, or duplicate text are excluded. The retained examples are deduplicated and re-split with stratified sampling into train (70%), validation (15%), and test (15%) sets. The resulting statistics, rejection counts, text-length summary, and per-split class counts are saved in `data/processed/data_report.json`.

```powershell
$env:EMOTION_PROJECT_ROOT = $PWD
.\.venv\Scripts\python.exe scripts\prepare_data.py
```

## Download pretrained vectors

The requested custom-model baseline uses Stanford GloVe 6B 100-dimensional vectors. The helper
downloads the archive and extracts only `glove.6B.100d.txt` under this D: workspace; it does not
use C:. The archive is kept by default for reproducibility.

```powershell
.\scripts\download_glove.ps1
```

## Train models

Custom models default to deterministic random embeddings. For the requested pretrained setup, provide a local GloVe or FastText text-vector file stored on `D:`. The loader only retains vectors that occur in the training vocabulary.

```powershell
$glove = "$PWD\data\embeddings\glove.6B.100d.txt"
.\.venv\Scripts\python.exe scripts\train_custom.py --model lstm --glove-path $glove
.\.venv\Scripts\python.exe scripts\train_custom.py --model gru --glove-path $glove
.\.venv\Scripts\python.exe scripts\train_custom.py --model bilstm_attention --glove-path $glove
.\.venv\Scripts\python.exe scripts\train_transformer.py
```

Each custom run saves a model, vocabulary, label mapping, history, test metrics, confusion matrix, model size, and inference-speed benchmark under `artifacts/<model-name>/`. The transformer stores its checkpoint and tokenizer in `artifacts/distilbert/`.

## Current evaluated release

The current run uses the fixed GoEmotions split saved in `data/processed` and the requested
GloVe 100d baseline for the custom models. Macro F1 is the primary comparison metric.

| Model | Test accuracy | Test macro F1 | Size (MiB) | Inference (ms/example) |
| --- | ---: | ---: | ---: | ---: |
| LSTM | 0.763 | 0.760 | 1.476 | 0.032 |
| GRU | 0.777 | 0.772 | 1.364 | 0.025 |
| BiLSTM + Attention | 0.775 | **0.774** | 2.180 | 0.106 |
| DistilBERT | **0.778** | 0.747 | 255.429 | 7.941 |

**Deployment selection: BiLSTM + Attention.** It has the strongest held-out macro F1 and is the
only model that provides the token-level attention inspection required by the application. The
machine-readable comparison and selection rationale live in `artifacts/model_comparison.json`.

## Run the four-view application

After at least one model has been trained, start the desktop-first application from the project
root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```

The four views are Prediction, Explanation, Model comparison, and About. The app displays an
explicit training state instead of inventing a prediction when a selected model artifact is not yet
available.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
```

## Responsible use

An emotion prediction is not a mental-health assessment. Single-label output can miss mixed feelings, sarcasm, cultural context, and slang. Do not use the app for diagnosis, employee monitoring, or other high-stakes decisions.
