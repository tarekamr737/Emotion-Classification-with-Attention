# Emotion Classification with Attention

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

## Train models

Custom models default to deterministic random embeddings. For the requested pretrained setup, provide a local GloVe or FastText text-vector file stored on `D:`. The loader only retains vectors that occur in the training vocabulary.

```powershell
.\.venv\Scripts\python.exe scripts\train_custom.py --model lstm --glove-path D:\embeddings\glove.6B.100d.txt
.\.venv\Scripts\python.exe scripts\train_custom.py --model gru --glove-path D:\embeddings\glove.6B.100d.txt
.\.venv\Scripts\python.exe scripts\train_custom.py --model bilstm_attention --glove-path D:\embeddings\glove.6B.100d.txt
.\.venv\Scripts\python.exe scripts\train_transformer.py
```

Each custom run saves a model, vocabulary, label mapping, history, test metrics, confusion matrix, model size, and inference-speed benchmark under `artifacts/<model-name>/`. The transformer stores its checkpoint and tokenizer in `artifacts/distilbert/`.

## Verification

```powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
```

## Responsible use

An emotion prediction is not a mental-health assessment. Single-label output can miss mixed feelings, sarcasm, cultural context, and slang. Do not use the app for diagnosis, employee monitoring, or other high-stakes decisions.
