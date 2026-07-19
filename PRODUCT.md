# Emotion Classification with Attention

## Product Overview

A Streamlit application that analyzes user-provided text and predicts one of six core emotions:

* Joy
* Sadness
* Anger
* Fear
* Surprise
* Disgust

The application compares traditional sequence models, an attention-based model, and a fine-tuned transformer.

## Target Users

* NLP students and researchers
* Data scientists comparing text-classification architectures
* Users exploring emotional signals in written text

## Core User Flow

1. The user enters text or selects an example.
2. The application preprocesses the text.
3. The selected model predicts emotion probabilities.
4. The application displays:

   * Dominant emotion
   * Confidence score
   * Probability chart for all six emotions
   * Token-level attention heatmap when available

## Models

* LSTM
* GRU
* BiLSTM with Attention
* DistilBERT fine-tuned with HuggingFace Trainer

Custom models use pretrained GloVe or FastText embeddings.

## Dataset

**Source:** GoEmotions
**Provider:** Google Research
**URL:** `https://huggingface.co/datasets/google-research-datasets/go_emotions`

Original labels will be mapped into the six supported emotion classes. Ambiguous or unsupported samples must be handled using a documented mapping policy.

## Main Features

* Free-text emotion classification
* Six-class confidence visualization
* Attention-based token highlighting
* Example inputs
* Model comparison results
* Responsive Streamlit interface
* Clear loading, validation, and error states

## Evaluation Criteria

Models will be compared using:

* Accuracy
* Macro F1
* Per-class precision
* Per-class recall
* Confusion matrix
* Inference speed
* Model size

Macro F1 is the primary selection metric because class distributions may be imbalanced.

## UI Structure

### Prediction

Text input, model selector, example inputs, prediction result, and confidence chart.

### Explanation

Attention heatmap showing which tokens received higher attention from the BiLSTM-attention model.

### Model Comparison

Metrics table, confusion matrices, training history, model size, and inference speed.

### About

Dataset details, label mapping, model limitations, and responsible-use notice.

## Product Requirements

* Model loading must be cached.
* Predictions must use the same preprocessing pipeline as training.
* Confidence scores must sum approximately to 100%.
* Empty input must not trigger inference.
* Long input must be safely truncated with a visible notice.
* The interface must remain usable on desktop and mobile.
* Attention must be described as a model-inspection signal, not a guaranteed explanation.

## Limitations

* A sentence may express multiple emotions despite receiving one dominant label.
* Sarcasm, cultural context, slang, and mixed emotions may reduce accuracy.
* Predictions must not be used for mental-health diagnosis, employee monitoring, or other high-stakes decisions.

## Success Criteria

* End-to-end training and evaluation pipeline works reproducibly.
* All four architectures are compared consistently.
* The deployed app returns predictions without errors.
* Attention visualization aligns correctly with input tokens.
* The final model achieves the strongest validated macro F1 while maintaining practical inference speed.
