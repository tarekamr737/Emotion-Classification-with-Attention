# Emotion Classification with Attention — Tasks

## 1. Setup

* [x] Create project structure.
* [x] Install PyTorch, Transformers, Datasets, Streamlit, scikit-learn, pandas, and visualization libraries.
* [x] Configure reproducible seeds and device detection.

## 2. Data Pipeline

* [x] Load the GoEmotions dataset from HuggingFace.
* [x] Map raw labels into: joy, sadness, anger, fear, surprise, and disgust.
* [x] Remove unsupported or ambiguous samples.
* [x] Explore class distribution, text lengths, duplicates, and missing values.
* [x] Create stratified train, validation, and test splits.

## 3. Preprocessing

* [x] Clean text while preserving emotion-related punctuation.
* [x] Build vocabulary and tokenize text for sequence models.
* [x] Pad or truncate sequences to a fixed length.
* [x] Load GloVe or FastText embeddings.
* [x] Build the pretrained embedding matrix.

## 4. Custom Models

* [x] Implement LSTM classifier.
* [x] Implement GRU classifier.
* [x] Implement BiLSTM with Attention.
* [x] Add early stopping, checkpoints, and learning-rate scheduling.
* [x] Train and tune all custom models.

## 5. Transformer

* [x] Tokenize data using DistilBERT tokenizer.
* [x] Fine-tune DistilBERT with HuggingFace Trainer.
* [x] Save the best checkpoint, tokenizer, and label mapping.

## 6. Evaluation

* [x] Calculate Accuracy and Macro F1.
* [x] Generate per-class Precision and Recall.
* [x] Plot confusion matrices.
* [x] Compare model performance, inference speed, and model size.
* [x] Select the best deployment model.

## 7. Explainability

* [x] Extract BiLSTM attention weights.
* [x] Create token-level attention heatmaps.
* [x] Verify token and attention-weight alignment.
* [x] Display explanations with a clear disclaimer that attention is an interpretation aid.

## 8. Streamlit App

* [x] Build the application using **Streamlit**.
* [x] **Design the entire UI using Impeccable Skill** to produce a polished, modern, production-quality interface.
* [x] Implement text input, model selector, and example inputs.
* [x] Display the predicted emotion and confidence score.
* [x] Display a confidence bar chart for all six emotions.
* [x] Display attention heatmaps when using the BiLSTM + Attention model.
* [x] Add model information, limitations, and error handling.
* [x] Cache models and optimize inference for responsiveness.

## 9. UI Testing & Quality Assurance

* [x] **Use Chrome DevTools MCP to evaluate the application before completion.**
* [x] Verify responsive behavior across common desktop and mobile viewports.
* [x] Check console logs and ensure there are no JavaScript or rendering errors.
* [x] Validate accessibility (labels, keyboard navigation, contrast, ARIA where applicable).
* [x] Measure and improve performance using Chrome DevTools audits.
* [x] Fix any detected UI, layout, accessibility, or performance issues.
* [x] Repeat testing until the UI is production-ready.

## 10. Final Delivery

* [x] Test preprocessing, label mapping, inference, and visualization.
* [x] Test empty, long, ambiguous, and unsupported inputs.
* [x] Create `requirements.txt`, `README.md`, and usage instructions.
* [x] Export trained models, tokenizer, label mapping, and evaluation artifacts.
* [x] Verify the complete end-to-end Streamlit workflow before final submission.
