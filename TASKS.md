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
* [ ] Load GloVe or FastText embeddings.
* [ ] Build the pretrained embedding matrix.

## 4. Custom Models

* [x] Implement LSTM classifier.
* [x] Implement GRU classifier.
* [x] Implement BiLSTM with Attention.
* [x] Add early stopping, checkpoints, and learning-rate scheduling.
* [ ] Train and tune all custom models.

## 5. Transformer

* [ ] Tokenize data using DistilBERT tokenizer.
* [ ] Fine-tune DistilBERT with HuggingFace Trainer.
* [ ] Save the best checkpoint, tokenizer, and label mapping.

## 6. Evaluation

* [ ] Calculate Accuracy and Macro F1.
* [ ] Generate per-class Precision and Recall.
* [ ] Plot confusion matrices.
* [ ] Compare model performance, inference speed, and model size.
* [ ] Select the best deployment model.

## 7. Explainability

* [x] Extract BiLSTM attention weights.
* [ ] Create token-level attention heatmaps.
* [x] Verify token and attention-weight alignment.
* [ ] Display explanations with a clear disclaimer that attention is an interpretation aid.

## 8. Streamlit App

* [ ] Build the application using **Streamlit**.
* [ ] **Design the entire UI using Impeccable Skill** to produce a polished, modern, production-quality interface.
* [ ] Implement text input, model selector, and example inputs.
* [ ] Display the predicted emotion and confidence score.
* [ ] Display a confidence bar chart for all six emotions.
* [ ] Display attention heatmaps when using the BiLSTM + Attention model.
* [ ] Add model information, limitations, and error handling.
* [ ] Cache models and optimize inference for responsiveness.

## 9. UI Testing & Quality Assurance

* [ ] **Use Chrome DevTools MCP to evaluate the application before completion.**
* [ ] Verify responsive behavior across common desktop and mobile viewports.
* [ ] Check console logs and ensure there are no JavaScript or rendering errors.
* [ ] Validate accessibility (labels, keyboard navigation, contrast, ARIA where applicable).
* [ ] Measure and improve performance using Chrome DevTools audits.
* [ ] Fix any detected UI, layout, accessibility, or performance issues.
* [ ] Repeat testing until the UI is production-ready.

## 10. Final Delivery

* [ ] Test preprocessing, label mapping, inference, and visualization.
* [ ] Test empty, long, ambiguous, and unsupported inputs.
* [x] Create `requirements.txt`, `README.md`, and usage instructions.
* [ ] Export trained models, tokenizer, label mapping, and evaluation artifacts.
* [ ] Verify the complete end-to-end Streamlit workflow before final submission.
