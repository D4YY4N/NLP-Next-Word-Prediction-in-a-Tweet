# Predicting the Next Word in a Tweet

> Comparing six language models — from simple n-grams to a fine-tuned BERT — on an emotion tweet corpus, in a single Colab notebook with an interactive Streamlit demo.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM%2FRNN%2FFFNN-ee4c2c)
![Transformers](https://img.shields.io/badge/HuggingFace-DistilBERT-yellow)
![Colab](https://img.shields.io/badge/Run%20on-Colab-orange)

A Natural Language Processing project that builds a family of language models **from scratch** and compares them fairly on the same data. Every model answers the same question — *how likely is the next word?* — and they differ only in how much context they use and how they estimate it.

---

## Overview

The project moves step by step from classical, count-based models to a modern pre-trained transformer:

1. **Statistical models** (pure Python, no ML libraries): a full-history **chain rule** model and **n-gram** models (bigram, trigram, 4-gram) with **add-k smoothing** and **linear interpolation**.
2. **Neural models** (PyTorch): a feed-forward network (**FFNN**), a simple **RNN**, and an **LSTM**.
3. **Transformer**: **DistilBERT**, evaluated zero-shot and after masked-language-model fine-tuning.

All models share **one vocabulary, one data split, and one evaluation harness**, so the comparison is fair.

## Dataset

[**dair-ai/emotion**](https://huggingface.co/datasets/dair-ai/emotion) (`unsplit` config) — English tweets labelled with six emotions (sadness, joy, love, anger, fear, surprise). We sample **30,000** messages (seed 42) and train the language models on the tweet **text** (the labels are used only for the optional BERT classifier). Licence: for educational and research use.

## Results

All models evaluated on the same test set; next-word accuracy uses one matched last-word test set so every model is directly comparable.

| Model | Context | Params | Test perplexity | Top-1 | Top-5 |
|---|---|---|---|---|---|
| Chain rule | all words | — | ∞ (99.3% zeros) | 0.8% | 0.9% |
| Trigram + interpolation | 2 words | — | 127.2 | 6.7% | 15.0% |
| FFNN | 3-word window | 3.69M | 103.6 | 5.5% | 14.4% |
| RNN | whole sentence | 3.69M | 88.6 | 7.2% | 17.4% |
| LSTM | whole sentence | 4.51M | **82.1** | 7.6% | 18.2% |
| BERT (zero-shot) | both sides | 66.99M | n/a | 8.4% | 27.5% |
| **BERT (fine-tuned)** | both sides | 66.99M | n/a | **25.7%** | **46.3%** |

**Takeaways:** the unsmoothed chain rule collapses under data sparsity; smoothing makes count models usable; the **LSTM is the best lightweight model**; and **fine-tuned BERT is the most accurate overall**.

## Repository structure

```
NLP_CCP_emotion_FULL.ipynb   # main notebook — run top to bottom (Block 1 + Block 2)
preprocess.py                # cleaning, tokenizing, vocab, splits  (written by the notebook)
statistical_lm.py            # chain rule, n-grams, smoothing       (written by the notebook)
neural_models.py             # FFNN / RNN / LSTM + shared interface  (written by the notebook)
app.py                       # Streamlit demo (loads saved models, no retraining)
requirements.txt             # dependencies
report/                      # project report
slides/                      # viva presentation
models/                      # trained models saved by the notebook (generated)
```

## Getting started

### Run the notebook (recommended)
Open `NLP_CCP_emotion_FULL.ipynb` in Google Colab, choose a **GPU** runtime, and **Run all**. It writes the three modules to disk, trains every model, prints the comparison table, and saves trained models to `models/`.

### Run locally
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m nltk.downloader punkt punkt_tab wordnet
```

### Launch the interactive demo
After the notebook has created `models/`:
```bash
streamlit run app.py
```
Type a phrase to see each model's top-5 next-word predictions side by side, and use the temperature slider for live text generation.

## Report & presentation

- **Report:** an 8-page write-up covering the dataset, preprocessing, every model, the hand-calculation checkpoint, all experiments, ethics and reproducibility.
- **Slides:** a 9-slide deck for a 10-minute viva, with speaker notes.

## Tech stack

Python · PyTorch · Hugging Face Transformers & Datasets · NLTK · pandas · Matplotlib · Streamlit

## Author

**Muhammad Dayyan Munir** — Bs-AI, Bahria University, Islamabad.

## Acknowledgements

Dataset by Saravia et al. (2018), *CARER: Contextualized Affect Representations for Emotion Recognition*. DistilBERT by Sanh et al. (2019). Built as a Complex Computing assignment for an NLP course.
