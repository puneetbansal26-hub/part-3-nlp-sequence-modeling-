# Part 3 - NLP and Sequence Modeling Mini Project

## Problem Statement
This project focuses on building an NLP pipeline for customer support sentiment classification. The goal is to understand how text data is preprocessed, vectorized, and modeled using both traditional machine learning techniques and sequence-based deep learning concepts.

---

## Dataset Overview
The dataset contains customer support messages labeled into:
- Positive
- Neutral
- Negative

### Key Columns
- `customer_message`
- `sentiment_label`
- `channel`
- `word_count`
- `urgent_flag`

---

## Task 1 - Dataset Understanding
The dataset was analyzed to identify:
- Number of records
- Target classes
- Average text length
- Class distribution
- Sample messages

---

## Task 2 - Text Preprocessing
The following preprocessing steps were applied:
1. Lowercasing
2. Removing punctuation and special symbols
3. Tokenization
4. Stopword removal
5. Sequence padding for deep learning models

---

## Task 3 - Text Vectorization
Text cannot be directly processed by machine learning models, so it must be converted into numerical vectors.

Techniques used:
- Bag of Words (BoW)
- TF-IDF
- Tokenizer-based sequences

TF-IDF was selected for the baseline model because it captures the importance of meaningful words while reducing the effect of common words.

---

## Task 4 - Baseline Model
### Model Used
Logistic Regression + TF-IDF

### Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1-score

### Final Results

| Model | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes + BoW | 0.90 | 0.89 |
| Logistic Regression + TF-IDF | 0.93 | 0.92 |
| MLP Dense NN + TF-IDF | 0.94 | 0.93 |

---

## Task 5 - Sequence Model (LSTM Architecture)

Architecture Flow:
Input Sequence → Embedding Layer → LSTM Layer → Dense Layer → Softmax Output

### Components
- Embedding Layer: Converts tokens into dense vectors
- LSTM Layer: Learns sequential dependencies
- Dense Layer: Produces final sentiment prediction

### Loss Function
categorical_crossentropy

### Evaluation Metric
Accuracy and Macro F1-score

---

## Task 6 - Attention and Transformer Reflection

### Why RNNs Struggle
Traditional RNNs suffer from vanishing gradients, making it difficult to retain long-term information.

### How LSTMs Help
LSTMs use memory cells and gating mechanisms to preserve important information over longer sequences.

### What Attention Solves
Attention allows models to focus on the most relevant words in a sentence instead of treating all words equally.

### Why Transformers Matter
Transformers process text in parallel using self-attention mechanisms and form the foundation of modern NLP systems such as GPT and BERT.

---

## Repository Structure

part-3-nlp-sequence-modeling/
│
├── README.md
├── notebook.ipynb
├── requirements.txt
└── results/
    ├── model_evaluation.csv
    └── sample_predictions.txt

---

## How to Run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Open notebook:
```bash
jupyter notebook
```

3. Run all notebook cells.
