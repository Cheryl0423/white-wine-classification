# White Wine Quality Classification App

A Streamlit app that trains and evaluates three classifiers (Random Forest, SVM, Decision Tree) on the white wine quality dataset, reporting accuracy, weighted precision, and weighted F1. A toggle shows the raw dataset.

## Setup
1) Install dependencies:
```bash
pip install -r requirements.txt
```
2) Ensure `winequality-white.csv` (semicolon-separated) is in the same directory as the app.

## Run
```bash
streamlit run white_wine_classification.py
```

## Usage
- Select a classifier in the sidebar: Random Forest, SVM, or Decision Tree.
- Metrics displayed: accuracy, weighted precision (`zero_division=0`), and weighted F1.
- Enable “Show Raw Dataset” to inspect the full dataset.

## Implementation Notes
- Data split: `train_test_split(test_size=0.2, random_state=42)`.
- Features: first 11 columns; target: 12th column (quality score).
- Caching: `st.cache_data` speeds up CSV loading.

## Files
- `white_wine_classification.py` — Streamlit app.
- `winequality-white.csv` — dataset (semicolon-delimited).
- `requirements.txt` — Python dependencies.
