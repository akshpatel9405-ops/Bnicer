# bNicer — Cyberbullying Detection

bNicer is an educational machine-learning project that analyzes written comments for patterns associated with cyberbullying. It uses a trained text classifier and provides tools for individual comments, CSV files, and text extracted from screenshots.

## Features

- **Comment detection:** Classifies text into categories the model was trained to recognize.
- **Bulk CSV analysis:** Upload a CSV containing a `tweet_text` column to analyze multiple comments and download the results.
- **Screenshot analysis:** Extract text from uploaded images with Tesseract OCR, then analyze the extracted comments.
- **Sentiment analysis:** Provides an additional sentiment estimate where available.
- **Comment rewriter:** Offers rule-based alternatives for some hostile or insulting phrases.
- **Model evaluation:** Reports classification metrics using a separate labeled dataset.

## Technology

- Python
- Streamlit
- scikit-learn and TF-IDF
- Pandas and Joblib
- VADER Sentiment
- Tesseract OCR and pytesseract

## Project files

```text
project-1/
├── app.py/
│   ├── aa.py                 # Streamlit application
│   ├── comment_rewriter.py   # Rule-based comment rewriter
│   └── test_rewriter.py      # Rewriter examples
├── dataset/                  # Training and evaluation CSV files
├── models/
│   ├── bullying_model.pkl    # Trained classifier
│   └── vectorizer.pkl        # Saved text vectorizer
├── train_model.py/
│   └── code.py               # Model training script
├── evaluate.py               # Independent model evaluation
└── README.md