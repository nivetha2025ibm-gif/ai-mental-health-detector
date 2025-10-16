# mental_health_detector.py
"""
AI-powered mental health issues detection (text-based).
- Baseline: TF-IDF + LogisticRegression
- Optional: Transformer (BERT) fine-tuning inference example
Usage:
    1. Prepare a CSV with columns: 'text' and 'label'
       - label should be integer or string class (e.g., 'no_issue', 'depression', 'anxiety')
    2. Run training: python mental_health_detector.py train path/to/data.csv
    3. Predict: import functions or run CLI
"""

import sys
import os
import argparse
import pandas as pd
import numpy as np
import joblib
from typing import List, Union, Dict

# sklearn stack
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, accuracy_score
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_class_weight

# text cleaning
import re
import html
import unicodedata

# Optional: transformers (install with: pip install transformers datasets accelerate)
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments
    import torch
    TRANSFORMERS_AVAILABLE = True
except Exception:
    TRANSFORMERS_AVAILABLE = False

# -------------------------------
# Utility & preprocessing
# -------------------------------
def clean_text(text: str) -> str:
    """Basic text cleaning; keep minimal to avoid losing signals."""
    if not isinstance(text, str):
        return ""
    t = html.unescape(text)
    t = unicodedata.normalize("NFKC", t)
    t = t.lower()
    t = re.sub(r"http\S+", " ", t)          # remove urls
    t = re.sub(r"@\w+", " ", t)             # remove mentions
    t = re.sub(r"[^0-9a-z\s\.\,\?\!']", " ", t)  # keep punctuation that may carry sentiment
    t = re.sub(r"\s+", " ", t).strip()
    return t

# -------------------------------
# Baseline TF-IDF + LR pipeline
# -------------------------------
def build_baseline_pipeline(random_seed: int = 42) -> Pipeline:
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=20000, ngram_range=(1,2), min_df=3)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", solver="saga", random_state=random_seed))
    ])
    return pipeline

def train_baseline(csv_path: str, model_out: str = "mh_baseline.joblib", test_size: float = 0.2, random_seed: int = 42):
    df = pd.read_csv(csv_path)
    if "text" not in df.columns or "label" not in df.columns:
        raise ValueError("CSV must contain 'text' and 'label' columns.")
    df["text_clean"] = df["text"].astype(str).apply(clean_text)
    le = LabelEncoder()
    y = le.fit_transform(df["label"].astype(str))
    X = df["text_clean"].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=test_size, random_state=random_seed)

    # compute class weights (in case class_weight='balanced' isn't enough)
    classes = np.unique(y_train)
    class_weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weight_dict = {cls: w for cls,w in zip(classes, class_weights)}
    print("Class weight dict:", class_weight_dict)

    pipeline = build_baseline_pipeline(random_seed=random_seed)

    # quick gridsearch (small)
    param_grid = {
        "tfidf__max_features": [10000, 20000],
        "tfidf__ngram_range": [(1,1), (1,2)],
        "clf__C": [0.5, 1.0, 2.0]
    }
    gs = GridSearchCV(pipeline, param_grid, cv=3, scoring="f1_macro", verbose=1, n_jobs=-1)
    gs.fit(X_train, y_train)

    print("Best params:", gs.best_params_)
    best_model = gs.best_estimator_

    # Evaluate
    y_pred = best_model.predict(X_test)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred, target_names=le.classes_))

    # Save model + label encoder
    joblib.dump({"model": best_model, "label_encoder": le}, model_out)
    print(f"Saved baseline model to {model_out}")
    return model_out

# -------------------------------
# Prediction helper
# -------------------------------
def load_model(model_path: str = "mh_baseline.joblib"):
    obj = joblib.load(model_path)
    model = obj["model"]
    label_encoder = obj["label_encoder"]
    return model, label_encoder

def predict_texts(texts: Union[str, List[str]], model_path: str = "mh_baseline.joblib") -> List[Dict]:
    if isinstance(texts, str):
        texts = [texts]
    model, le = load_model(model_path)
    clean_texts = [clean_text(t) for t in texts]
    preds = model.predict_proba(clean_texts) if hasattr(model, "predict_proba") else None
    pred_labels = model.predict(clean_texts)
    decoded = le.inverse_transform(pred_labels)
    results = []
    for i, t in enumerate(texts):
        r = {"text": t, "pred_label": decoded[i]}
        if preds is not None:
            proba = preds[i].max()
            r["confidence"] = float(proba)
        results.append(r)
    return results

# -------------------------------
# Optional: Simple Transformer inference example
# -------------------------------
def load_transformer_model(model_name_or_path: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device: str = None):
    """
    NOTE: This function assumes you have a sequence classification model.
    If you want to fine-tune a BERT model for classification, use Hugging Face Trainer
    (that requires more code & compute). Here we show a minimal inference path.
    """
    if not TRANSFORMERS_AVAILABLE:
        raise RuntimeError("transformers library not installed. pip install transformers")
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
    model.to(device)
    return tokenizer, model, device

def predict_transformer(texts: Union[str, List[str]], tokenizer, model, device="cpu", label_map: Dict[int,str]=None):
    if isinstance(texts, str):
        texts = [texts]
    enc = tokenizer(texts, truncation=True, padding=True, return_tensors="pt")
    enc = {k:v.to(device) for k,v in enc.items()}
    model.eval()
    with torch.no_grad():
        out = model(**enc)
        logits = out.logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        preds = probs.argmax(axis=1)
    results = []
    for i, t in enumerate(texts):
        label = label_map[preds[i]] if label_map else int(preds[i])
        results.append({"text": t, "pred_label": label, "confidence": float(probs[i].max())})
    return results

# -------------------------------
# CLI entrypoint
# -------------------------------
def main():
    parser = argparse.ArgumentParser(description="Mental health issues detection - baseline trainer & predictor")
    sub = parser.add_subparsers(dest="cmd", help="commands")

    p_train = sub.add_parser("train", help="Train baseline model")
    p_train.add_argument("csv", type=str, help="Path to CSV with 'text' and 'label'")
    p_train.add_argument("--out", type=str, default="mh_baseline.joblib", help="Output model path")

    p_predict = sub.add_parser("predict", help="Predict single text with saved model")
    p_predict.add_argument("--model", type=str, default="mh_baseline.joblib", help="Saved model path")
    p_predict.add_argument("--text", type=str, required=True, help="Text to predict")

    args = parser.parse_args()

    if args.cmd == "train":
        train_baseline(args.csv, model_out=args.out)
    elif args.cmd == "predict":
        res = predict_texts(args.text, model_path=args.model)
        print(res)
    else:
        parser.print_help()

if __name__ == "__main__":
    main()
