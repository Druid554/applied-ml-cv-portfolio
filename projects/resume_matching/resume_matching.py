"""Leakage-safe resume classification and privacy-conscious job matching."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


RANDOM_STATE = 42


def normalise_text(value: object) -> str:
    """Normalise resume text without retaining obvious contact details."""
    text = "" if value is None else str(value)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\b[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}\b", " EMAIL ", text)
    text = re.sub(r"(?:\+?\d[\d\s().-]{7,}\d)", " PHONE ", text)
    text = re.sub(r"[^A-Za-z0-9+#.\s-]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def load_dataset(path: Path, text_column: str, label_column: str):
    import pandas as pd

    frame = pd.read_csv(path)
    missing = {text_column, label_column} - set(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

    frame = frame[[text_column, label_column]].dropna().copy()
    frame[text_column] = frame[text_column].map(normalise_text)
    frame = frame[frame[text_column].str.len() > 0]
    frame = frame.drop_duplicates(subset=[text_column, label_column]).reset_index(drop=True)

    class_counts = frame[label_column].value_counts()
    if len(class_counts) < 2 or class_counts.min() < 3:
        raise ValueError("The dataset needs at least two classes and three rows per class.")
    return frame


def build_search(*, num_classes: int, iterations: int, device: str):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
    from sklearn.pipeline import Pipeline
    from xgboost import XGBClassifier

    classifier = XGBClassifier(
        objective="multi:softprob",
        num_class=num_classes,
        eval_metric="mlogloss",
        tree_method="hist",
        device=device,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    pipeline = Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    preprocessor=None,
                    lowercase=False,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=10_000,
                    sublinear_tf=True,
                    norm="l2",
                ),
            ),
            ("classifier", classifier),
        ]
    )
    parameters = {
        "classifier__n_estimators": [150, 250, 350],
        "classifier__max_depth": [4, 6, 8, 10],
        "classifier__learning_rate": [0.03, 0.06, 0.1, 0.2],
        "classifier__subsample": [0.75, 0.9, 1.0],
        "classifier__colsample_bytree": [0.75, 0.9, 1.0],
        "classifier__gamma": [0.0, 0.05, 0.15],
    }
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    return RandomizedSearchCV(
        pipeline,
        param_distributions=parameters,
        n_iter=max(1, iterations),
        scoring="f1_weighted",
        cv=folds,
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
        refit=True,
    )


def rank_resumes(model, texts, categories, job_description: str, top_k: int):
    import numpy as np
    from sklearn.metrics.pairwise import cosine_similarity

    vectoriser = model.named_steps["tfidf"]
    resume_vectors = vectoriser.transform(texts)
    job_vector = vectoriser.transform([normalise_text(job_description)])
    scores = cosine_similarity(job_vector, resume_vectors).ravel()
    top_indices = np.argsort(scores)[-top_k:][::-1]
    return [
        {
            "row": int(index),
            "category": str(categories.iloc[index]),
            "similarity": round(float(scores[index]), 4),
        }
        for index in top_indices
    ]


def run(args: argparse.Namespace) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, classification_report, f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import LabelEncoder

    frame = load_dataset(args.data, args.text_column, args.label_column)
    encoder = LabelEncoder()
    encoded_labels = encoder.fit_transform(frame[args.label_column])

    train_text, test_text, train_labels, test_labels = train_test_split(
        frame[args.text_column],
        encoded_labels,
        test_size=args.test_size,
        random_state=RANDOM_STATE,
        stratify=encoded_labels,
    )
    search = build_search(
        num_classes=len(encoder.classes_),
        iterations=args.search_iterations,
        device=args.device,
    )
    search.fit(train_text, train_labels)
    predictions = search.predict(test_text)

    metrics: dict[str, Any] = {
        "rows": int(len(frame)),
        "classes": int(len(encoder.classes_)),
        "test_rows": int(len(test_text)),
        "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
        "weighted_f1": round(float(f1_score(test_labels, predictions, average="weighted")), 4),
        "best_parameters": search.best_params_,
        "classification_report": classification_report(
            test_labels,
            predictions,
            labels=list(range(len(encoder.classes_))),
            target_names=list(encoder.classes_),
            zero_division=0,
            output_dict=True,
        ),
    }

    if args.job_description:
        description = args.job_description.read_text(encoding="utf-8")
        metrics["top_matches"] = rank_resumes(
            search.best_estimator_,
            frame[args.text_column],
            frame[args.label_column],
            description,
            min(args.top_k, len(frame)),
        )
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="CSV containing resume text and categories")
    parser.add_argument("--text-column", default="Resume_str")
    parser.add_argument("--label-column", default="Category")
    parser.add_argument("--job-description", type=Path)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--search-iterations", type=int, default=10)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output", type=Path, help="Optional JSON metrics path")
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    results = run(arguments)
    serialised = json.dumps(results, indent=2, ensure_ascii=False)
    print(serialised)
    if arguments.output:
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(serialised + "\n", encoding="utf-8")
