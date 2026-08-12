# Resume Classification & Job Matching

This project combines multi-class resume classification with a lightweight job-to-resume ranking workflow. It is a public, privacy-safe rewrite of an earlier experiment over 2,400+ resumes and 24 job categories.

## Pipeline

1. Remove duplicate text/category pairs.
2. Normalise URLs, email addresses, phone-like strings, punctuation, and whitespace.
3. Create a stratified train/test split before fitting text features.
4. Fit TF-IDF and XGBoost together inside a scikit-learn `Pipeline`.
5. Tune model parameters with stratified cross-validation on the training partition only.
6. Report test accuracy, weighted F1, per-class metrics, and a confusion matrix.
7. Rank resumes against a job description using the fitted TF-IDF space and cosine similarity.

Keeping TF-IDF inside the pipeline prevents vocabulary and document-frequency information from leaking from the test partition into training.

## Dataset

The script expects columns named `Resume_str` and `Category`, matching the CC0 [Resume Dataset by Snehaan Bhawal](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset). The original resumes are not included because they can contain personal information.

`data/sample_resumes.csv` contains synthetic text for a quick pipeline check. Its metrics are not a benchmark.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python resume_matching.py \
  --data data/sample_resumes.csv \
  --job-description example_job_description.txt \
  --search-iterations 2
```

For a representative experiment, point `--data` to the downloaded `Resume.csv` file and increase `--search-iterations`.

## Privacy Behaviour

The ranking output shows only source row, category, and similarity score. It never prints names, contact details, or resume excerpts.
