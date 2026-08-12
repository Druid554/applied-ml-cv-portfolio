# Applied Machine Learning & Computer Vision Portfolio

This repository presents three compact, reproducible projects developed from hands-on university work. The implementations have been cleaned for public review: personal data and cached notebook outputs are excluded, train/test leakage is removed, and each project has a focused entry point.

## Projects

| Project | What it demonstrates | Core technologies |
| --- | --- | --- |
| [Resume Classification & Job Matching](projects/resume_matching/) | Multi-class text classification, leakage-safe model selection, and similarity-based ranking | Python, TF-IDF, XGBoost, scikit-learn |
| [IMDB Sentiment Classification](projects/imdb_sentiment/) | End-to-end neural NLP with a dedicated validation split and one-time test evaluation | TensorFlow, TensorFlow Datasets, Bidirectional LSTM |
| [Computer Vision Techniques](projects/computer_vision/) | Reproducible image enhancement, edge detection, colour segmentation, and watershed separation | OpenCV, NumPy, Matplotlib |

## Computer Vision Preview

![Comparison of histogram equalisation, edge detection, K-means segmentation, and watershed separation](assets/vision-demo.png)

## Capability Map

- **Machine learning:** stratified data splitting, cross-validated hyperparameter search, multi-class evaluation, confusion-aware reporting
- **Natural language processing:** text normalisation, TF-IDF, embeddings, Bidirectional LSTM networks, cosine-similarity ranking
- **Computer vision:** histogram equalisation, Sobel/Canny edges, K-means colour segmentation, morphology, distance transforms, watershed segmentation
- **Engineering practice:** command-line interfaces, deterministic seeds, privacy-safe outputs, modular project structure, automated syntax and vision smoke checks

## Repository Scope

The projects are kept together because they are complementary, compact demonstrations of applied AI skills. Group-owned Transformer, BERT, and brain-MRI source code is not published here; collaborative work is described separately in the CV without claiming individual ownership of a teammate's code.

## Quick Start

Each project has its own requirements and instructions:

```bash
# Reproducible computer-vision demo
python -m venv .venv
source .venv/bin/activate
pip install -r projects/computer_vision/requirements.txt
python projects/computer_vision/cv_demo.py --output assets/vision-demo.png

# Privacy-safe resume pipeline smoke run using synthetic data
pip install -r projects/resume_matching/requirements.txt
python projects/resume_matching/resume_matching.py \
  --data projects/resume_matching/data/sample_resumes.csv \
  --job-description projects/resume_matching/example_job_description.txt \
  --search-iterations 2
```

The IMDB project downloads its dataset through TensorFlow Datasets. See its project README before running the training job.

## Data and Privacy

- The resume project supports the CC0 [Resume Dataset by Snehaan Bhawal](https://www.kaggle.com/datasets/snehaanbhawal/resume-dataset), but the original resumes are not redistributed here.
- The sentiment project uses the [IMDB Reviews dataset in TensorFlow Datasets](https://www.tensorflow.org/datasets/catalog/imdb_reviews).
- Ranking output contains row identifiers, categories, and similarity scores only; it does not print names or resume excerpts.
- Generated models, raw datasets, credentials, and local caches are ignored by Git.

## Validation

The repository includes automated syntax checks and an executable computer-vision smoke test. Deep-learning training is intentionally run on demand because it downloads the IMDB dataset and may benefit from GPU acceleration.

## License

Code in this repository is released under the MIT License. Referenced datasets retain their original terms.
