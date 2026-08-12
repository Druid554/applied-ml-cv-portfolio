# IMDB Sentiment Classification with a Bidirectional LSTM

This project trains a binary sentiment classifier over the IMDB Reviews dataset. It demonstrates a modern TensorFlow text pipeline and correct separation between training, validation, and final test evaluation.

## Model

- `TextVectorization` adapted on training text only
- 128-dimensional trainable embedding
- two Bidirectional LSTM layers
- dense classification head with dropout
- early stopping with best-weight restoration

The official training split is divided into 80% training and 20% validation. The official test split is evaluated once after training, so test feedback cannot influence epoch selection.

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python train_bilstm.py --epochs 5 --output-dir outputs
```

For a short environment check:

```bash
python train_bilstm.py --epochs 1 --quick-batches 8 --output-dir outputs/quick
```

The script writes training history, final test metrics, and a Keras model to the selected output directory.

## Dataset

[TensorFlow Datasets: IMDB Reviews](https://www.tensorflow.org/datasets/catalog/imdb_reviews) provides 25,000 labelled training reviews and 25,000 labelled test reviews for binary sentiment classification.
