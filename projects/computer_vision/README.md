# Computer Vision Techniques

This project turns a set of image-processing exercises into one deterministic OpenCV demonstration. It uses generated scenes, so no private images or external downloads are needed.

## Techniques

- grayscale histogram equalisation
- Sobel gradients and Canny edges
- K-means colour segmentation
- binary morphology and distance transforms
- marker-based watershed separation

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python cv_demo.py --output ../../assets/vision-demo.png
python -m unittest discover -s tests -v
```

The output is a labelled comparison image suitable for quick visual inspection.
