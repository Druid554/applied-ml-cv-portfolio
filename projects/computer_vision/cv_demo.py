"""Generate a reproducible visual summary of core computer-vision techniques."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


RANDOM_SEED = 42


def make_colour_scene(height: int = 280, width: int = 420) -> np.ndarray:
    rng = np.random.default_rng(RANDOM_SEED)
    image = np.full((height, width, 3), (28, 38, 48), dtype=np.uint8)
    cv2.rectangle(image, (25, 35), (170, 230), (220, 90, 55), -1)
    cv2.circle(image, (285, 90), 62, (50, 190, 235), -1)
    cv2.circle(image, (315, 205), 52, (80, 205, 95), -1)
    noise = rng.normal(0, 9, image.shape).astype(np.int16)
    return np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def make_touching_objects(height: int = 280, width: int = 420) -> np.ndarray:
    image = np.zeros((height, width), dtype=np.uint8)
    for centre, radius in [((90, 140), 68), ((210, 140), 68), ((330, 140), 68)]:
        cv2.circle(image, centre, radius, 220, -1)
    image = cv2.GaussianBlur(image, (7, 7), 0)
    return image


def enhance_and_detect(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    equalised = cv2.equalizeHist(gray)
    sobel_x = cv2.Sobel(equalised, cv2.CV_32F, 1, 0, ksize=3)
    sobel = cv2.convertScaleAbs(sobel_x)
    canny = cv2.Canny(equalised, 70, 150)
    return equalised, sobel, canny


def kmeans_segment(image: np.ndarray, clusters: int = 4) -> np.ndarray:
    pixels = image.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 0.2)
    cv2.setRNGSeed(RANDOM_SEED)
    _compactness, labels, centres = cv2.kmeans(
        pixels,
        clusters,
        None,
        criteria,
        8,
        cv2.KMEANS_PP_CENTERS,
    )
    quantised = centres.astype(np.uint8)[labels.flatten()]
    return quantised.reshape(image.shape)


def watershed_separate(gray: np.ndarray) -> tuple[np.ndarray, int]:
    colour = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    _threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = np.ones((3, 3), np.uint8)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)
    sure_background = cv2.dilate(opened, kernel, iterations=3)
    distance = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
    _threshold, sure_foreground = cv2.threshold(distance, 0.52 * distance.max(), 255, 0)
    sure_foreground = sure_foreground.astype(np.uint8)
    unknown = cv2.subtract(sure_background, sure_foreground)
    count, markers = cv2.connectedComponents(sure_foreground)
    markers = markers + 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(colour, markers)
    outlined = colour.copy()
    outlined[markers == -1] = (0, 0, 255)
    return outlined, max(0, count - 1)


def build_demo(output_path: Path) -> Path:
    colour_scene = make_colour_scene()
    gray_scene = cv2.cvtColor(colour_scene, cv2.COLOR_BGR2GRAY)
    equalised, sobel, canny = enhance_and_detect(gray_scene)
    segmented = kmeans_segment(colour_scene)
    touching = make_touching_objects()
    watershed, object_count = watershed_separate(touching)

    panels = [
        (cv2.cvtColor(colour_scene, cv2.COLOR_BGR2RGB), "Generated colour scene", None),
        (gray_scene, "Grayscale", "gray"),
        (equalised, "Histogram equalisation", "gray"),
        (sobel, "Sobel x-gradient", "gray"),
        (canny, "Canny edges", "gray"),
        (cv2.cvtColor(segmented, cv2.COLOR_BGR2RGB), "K-means colour segmentation", None),
        (touching, "Touching objects", "gray"),
        (cv2.cvtColor(watershed, cv2.COLOR_BGR2RGB), f"Watershed boundaries ({object_count} markers)", None),
    ]

    figure, axes = plt.subplots(2, 4, figsize=(15, 7.5), constrained_layout=True)
    for axis, (image, title, colour_map) in zip(axes.ravel(), panels):
        axis.imshow(image, cmap=colour_map)
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    figure.suptitle("Applied Computer Vision Techniques", fontsize=16, fontweight="bold")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("assets/vision-demo.png"))
    return parser.parse_args()


if __name__ == "__main__":
    print(build_demo(parse_args().output))
