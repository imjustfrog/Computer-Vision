import argparse
import math
from pathlib import Path

import cv2
import numpy as np


CASCADE_DIR = Path("assets") / "cascades"

EMOTIONS = {
    "happy": "Happy",
    "neutral": "Neutral",
    "surprise": "Surprise",
    "sad": "Sad",
    "angry": "Angry",
    "fear": "Fear",
    "disgust": "Disgust",
}


def read_image(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Cannot open image: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    extension = path.suffix or ".jpg"
    ok, encoded = cv2.imencode(extension, image)
    if not ok:
        raise ValueError(f"Cannot save image: {path}")
    encoded.tofile(str(path))


def load_cascade(filename: str) -> cv2.CascadeClassifier:
    path = CASCADE_DIR / filename
    cascade = cv2.CascadeClassifier(str(path))
    if cascade.empty():
        raise FileNotFoundError(f"OpenCV cascade file was not found: {path}")
    return cascade


def softmax(scores: dict[str, float]) -> dict[str, float]:
    max_score = max(scores.values())
    exp_scores = {key: math.exp(value - max_score) for key, value in scores.items()}
    total = sum(exp_scores.values())
    return {key: value / total for key, value in exp_scores.items()}


def crop_face(gray: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int], int]:
    face_cascade = load_cascade("haarcascade_frontalface_default.xml")
    equalized = cv2.equalizeHist(gray)
    faces = face_cascade.detectMultiScale(equalized, scaleFactor=1.05, minNeighbors=3, minSize=(35, 35))

    if len(faces) == 0:
        height, width = gray.shape
        return gray, (0, 0, width, height), 0

    x, y, w, h = max(faces, key=lambda box: box[2] * box[3])
    return gray[y : y + h, x : x + w], (x, y, w, h), int(len(faces))


def extract_features(face_gray: np.ndarray) -> dict[str, float]:
    smile_cascade = load_cascade("haarcascade_smile.xml")
    eye_cascade = load_cascade("haarcascade_eye.xml")

    height, width = face_gray.shape
    face_equalized = cv2.equalizeHist(face_gray)
    lower_face = face_equalized[height // 2 :, :]
    center_mouth = face_equalized[int(height * 0.55) :, int(width * 0.2) : int(width * 0.8)]

    smiles = smile_cascade.detectMultiScale(
        lower_face,
        scaleFactor=1.7,
        minNeighbors=14,
        minSize=(20, 20),
    )
    eyes = eye_cascade.detectMultiScale(
        face_equalized[: int(height * 0.65), :],
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(12, 12),
    )

    brightness = float(np.mean(face_equalized) / 255.0)
    contrast = min(float(np.std(face_equalized) / 80.0), 1.0)
    dark_threshold = max(15.0, float(np.mean(center_mouth) - np.std(center_mouth) * 0.7))
    mouth_dark = float(np.mean(center_mouth < dark_threshold))

    return {
        "smile": min(len(smiles) / 2.0, 1.0),
        "eyes": min(len(eyes) / 2.0, 1.0),
        "brightness": brightness,
        "contrast": contrast,
        "mouth_dark": min(mouth_dark * 3.0, 1.0),
    }


def classify_emotion(features: dict[str, float]) -> tuple[str, dict[str, float]]:
    smile = features["smile"]
    eyes = features["eyes"]
    brightness = features["brightness"]
    contrast = features["contrast"]
    mouth_dark = features["mouth_dark"]
    darkness = 1.0 - brightness

    scores = {
        "happy": 0.25 + 1.35 * smile + 0.20 * brightness,
        "neutral": 0.85 - 0.55 * smile - 0.35 * mouth_dark - 0.15 * contrast,
        "surprise": 0.20 + 0.75 * mouth_dark + 0.30 * eyes - 0.25 * smile,
        "sad": 0.25 + 0.35 * darkness + 0.15 * mouth_dark - 0.20 * smile,
        "angry": 0.20 + 0.45 * contrast + 0.15 * eyes - 0.20 * brightness - 0.20 * smile,
        "fear": 0.15 + 0.40 * mouth_dark + 0.30 * contrast + 0.15 * eyes - 0.15 * smile,
        "disgust": 0.15 + 0.30 * contrast + 0.20 * mouth_dark + 0.10 * darkness - 0.20 * smile,
    }

    probabilities = softmax(scores)
    best_key = max(probabilities, key=probabilities.get)
    return best_key, probabilities


def draw_result(
    image: np.ndarray,
    face_box: tuple[int, int, int, int],
    emotion_key: str,
    probabilities: dict[str, float],
    faces_found: int,
) -> np.ndarray:
    result = image.copy()
    x, y, w, h = face_box
    label = EMOTIONS[emotion_key]
    confidence = probabilities[emotion_key] * 100
    color = (0, 180, 0) if faces_found > 0 else (0, 140, 255)
    text = f"{label}: {confidence:.1f}%"

    cv2.rectangle(result, (x, y), (x + w, y + h), color, 3)

    text_size, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    text_x = max(10, x)
    text_y = max(35, y - 12)
    box_w, box_h = text_size
    cv2.rectangle(result, (text_x - 6, text_y - box_h - 8), (text_x + box_w + 8, text_y + 8), (20, 20, 20), -1)
    cv2.putText(result, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    return result


def detect_emotion(image_path: Path, output_path: Path) -> dict:
    image = read_image(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_gray, face_box, faces_found = crop_face(gray)
    features = extract_features(face_gray)
    emotion_key, probabilities = classify_emotion(features)
    result_image = draw_result(image, face_box, emotion_key, probabilities, faces_found)
    save_image(output_path, result_image)

    return {
        "emotion": EMOTIONS[emotion_key],
        "confidence": probabilities[emotion_key],
        "faces_found": faces_found,
        "probabilities": {EMOTIONS[key]: value for key, value in probabilities.items()},
        "output": str(output_path),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple face emotion detector")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--output", default="reports/result.jpg", help="Path to output image")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = detect_emotion(Path(args.image), Path(args.output))

    print(f"Faces found: {result['faces_found']}")
    print(f"Emotion: {result['emotion']}")
    print(f"Confidence: {result['confidence'] * 100:.1f}%")
    print("Probabilities:")
    for emotion, probability in sorted(result["probabilities"].items(), key=lambda item: item[1], reverse=True):
        print(f"  {emotion}: {probability * 100:.1f}%")
    print(f"Result saved: {result['output']}")
