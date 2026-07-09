"""실사 데모 영상 생성 — YOLO 공식 샘플 이미지(거리·사람)를 1인칭 시점처럼 패닝한다."""
import pathlib
import sys
import urllib.request

import cv2
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEMO = ROOT / "demo"
ASSETS = "https://raw.githubusercontent.com/ultralytics/assets/main/im"

W, H, FPS = 640, 480, 30


def fetch(name: str) -> np.ndarray:
    path = DEMO / name
    if not path.exists():
        urllib.request.urlretrieve(f"{ASSETS}/{name}", path)
    return cv2.imread(str(path))


def pan_over(writer, img: np.ndarray, seconds: float, rng) -> None:
    """이미지를 POV 크기로 확대해 좌→우로 천천히 훑는다 (손떨림 포함)."""
    scale = max(W * 1.6 / img.shape[1], H * 1.2 / img.shape[0])
    big = cv2.resize(img, (int(img.shape[1] * scale), int(img.shape[0] * scale)))
    max_x = big.shape[1] - W
    max_y = big.shape[0] - H
    frames = int(FPS * seconds)
    for i in range(frames):
        t = i / max(frames - 1, 1)
        x = int(max_x * t) + int(rng.normal(0, 2))
        y = int(max_y * 0.4) + int(rng.normal(0, 2))
        x = int(np.clip(x, 0, max_x))
        y = int(np.clip(y, 0, max_y))
        writer.write(big[y:y + H, x:x + W])


def main() -> None:
    DEMO.mkdir(exist_ok=True)
    images = [fetch("bus.jpg"), fetch("zidane.jpg")]
    writer = cv2.VideoWriter(str(DEMO / "pov.mp4"),
                             cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rng = np.random.default_rng(2)
    for img in images:
        pan_over(writer, img, seconds=6, rng=rng)
    writer.release()
    print(f"생성 완료: demo/pov.mp4 ({len(images)}장면, 12초)")


if __name__ == "__main__":
    sys.exit(main())
