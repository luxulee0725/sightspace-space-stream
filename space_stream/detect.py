"""객체 인식 — YOLOv8n (로컬). 라벨·신뢰도·박스를 반환한다."""
from typing import List, NamedTuple

import numpy as np

KOREAN_LABELS = {
    "person": "사람", "chair": "의자", "couch": "소파", "tv": "화면",
    "laptop": "노트북", "bottle": "병", "cup": "컵", "book": "책",
    "potted plant": "화분", "dining table": "테이블", "bench": "벤치",
    "backpack": "가방", "handbag": "가방", "cell phone": "휴대폰",
    "bus": "버스", "car": "자동차", "bicycle": "자전거", "motorcycle": "오토바이",
    "traffic light": "신호등", "stop sign": "표지판", "dog": "강아지", "cat": "고양이",
    "clock": "시계", "vase": "화병", "refrigerator": "냉장고", "sink": "싱크대",
    "bed": "침대", "toilet": "변기", "door": "문", "stairs": "계단",
    "tie": "넥타이", "umbrella": "우산", "suitcase": "캐리어", "keyboard": "키보드",
    "mouse": "마우스", "remote": "리모컨", "scissors": "가위", "train": "기차",
    "truck": "트럭", "fire hydrant": "소화전", "wine glass": "와인잔", "bowl": "그릇",
}


class Detection(NamedTuple):
    label_en: str
    label_ko: str
    confidence: float
    box: tuple  # (x0, y0, x1, y1) 픽셀


class ObjectDetector:
    def __init__(self, model_name: str = "yolov8n.pt", min_confidence: float = 0.45):
        from ultralytics import YOLO
        self.model = YOLO(model_name)
        self.min_confidence = min_confidence

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        results = self.model.predict(frame_bgr, verbose=False, conf=self.min_confidence)
        detections = []
        for r in results:
            for b in r.boxes:
                label = r.names[int(b.cls[0])]
                x0, y0, x1, y1 = (int(v) for v in b.xyxy[0])
                detections.append(Detection(
                    label_en=label,
                    label_ko=KOREAN_LABELS.get(label, label),
                    confidence=float(b.conf[0]),
                    box=(x0, y0, x1, y1),
                ))
        return detections
