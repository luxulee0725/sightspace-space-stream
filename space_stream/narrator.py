"""공간 내레이터 — 객체 인식 + 깊이를 결합해 한국어 공간 설명을 만든다.

"왼쪽 가까이 사람, 정면에 테이블" 같은 문장을 생성한다.
시각장애인 보행 안내와 동일한 문법: 방향 → 거리 → 대상.
"""
import time
from typing import List, Optional

import numpy as np

from .detect import Detection


def _direction(cx_ratio: float) -> str:
    if cx_ratio < 0.33:
        return "왼쪽"
    if cx_ratio > 0.67:
        return "오른쪽"
    return "정면"


def _proximity(depth_value: float) -> str:
    """상대 깊이(1.0=가장 가까움) → 거리 표현."""
    if depth_value > 0.75:
        return "바로 앞"
    if depth_value > 0.5:
        return "가까이"
    return "멀리"


class SpatialNarrator:
    def __init__(self, cooldown_seconds: float = 4.0, max_items: int = 3):
        self.cooldown = cooldown_seconds
        self.max_items = max_items
        self._last_spoken = 0.0
        self._last_text = ""

    def describe(self, detections: List[Detection], depth01: np.ndarray,
                 frame_width: int, now: Optional[float] = None) -> Optional[str]:
        """말할 타이밍이면 새 내레이션을 반환, 아니면 None."""
        now = time.monotonic() if now is None else now
        if not detections or now - self._last_spoken < self.cooldown:
            return None

        # 화면에서 크게 보이는 순서로 상위 N개
        ranked = sorted(detections,
                        key=lambda d: (d.box[2] - d.box[0]) * (d.box[3] - d.box[1]),
                        reverse=True)[: self.max_items]
        parts = []
        for det in ranked:
            x0, y0, x1, y1 = det.box
            cx_ratio = ((x0 + x1) / 2) / frame_width
            region = depth01[max(0, y0):y1, max(0, x0):x1]
            depth_value = float(np.median(region)) if region.size else 0.0
            parts.append(f"{_direction(cx_ratio)} {_proximity(depth_value)} {det.label_ko}")

        text = ", ".join(parts)
        if text == self._last_text:      # 장면이 그대로면 반복하지 않는다
            return None
        self._last_spoken = now
        self._last_text = text
        return text
