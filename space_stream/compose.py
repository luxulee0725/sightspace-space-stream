"""송출 화면 구성 — 메인 시야(객체 박스) + 깊이맵 PiP + 내레이션 자막."""
import textwrap
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .detect import Detection

FONT_CANDIDATES = [
    "/System/Library/Fonts/AppleSDGothicNeo.ttc",
    "/System/Library/Fonts/Supplemental/AppleGothic.ttf",
]


def _load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


class StreamComposer:
    def __init__(self, width: int, height: int):
        self.width = width
        self.height = height
        self.caption_font = _load_font(max(19, height // 26))
        self.label_font = _load_font(max(14, height // 40))
        self.caption: Optional[str] = None

    def set_caption(self, text: str) -> None:
        self.caption = text

    def compose(self, frame_bgr: np.ndarray, detections: List[Detection],
                depth_vis: Optional[np.ndarray]) -> np.ndarray:
        out = frame_bgr.copy()
        for det in detections:
            x0, y0, x1, y1 = det.box
            cv2.rectangle(out, (x0, y0), (x1, y1), (90, 220, 130), 2)

        # 깊이맵 PiP (우상단, 1/4 크기)
        if depth_vis is not None:
            pw, ph = self.width // 4, self.height // 4
            pip = cv2.resize(depth_vis, (pw, ph))
            cv2.rectangle(pip, (0, 0), (pw - 1, ph - 1), (255, 255, 255), 2)
            out[10:10 + ph, self.width - pw - 10:self.width - 10] = pip

        img = Image.fromarray(out[:, :, ::-1])
        draw = ImageDraw.Draw(img, "RGBA")

        # 객체 한글 라벨
        for det in detections:
            x0, y0, _, _ = det.box
            label = f"{det.label_ko} {det.confidence:.0%}"
            tw = draw.textlength(label, font=self.label_font)
            draw.rectangle([x0, y0 - self.label_font.size - 8, x0 + tw + 12, y0],
                           fill=(20, 90, 40, 220))
            draw.text((x0 + 6, y0 - self.label_font.size - 5), label,
                      font=self.label_font, fill=(255, 255, 255, 255))

        # 내레이션 자막
        if self.caption:
            lines = textwrap.wrap(self.caption, width=max(16, self.width // self.caption_font.size))[:2]
            line_h = self.caption_font.size + 8
            box_h = line_h * len(lines) + 20
            top = self.height - box_h - 12
            draw.rectangle([8, top, self.width - 8, self.height - 12], fill=(0, 0, 0, 175))
            for i, line in enumerate(lines):
                draw.text((20, top + 10 + i * line_h), line,
                          font=self.caption_font, fill=(255, 255, 255, 255))
        return np.asarray(img)[:, :, ::-1].copy()
