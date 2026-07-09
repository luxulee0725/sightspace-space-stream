"""깊이 추정 — Depth Anything V2 Small (로컬, Apple Silicon MPS/CPU).

상대 깊이맵을 반환한다: 값이 클수록 가깝다 (disparity 기반).
"""
import cv2
import numpy as np
import torch


class DepthEstimator:
    def __init__(self, size: int = 384):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        model_id = "depth-anything/Depth-Anything-V2-Small-hf"
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_id).to(self.device)
        self.model.eval()
        self.size = size

    def estimate(self, frame_bgr: np.ndarray) -> np.ndarray:
        """0~1 정규화 상대 깊이맵 (원본 해상도, 1.0 = 가장 가까움)."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        with torch.no_grad():
            depth = self.model(**inputs).predicted_depth[0]
        depth = depth.cpu().numpy()
        depth = cv2.resize(depth, (frame_bgr.shape[1], frame_bgr.shape[0]))
        lo, hi = depth.min(), depth.max()
        return (depth - lo) / (hi - lo + 1e-6)

    @staticmethod
    def colorize(depth01: np.ndarray) -> np.ndarray:
        """깊이맵 → 컬러 시각화 (가까울수록 붉게)."""
        return cv2.applyColorMap((depth01 * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
