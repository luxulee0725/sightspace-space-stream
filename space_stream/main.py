"""SightSpace Space Stream — 1인칭 시야 공간분석 → 치지직(CHZZK) 라이브 송출.

사용 예:
  # 안경 녹화본 → 공간분석 mp4
  python -m space_stream.main --source pov.mp4 --out demo/output.mp4

  # 웹캠 → 치지직 라이브
  export CHZZK_STREAM_URL="rtmp://<치지직 송출 서버>/<스트림 키>"
  python -m space_stream.main --source 0
"""
import argparse
import os
import subprocess
import time
from typing import List

import cv2
import numpy as np
from imageio_ffmpeg import get_ffmpeg_exe

from .compose import StreamComposer
from .depth import DepthEstimator
from .detect import ObjectDetector
from .narrator import SpatialNarrator
from .tts import KoreanTTS


class FrameSink:
    def __init__(self, width: int, height: int, fps: float, target: str):
        is_rtmp = target.startswith("rtmp")
        cmd: List[str] = [
            get_ffmpeg_exe(), "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", f"{width}x{height}", "-r", str(fps), "-i", "-",
            "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=44100",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-g", str(int(fps * 2)), "-c:a", "aac", "-shortest",
        ]
        cmd += ["-f", "flv", target] if is_rtmp else ["-y", target]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray) -> None:
        try:
            self.proc.stdin.write(frame.astype(np.uint8).tobytes())
        except BrokenPipeError:
            raise SystemExit(
                "[stream] 송출이 끊겼습니다. RTMP URL/스트림 키와 방송 활성화 여부를 확인하세요."
            ) from None

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait()


def main() -> None:
    parser = argparse.ArgumentParser(description="SightSpace Space Stream")
    parser.add_argument("--source", default="0", help="영상 파일 또는 카메라 인덱스")
    parser.add_argument("--out", default=os.environ.get("CHZZK_STREAM_URL", ""),
                        help="rtmp:// URL 또는 .mp4 (기본: $CHZZK_STREAM_URL)")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--analyze-every", type=int, default=10,
                        help="N프레임마다 공간분석 (기본 10)")
    parser.add_argument("--no-depth", action="store_true", help="깊이 추정 끄기")
    parser.add_argument("--no-tts", action="store_true")
    args = parser.parse_args()
    if not args.out and not args.preview:
        raise SystemExit("--out 또는 --preview 가 필요합니다.")

    print("[setup] 모델 로드 중 (최초 실행 시 다운로드)...")
    detector = ObjectDetector()
    depth_est = None if args.no_depth else DepthEstimator()
    narrator = SpatialNarrator()
    tts = KoreanTTS(enabled=not args.no_tts)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"영상 소스를 열 수 없습니다: {args.source}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    is_live = isinstance(source, int)

    composer = StreamComposer(width, height)
    sink = FrameSink(width, height, fps, args.out) if args.out else None
    device = getattr(depth_est, "device", "cpu") if depth_est else "-"
    print(f"[setup] {width}x{height}@{fps:.0f}fps → {args.out or 'preview'} (depth: {device})")

    frame_idx = 0
    detections, depth_vis = [], None
    detect_ms, depth_ms = [], []
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_idx += 1

            if frame_idx % args.analyze_every == 0:
                t0 = time.monotonic()
                detections = detector.detect(frame)
                detect_ms.append((time.monotonic() - t0) * 1000)

                depth01 = None
                if depth_est:
                    t1 = time.monotonic()
                    depth01 = depth_est.estimate(frame)
                    depth_ms.append((time.monotonic() - t1) * 1000)
                    depth_vis = depth_est.colorize(depth01)

                clock = time.monotonic() if is_live else frame_idx / fps
                if depth01 is not None:
                    narration = narrator.describe(detections, depth01, width, now=clock)
                    if narration:
                        composer.set_caption(narration)
                        tts.speak(narration)
                        print(f"[narrate] {narration}")

            out_frame = composer.compose(frame, detections, depth_vis)
            if sink:
                sink.write(out_frame)
            if args.preview:
                cv2.imshow("SightSpace Space Stream", out_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if sink:
            sink.close()
        cv2.destroyAllWindows()

    if detect_ms:
        print(f"[latency] YOLO 객체 인식 평균 {sum(detect_ms) / len(detect_ms):.0f}ms/회")
    if depth_ms:
        print(f"[latency] Depth Anything V2 평균 {sum(depth_ms) / len(depth_ms):.0f}ms/회")


if __name__ == "__main__":
    main()
