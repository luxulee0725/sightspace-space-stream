"""행사장 사전 스캔 동영상 → Expo Recap 앱용 venue pack 생성.

관리자가 행사 시작 전에 전시장을 걸으며 찍은 동영상에서 장면이 바뀌는 키프레임을
추출하고, (ANTHROPIC_API_KEY가 있으면) Claude 비전으로 부스별 시각 특징·전시 내용을
학습해 venue-pack.json으로 저장한다. 이 JSON은 Expo Recap iOS 앱의
[관리 탭 > venue pack 가져오기]로 불러와 사진 부스 매칭의 근거로 쓰인다.

    # 키프레임만 추출 (오프라인, 의존성: opencv-python numpy)
    python -m space_stream.venue_scan --video scan.mp4 --out venue_scan_out

    # 앱에서 내보낸 부스 데이터를 시드로 + Claude 학습까지
    export ANTHROPIC_API_KEY=sk-ant-...
    python -m space_stream.venue_scan --video scan.mp4 --out venue_scan_out \
        --pack venue-pack.json

venue pack 스키마 (앱과 공유하는 계약):
    {"version": 1, "event": "...", "plans": [{"id", "name"}],
     "booths": [{"id", "name", "category", "x", "y", "plan",
                 "knowledge": {"visual_features", "summary", "keywords"}}]}
"""

import argparse
import base64
import json
import os
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ANTHROPIC_ENDPOINT = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = os.environ.get("VENUE_SCAN_MODEL", "claude-opus-4-8")


# ── 키프레임 추출 ──────────────────────────────────────────────────────────────

def extract_keyframes(video_path, out_dir, max_frames=40, min_gap_s=1.0, diff_threshold=0.35):
    """장면 전환(HSV 히스토그램 차이) 기준으로 키프레임을 뽑아 JPEG로 저장한다.

    걸으며 찍은 스캔 영상은 부스 앞에 멈출 때마다 화면이 크게 바뀌므로,
    히스토그램 차이가 임계값을 넘는 순간 + 최소 간격을 만족하는 프레임을 고른다.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"동영상을 열 수 없습니다: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    min_gap = int(fps * min_gap_s)

    out_dir.mkdir(parents=True, exist_ok=True)
    keyframes = []
    prev_hist = None
    last_kept = -min_gap
    index = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # 비교는 축소본으로 (속도)
        small = cv2.resize(frame, (160, 90))
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist)

        keep = prev_hist is None or (
            index - last_kept >= min_gap
            and cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA) > diff_threshold
        )
        if keep:
            t = index / fps
            h, w = frame.shape[:2]
            if max(h, w) > 1280:
                s = 1280 / max(h, w)
                frame = cv2.resize(frame, (int(w * s), int(h * s)))
            name = f"key_{len(keyframes):03d}_t{t:07.2f}.jpg"
            cv2.imwrite(str(out_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
            keyframes.append({"file": name, "t": round(t, 2)})
            prev_hist = hist
            last_kept = index
            if len(keyframes) >= max_frames:
                break
        index += 1

    cap.release()
    return keyframes


# ── Claude 학습 ───────────────────────────────────────────────────────────────

LEARN_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["observations"],
    "properties": {
        "observations": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["booth_id", "name", "category", "visual_features", "summary", "keywords"],
                "properties": {
                    "booth_id": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "description": "디렉토리에 있는 부스면 그 id, 새 부스면 null",
                    },
                    "name": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "category": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                    "visual_features": {
                        "type": "string",
                        "description": "간판 색·로고·구조물·조명 등 사진 매칭용 시각 특징 2~4문장",
                    },
                    "summary": {"type": "string", "description": "전시 내용/제품 요약 1~2문장"},
                    "keywords": {"type": "array", "items": {"type": "string"}},
                },
            },
        }
    },
}


def call_claude(api_key, images, directory_text, model=DEFAULT_MODEL):
    content = []
    for i, jpeg in enumerate(images):
        content.append({"type": "text", "text": f"프레임 #{i}:"})
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg",
                       "data": base64.b64encode(jpeg).decode()},
        })
    content.append({"type": "text", "text": f"""위 이미지들은 행사 시작 전 관리자가 전시장을 걸으며 찍은 스캔 영상의 키프레임입니다. \
각 프레임에서 식별 가능한 부스를 찾아, 나중에 관람객 사진을 부스에 매칭할 때 근거가 될 시각 특징을 학습하세요. \
같은 부스가 여러 프레임에 나오면 관찰을 하나로 합치고, 부스를 특정할 수 없는 프레임은 건너뛰세요.

기존 부스 디렉토리 (booth_id는 반드시 여기 id와 일치, 없는 부스만 null + name):
{directory_text or '(아직 없음 — 모두 새 부스로 등록)'}"""})

    body = json.dumps({
        "model": model,
        "max_tokens": 16000,
        "messages": [{"role": "user", "content": content}],
        "output_config": {"format": {"type": "json_schema", "schema": LEARN_SCHEMA}},
    }).encode()
    req = urllib.request.Request(ANTHROPIC_ENDPOINT, data=body, headers={
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    })
    with urllib.request.urlopen(req, timeout=600) as resp:
        payload = json.load(resp)
    text = next(b["text"] for b in payload["content"] if b["type"] == "text")
    return json.loads(text)["observations"]


def learn_booths(api_key, out_dir, keyframes, pack, model=DEFAULT_MODEL, batch_size=5):
    booths = {b["id"]: b for b in pack.get("booths", [])}
    for start in range(0, len(keyframes), batch_size):
        batch = keyframes[start:start + batch_size]
        images = [(out_dir / k["file"]).read_bytes() for k in batch]
        directory = "\n".join(
            f"- id: {b['id']} / 이름: {b.get('name', '')} / 분야: {b.get('category', '')}"
            for b in booths.values()
        )
        print(f"  Claude 학습 중… ({min(start + batch_size, len(keyframes))}/{len(keyframes)} 프레임)")
        try:
            observations = call_claude(api_key, images, directory, model)
        except Exception as e:  # noqa: BLE001 — 배치 하나 실패해도 계속
            print(f"  ⚠️ 배치 실패, 건너뜀: {e}", file=sys.stderr)
            continue
        for obs in observations:
            knowledge = {
                "visual_features": obs.get("visual_features", ""),
                "summary": obs.get("summary", ""),
                "keywords": obs.get("keywords", []),
            }
            booth_id = obs.get("booth_id")
            if booth_id and booth_id in booths:
                old = booths[booth_id].get("knowledge") or {}
                knowledge["keywords"] = sorted(set(old.get("keywords", [])) | set(knowledge["keywords"]))
                booths[booth_id]["knowledge"] = knowledge
            elif obs.get("name"):
                new_id = booth_id or f"scan-{len(booths) + 1}"
                booths[new_id] = {
                    "id": new_id,
                    "name": obs["name"],
                    "category": obs.get("category") or "기타",
                    "knowledge": knowledge,
                }
    pack["booths"] = list(booths.values())
    return pack


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="스캔 동영상 → Expo Recap venue pack")
    parser.add_argument("--video", required=True, help="사전 스캔 동영상 경로")
    parser.add_argument("--out", default="venue_scan_out", help="키프레임·venue pack 출력 디렉토리")
    parser.add_argument("--pack", help="시드 venue pack JSON (앱에서 내보낸 것)")
    parser.add_argument("--event", default="", help="행사 이름")
    parser.add_argument("--max-frames", type=int, default=40)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    args = parser.parse_args()

    out_dir = Path(args.out)
    pack = {"version": 1, "event": args.event, "plans": [], "booths": []}
    if args.pack:
        pack = json.loads(Path(args.pack).read_text())
        print(f"시드 venue pack 로드 — 부스 {len(pack.get('booths', []))}개")

    print(f"키프레임 추출 중… ({args.video})")
    keyframes = extract_keyframes(args.video, out_dir, max_frames=args.max_frames)
    print(f"키프레임 {len(keyframes)}장 → {out_dir}/")

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if api_key and keyframes:
        pack = learn_booths(api_key, out_dir, keyframes, pack, model=args.model)
        learned = sum(1 for b in pack["booths"] if b.get("knowledge"))
        print(f"부스 학습 완료 — 지식 보유 부스 {learned}/{len(pack['booths'])}개")
    elif not api_key:
        print("ANTHROPIC_API_KEY 미설정 — 키프레임만 추출했습니다. 키를 설정하면 부스 학습까지 진행합니다.")

    pack_path = out_dir / "venue-pack.json"
    pack_path.write_text(json.dumps(pack, ensure_ascii=False, indent=2))
    print(f"venue pack 저장 → {pack_path}")
    print("이 JSON을 아이폰으로 보내(AirDrop 등) Expo Recap 앱 [관리 > venue pack 가져오기]로 불러오세요.")


if __name__ == "__main__":
    main()
