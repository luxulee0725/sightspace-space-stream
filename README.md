# SightSpace Space Stream

**AI 안경의 1인칭 시야를 실시간 공간분석해서, 네이버 치지직(CHZZK)으로 라이브 송출하는 Edge AI 파이프라인.**

![demo](demo/demo.gif)

## 무엇을 하나

```
1인칭 영상 (AI 안경 녹화본 · 웹캠 · 폰)
      │
      ├─► YOLO 객체 인식 (22ms) ──────┐
      │                               ├─► 공간 내레이터
      └─► Depth Anything V2 (106ms) ──┘   "왼쪽 바로 앞 사람, 정면 가까이 버스"
                                          │
                            ┌─────────────┴─────────────┐
                            ▼                           ▼
                  화면 합성                      한국어 TTS
                  객체 박스 + 한글 라벨            → 안경 오픈이어 스피커
                  깊이맵 PiP + 자막                 (Bluetooth)
                            │
                            ▼
                  ffmpeg RTMP → 치지직 라이브 송출
```

- **객체 인식 + 깊이 추정을 결합**해 '무엇이 어느 방향, 얼마나 가까이 있는지'를 판단합니다
- 방향(왼쪽/정면/오른쪽) → 거리(바로 앞/가까이/멀리) → 대상 순의 문장은
  **시각장애인 보행 안내 문법** 그대로입니다 — 접근성 안내 시나리오의 최소 작동 증명
- 전 구간 **로컬(엣지)** — Apple Silicon MPS에서 분석, 클라우드·API 키 불필요

## 측정된 지연시간 (MacBook, Apple Silicon)

| 구간 | 측정값 |
|---|---|
| YOLOv8n 객체 인식 | **22ms/회** |
| Depth Anything V2 Small (MPS) | **106ms/회** |
| 합산 공간분석 | ~130ms — 초당 7회 이상 갱신 가능 |

## 빠른 시작

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 실사 데모 생성 → 공간분석 실행
.venv/bin/python scripts/make_demo.py
.venv/bin/python -m space_stream.main --source demo/pov.mp4 --out demo/output.mp4
```

### 치지직(CHZZK) 라이브 송출

[치지직 스튜디오](https://studio.chzzk.naver.com) → 설정 → 방송 설정에서
**스트림 URL + 스트림 키** 확인 후:

```bash
export CHZZK_STREAM_URL="rtmp://<치지직 송출 서버>/<스트림 키>"
python -m space_stream.main --source 0        # 웹캠 라이브
python -m space_stream.main --source pov.mp4  # 안경 녹화본 재송출
```

### AI 안경(Meta Oakley HSTN) 연동

| 구성 | 방법 |
|---|---|
| 시야 입력 | 안경 녹화본(POV mp4) 처리, 또는 폰/웹캠 라이브 |
| 음성 출력 | 안경을 맥에 Bluetooth 연결 → 시스템 출력을 안경으로 → 공간 안내가 오픈이어 스피커로 |
| 실시간 카메라 | Meta Wearables Device Access Toolkit 연동 (로드맵) |

### Expo Recap 앱 연동 — 행사장 사전 스캔 (venue_scan)

행사 시작 전 전시장을 걸으며 찍은 스캔 동영상으로 부스를 미리 학습시키고,
결과를 Expo Recap iOS 앱에 넣어 관람 사진의 부스 판정 정확도를 올린다.

```bash
# 1) (선택) 앱 [관리 > venue pack 내보내기]로 부스 데이터 JSON을 맥에 가져온다
# 2) 스캔 동영상에서 키프레임 추출 + (ANTHROPIC_API_KEY 있으면) 부스 시각특징 학습
export ANTHROPIC_API_KEY=sk-ant-...
python -m space_stream.venue_scan --video scan.mp4 --out venue_scan_out --pack venue-pack.json
# 3) venue_scan_out/venue-pack.json 을 AirDrop으로 아이폰에 보내
#    Expo Recap 앱 [관리 > venue pack 가져오기]로 불러온다
```

- 키프레임은 HSV 히스토그램 장면 전환 감지로 추출 (오프라인, `opencv-python`만 필요)
- 학습 결과(`visual_features`·`summary`·`keywords`)는 앱의 사진→부스 매칭에서
  간판 OCR이 실패할 때의 판정 근거가 된다

## 로드맵

- [ ] 치지직 실방송 캡처로 데모 교체
- [ ] 이동 방향 안내 ("오른쪽으로 피하세요") — 프레임 간 깊이 변화 추적
- [ ] [sightspace-live-docent](https://github.com/luxulee0725/sightspace-live-docent) 작품 인식과 결합 — 전시장 공간+작품 통합 안내
- [ ] Raspberry Pi / NVIDIA Orin 이식 벤치마크

## SightSpace

팝업·전시·페어처럼 짧게 열리는 물리 공간에서 AI 안경과 모바일 카메라가 실시간
안내·접근성 콘텐츠를 제공하도록 만드는 **디바이스 비종속 공간 context 인프라**.

- 관련 리포: [live-docent](https://github.com/luxulee0725/sightspace-live-docent) (작품 인식 도슨트) · [papago-glass](https://github.com/luxulee0725/sightspace-papago-glass) (다국어 통역)

## License

MIT
