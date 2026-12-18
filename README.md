# driver-detection

운전자 안전벨트 착용 여부를 자동 라벨링하고 탐지하는 경량 **YOLO11n** 파이프라인입니다.
주간 RGB 이미지뿐 아니라 야간·근적외선(NIR) 주행 환경까지 다루는 것을 목표로 합니다.

두 가지 파이프라인이 있습니다.

- **객체탐지(Detect, 현재 진행)**: 바운딩박스로 `Seatbelt`(착용) / `NoSeatbelt`(미착용) 2개 클래스를 탐지합니다.
- **세그멘테이션(Segment, 보류)**: 폴리곤으로 `seat-belt` 1개 클래스를 분할합니다.

**주요 성과**

- 객체탐지 YOLO11n (2클래스, 2,357장): mAP50 **0.690**, mAP50-95 **0.569**
- 세그멘테이션 YOLO11n-seg (511장): 라벨 병합으로 mask mAP@0.5 0.724 → 0.870 (+0.146), 최종 **0.890**
- 실차 NIR 주행영상 32개(3,205프레임) 추론에서 약 80.1% 프레임에 박스 출력

![세그멘테이션 버전별 mask mAP@0.5 비교와 학습 곡선](docs/images/seg_version_comparison.png)

---

## 1. 배경

- 차량 실내 NIR 환경에서는 안전벨트 라벨 데이터를 구하기 어렵습니다.
- 그래서 공개 모델로 자동 라벨링하고, 사람이 검수·보완한 뒤, 부족한 야간 데이터를 합성 IR 이미지로 보완하는 방식으로 학습 데이터를 만들었습니다.

## 2. 파이프라인

```
① 이미지 수집          RGB 공개 데이터 + 실차 NIR 프레임
        │
② 합성 IR 변환          detect/ir_transform.py
        │               그레이스케일 → 감마 0.7 → 비네팅 0.6 → 가우시안 노이즈 σ=10
        │
③ 자동 라벨링           Roboflow 서버리스 추론 → 이미지별 labelme JSON 생성
        │               - detect : detect/seatbelt_autolabel_detect.py (rectangle, Seatbelt/NoSeatbelt)
        │               - segment: segmentation/seatbelt_autolabel.py (polygon, seat-belt)
        │
④ 검수·보완             X-AnyLabeling에서 라벨 확인·수정
        │
⑤ 포맷 변환(선택)       segmentation/labelme_to_coco.py     → COCO 통합 JSON
        │               segmentation/labelme_to_yoloseg.py  → Ultralytics YOLO-seg 폴더 구조
        │
⑥ 학습                  X-AnyLabeling Ultralytics 트레이너 (YOLO11n-seg / YOLO11n)
        │
⑦ 영상 추론             segmentation/batch_video_infer.py  → 폴더 안 mp4 전체에 오버레이 결과 저장
                        segmentation/test_video.py         → mp4 1개 추론
```

### 주요 동작

- **자동 라벨링**: 신뢰도 0.40 미만 예측은 버립니다. 이미 `.json`이 있는 이미지는 건너뛰어 사람이 고친 라벨을 덮어쓰지 않습니다.
- **detect 자동 라벨링**: 소켓 타임아웃 60초와 이미지 단위 예외 처리가 있어, 네트워크 오류가 난 장은 건너뛰고 재실행하면 다시 시도합니다.
- **합성 IR**: NIR 촬영 특성(흑백, 조명 감쇠, 센서 잡음)을 흉내 낸 근사 변환입니다. 소재별 NIR 반사율은 재현하지 못합니다.
- **YOLO-seg 변환**: 라벨 이름 표기 차이(`seat belt`, `seat-belt` 등)를 `ALIAS`로 통일합니다. 운전자 목록 CSV가 없으면 파일명 해시로 train/val을 나눕니다.
- **영상 추론**: 기본 신뢰도 0.35, 기본 장치 `mps`. 결과는 입력과 같은 파일명의 mp4로 저장됩니다.
- **안전벨트 판별**: 별도 판별 규칙은 없고, 모델이 출력한 클래스(`Seatbelt`/`NoSeatbelt`)와 박스가 곧 결과입니다.

## 3. 기술 스택

| 구분 | 사용 기술 |
|---|---|
| 모델 | Ultralytics YOLO11n (Detect), YOLO11n-seg |
| 학습·추론 | ultralytics, PyTorch (Apple Silicon `mps`) |
| 자동 라벨링 | Roboflow Inference SDK (`inference-sdk`), Roboflow 서버리스 API |
| 라벨 검수 | X-AnyLabeling (labelme JSON 형식) |
| 이미지 처리 | OpenCV, NumPy, Pillow |

## 4. 폴더 구조 (레포에 올릴 파일)

```
driver-detection/
├── detect/                          # 객체탐지 파이프라인
│   ├── seatbelt_autolabel_detect.py # Roboflow detect 모델 자동 라벨링
│   ├── ir_transform.py              # 합성 IR 변환
│   └── data.yaml                    # names: {0: Seatbelt, 1: NoSeatbelt}
├── segmentation/                    # 세그멘테이션 파이프라인 (보류)
│   ├── seatbelt_autolabel.py        # Roboflow 세그멘테이션 자동 라벨링
│   ├── labelme_to_coco.py           # labelme → COCO
│   ├── labelme_to_yoloseg.py        # labelme → YOLO-seg
│   ├── batch_video_infer.py         # 영상 폴더 배치 추론
│   ├── test_video.py                # 영상 1개 추론
│   ├── test_v5.ipynb                # 영상 추론 노트북
│   └── data.yaml                    # names: {0: seat-belt}
├── requirements.txt
├── .gitignore
└── README.md
```

데이터, 주행영상, 추론 결과 영상, 모델 가중치는 레포에 포함하지 않습니다. (아래 7절)

## 5. 실험 결과

### 5.1 객체탐지 — YOLO11n, 2클래스, 2,357장

| 항목 | 값 |
|---|---|
| 데이터 | 2,357장 (train 1,894 / val 463) |
| 설정 | 100 epoch, batch 16, imgsz 640, optimizer auto, mps |
| mAP50 | **0.690** |
| mAP50-95 | **0.569** |
| Precision / Recall | 0.686 / 0.603 |

- 출처: 학습 결과 `seatbelt_detection_v1/results.csv` (최고 fitness epoch 74 기준).
- 주: 학습 데이터는 2,357장(라벨 JSON 기준)이며, 현재 원본 폴더에서 실제로 열리는 이미지는 2,353장입니다.
- 클래스별 결과(포스터 기록, 검증 462장): Seatbelt AP50 0.935, NoSeatbelt AP50 0.445. NoSeatbelt는 검증 박스가 5개뿐이라 성능을 판단하기 어렵습니다.

![YOLO11n-detect v1 학습 곡선](docs/images/detect_training_curve.png)


### 5.2 주행영상 추론 — 실차 NIR 영상 32개

| 항목 | 값 |
|---|---|
| 영상 수 / 총 프레임 | 32개 / 3,205프레임 |
| 박스가 출력된 프레임 비율 | 약 80.1% |

실차 NIR 주행영상 32개(3,205프레임) 추론에서 약 80.1% 프레임에 박스가 출력되었습니다. 정답 라벨이 없는 영상이므로 정확도가 아닌 박스 출력 비율입니다.

![YOLO11n-detect 주행영상 추론 결과 예시](docs/images/inference_bbox_sample.png)

YOLO11n-detect v1이 실차 주행영상에서 안전벨트를 검출한 예시입니다(Seatbelt 0.75). 개인정보 보호를 위해 운전자 얼굴과 창밖 영역을 블러 처리했습니다.

### 5.3 세그멘테이션 — YOLO11n-seg (보류)

원래 라벨은 벨트 하나를 여러 조각으로 나눠 소스마다 기준이 달랐고, 이것이 성능 병목이었습니다. 154장을 검수해 조각을 병합하고(폴리곤 781개 → 641개), 3점식 벨트를 폴리곤 1개로 보는 단일 기준을 세웠습니다. 그 결과 mask mAP@0.5가 라벨 병합 전 v2의 0.724에서 병합 후 v3의 0.870으로 0.146 올랐고, 학습을 100 epoch로 늘린 v4에서 최종 0.890을 기록했습니다.

| 런 | 데이터 | mask mAP@0.5 | mask mAP@.5:.95 | Precision | Recall |
|---|---|---:|---:|---:|---:|
| v2 (라벨 병합 전) | 511장 | 0.724 | 0.582 | 0.935 | 0.688 |
| v3 (라벨 병합 후) | 511장 | 0.870 | 0.704 | 0.965 | 0.819 |
| **v4 (최종)** | **511장** | **0.890** | **0.746** | **0.961** | **0.847** |
| v5 | 915장 (RGB + 합성 IR + 실제 야간) | 0.843 | 0.688 | 0.970 | 0.795 |

- 출처: 각 런의 `results.csv` (mask mAP@0.5가 가장 높은 epoch 기준).
- 라벨 기준: 3점식 벨트의 가슴 띠와 골반 부분을 폴리곤 1개로 봅니다. 현재 511장의 폴리곤은 641개입니다.
![세그멘테이션 버전별 mask mAP@0.5 비교와 학습 곡선](docs/images/seg_version_comparison.png)

- v5는 데이터를 915장으로 늘렸지만 v4보다 낮았습니다. 원인 후보로 검증셋 난이도 변화와 RGB/합성 IR 쌍의 train/val 누수가 기록되어 있으나, 아직 확정되지 않았습니다.

### 5.4 결과 해석 시 주의

- 학습·검증 분할은 이미지 단위 무작위 분할입니다. 같은 장면이나 연속 프레임이 양쪽에 들어갈 수 있어, 처음 보는 영상에서는 이보다 낮게 나올 수 있습니다.
- 별도 테스트 세트는 없습니다.
- 라벨은 공개 모델의 자동 라벨과 수작업 보완을 합친 것입니다.

## 6. 설치 및 실행

### 6.1 설치

```bash
git clone https://github.com/xterbase/driver-detection.git
cd driver-detection
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

- 자동 라벨링: `inference-sdk`, `pillow`
- 합성 IR 변환: `opencv-python`, `numpy`
- 학습·영상 추론: `ultralytics`, `torch`

### 6.2 Roboflow API 키

API 키는 코드에 넣지 않고 환경변수로 설정합니다.

```bash
export ROBOFLOW_API_KEY="<본인 Roboflow API 키>"
```

### 6.3 실행 예시

```bash
# 자동 라벨링 (detect)
python detect/seatbelt_autolabel_detect.py driver_imgs/train

# 자동 라벨링 (segment)
python segmentation/seatbelt_autolabel.py driver_imgs/test

# 합성 IR 변환
python detect/ir_transform.py <입력이미지...> --out-dir <출력폴더> --prefix ir_

# labelme → YOLO-seg 데이터셋
python segmentation/labelme_to_yoloseg.py <라벨폴더> --out <출력폴더>

# 영상 폴더 배치 추론
python segmentation/batch_video_infer.py <입력영상폴더> <출력폴더> --weights <best.pt 경로> --conf 0.35

# 로직 자체 검증 (네트워크·파일 접근 없음)
python detect/ir_transform.py --selfcheck
```

학습은 X-AnyLabeling의 Ultralytics 트레이너에서 진행했습니다. 각 파이프라인의 `data.yaml`을 사용합니다.

## 7. 데이터셋과 가중치

데이터와 가중치는 개인정보(운전자 얼굴)와 용량 문제로 레포에 포함하지 않습니다.

| 데이터 | 설명 | 출처 |
|---|---|---|
| seatbelt-nviwf | 공개 안전벨트 데이터셋 | Roboflow Universe (CC BY 4.0) |
| Samsung 2 계열 | 세그멘테이션 라벨 원본 | Roboflow Universe |
| 실차 NIR 주행영상 | 2024년 11월 촬영, 32개 | 비공개 |
| YawDD | 공개 운전 영상 데이터셋 | 레포에 포함하지 않음 |

- 학습된 가중치(`best.pt`)는 별도로 보관합니다. 사용하려면 `--weights`로 경로를 지정하세요.
- 자동 라벨링에 사용한 공개 모델: `seatbelt-j3w5q/6` (detect), Roboflow 세그멘테이션 워크플로 (segment).

## 8. 한계와 향후 계획

- NoSeatbelt(미착용) 표본이 적어(전체 박스 2,325개 중 52개) 미착용 탐지 성능은 판단하기 어렵습니다.
- 영상·운전자 단위로 나눈 테스트 세트로 다시 평가할 필요가 있습니다.
- 합성 IR을 넣었을 때와 빼었을 때의 비교 실험이 필요합니다.
