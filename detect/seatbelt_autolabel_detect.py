#!/usr/bin/env python3


# 라벨링 실행 (터미널에서, 프로젝트 루트 기준):
#   cd <프로젝트 루트>
#   python detect/seatbelt_autolabel_detect.py
"""
Roboflow 객체탐지(바운딩박스) 모델 seatbelt-j3w5q/6(Roboflow 3.0 Object Detection Fast,
클래스 Seatbelt/NoSeatbelt, 4000장 학습)로 폴더 내 이미지를 배치 추론해서
X-AnyLabeling(labelme) JSON 사이드카(.json)를 이미지 옆에 생성한다.

seatbelt_autolabel.py(세그멘테이션, Roboflow 워크플로 run_workflow)와 달리 이 모델은
공개 Universe 모델이라 워크플로 없이 client.infer(model_id=...)로 바로 호출한다.
서버(serverless.roboflow.com)에 추론을 맡기므로 로컬 torch/GPU 불필요.

폴리곤이 아니라 사각형(rectangle, 4점)으로 저장한다 — X-AnyLabeling GUI 트레이너의
Detect task가 shape_type == "rectangle"만 유효 라벨로 인정하기 때문.

사용법:
  1) pip install inference-sdk (venv-roboflow에 이미 설치돼 있음)
  2) 아래 값만 확인한다 (API_KEY는 환경변수 ROBOFLOW_API_KEY 권장)
  3) python seatbelt_autolabel_detect.py [폴더]

생성된 .json은 이미지와 같은 폴더에 같은 이름으로 저장되며,
X-AnyLabeling에서 그 폴더를 열면 사각형이 자동으로 뜬다. 손봐서 저장하면 됨.

기본 대상 폴더는 driver_imgs/train(4131장, 라벨 사실상 없음)이다.
driver_imgs/test 등은 이미 세그멘테이션 폴리곤 json이 있어서, 같은 이름의 json이
이미 있으면 통째로 건너뛰는 안전장치 때문에 그 폴더를 넘기면 전부 스킵된다(의도된 동작).
"""
import os
import json

# ── 채워야 할 값 ──────────────────────────────────────────────
# 라벨링할 폴더. 이 한 줄만 바꾸면 됨. os.walk로 하위 폴더까지 재귀하므로 하위 폴더도 다 처리.
BASE        = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "driver_imgs")
IMAGE_DIR   = os.path.join(BASE, "train")
API_URL     = "https://serverless.roboflow.com"               # 사이트가 쓰는 서버리스 엔드포인트
API_KEY     = os.getenv("ROBOFLOW_API_KEY", "여기에 API키 입력")
MODEL_ID    = "seatbelt-j3w5q/6"                               # Roboflow Universe: object-detection-0t04j/seatbelt-j3w5q
CONF        = 0.40                                             # 이 신뢰도 미만은 버림
TIMEOUT     = 60                                               # 소켓 타임아웃(초). 죽은 연결에 매달리는 걸 막는다
# ─────────────────────────────────────────────────────────────

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")  # 대소문자 무시로 매칭


def to_labelme(preds, img_name, w, h, conf):
    """Roboflow 예측(중심좌표 x/y/width/height dict 리스트) → labelme JSON dict(rectangle).
    순수 함수라 테스트 가능."""
    shapes = []
    for p in preds:
        if p.get("confidence", 1.0) < conf:
            continue
        bw, bh = float(p.get("width", 0)), float(p.get("height", 0))
        if bw <= 0 or bh <= 0:  # 박스 크기 없는 예측은 버림
            continue
        cx, cy = float(p.get("x", 0)), float(p.get("y", 0))
        xmin, ymin = cx - bw / 2, cy - bh / 2
        xmax, ymax = cx + bw / 2, cy + bh / 2
        shapes.append({
            "label": p.get("class") or p.get("class_name") or "object",
            "points": [[xmin, ymin], [xmax, ymin], [xmax, ymax], [xmin, ymax]],
            "group_id": None,
            "description": "",
            "shape_type": "rectangle",
            "flags": {},
        })
    return {
        "version": "2.3.0",
        "flags": {},
        "shapes": shapes,
        "imagePath": img_name,
        "imageData": None,
        "imageHeight": h,
        "imageWidth": w,
    }


def _img_size(result, path):
    """추론 응답의 image 크기를 쓰되, 없으면 PIL로 실제 파일에서 읽는다."""
    img = result.get("image") or {}
    w, h = img.get("width"), img.get("height")
    if not (w and h):
        from PIL import Image
        w, h = Image.open(path).size
    return int(w), int(h)


def find_predictions(node):
    """추론 응답에서 predictions를 담은 dict를 재귀로 찾는다.
    응답 형태가 SDK 버전마다 다를 수 있어 키를 하드코딩하지 않는다."""
    if isinstance(node, dict):
        if isinstance(node.get("predictions"), list):
            return node
        for v in node.values():
            found = find_predictions(v)
            if found:
                return found
    elif isinstance(node, list):
        for v in node:
            found = find_predictions(v)
            if found:
                return found
    return None


def find_images(root):
    """root 아래(하위 폴더 포함) 모든 이미지 경로."""
    return sorted(os.path.join(dp, f)
                  for dp, _, fs in os.walk(root)
                  for f in fs if f.lower().endswith(EXTS))


def main(image_dir=IMAGE_DIR, conf=CONF):
    import socket
    from inference_sdk import InferenceHTTPClient

    # SDK가 추론 요청에 타임아웃을 노출하지 않는다. 소켓 레벨로 걸어두지 않으면
    # 네트워크가 끊겼다 돌아왔을 때 죽은 연결에서 무한정 응답을 기다리며 멈춘다.
    socket.setdefaulttimeout(TIMEOUT)
    client = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)

    files = find_images(image_dir)
    if not files:
        print(f"이미지 없음: {image_dir}")
        return

    total = skipped = failed = 0
    for path in files:
        out = os.path.splitext(path)[0] + ".json"
        if os.path.exists(out):  # 손본 라벨/기존 라벨이 덮어써지는 걸 막는다
            skipped += 1
            continue
        try:
            result = client.infer(path, model_id=MODEL_ID)  # 로보플로우 서버가 추론
        except Exception as e:  # 네트워크 실패 한 장 때문에 전체가 죽지 않게 한다
            failed += 1         # json을 안 쓰므로 재실행하면 이 장부터 다시 시도됨
            print(f"{os.path.basename(path)}: 실패({type(e).__name__}) — 건너뜀")
            continue
        block = find_predictions(result) or {}
        w, h = _img_size(block, path)
        doc = to_labelme(block.get("predictions", []), os.path.basename(path), w, h, conf)
        with open(out, "w", encoding="utf-8") as fp:
            json.dump(doc, fp, ensure_ascii=False, indent=2)
        n = len(doc["shapes"])
        total += n
        print(f"{os.path.basename(path)}: {n} 박스 → {os.path.basename(out)}")

    print(f"\n완료. {len(files) - skipped - failed}장 처리({skipped}장은 json 있어서 건너뜀, "
          f"{failed}장 실패), {total} 박스. X-AnyLabeling에서 '{image_dir}' 폴더 열기.")


def _selfcheck():
    fake = [{"class": "Seatbelt", "confidence": 0.9, "x": 50, "y": 40, "width": 20, "height": 10},
            {"class": "NoSeatbelt", "confidence": 0.1, "x": 10, "y": 10, "width": 5, "height": 5}]  # 버려짐
    doc = to_labelme(fake, "a.jpg", 100, 80, 0.30)
    assert len(doc["shapes"]) == 1, "저신뢰도 필터 실패"
    assert doc["shapes"][0]["label"] == "Seatbelt"
    assert doc["shapes"][0]["shape_type"] == "rectangle"
    assert doc["shapes"][0]["points"] == [[40, 35], [60, 35], [60, 45], [40, 45]], "박스 좌표 변환 실패"
    assert doc["imageWidth"] == 100 and doc["imageHeight"] == 80

    # 응답 형태를 모르는 채로 predictions를 찾아낸다
    resp = {"model_predictions": {"image": {"width": 640, "height": 480}, "predictions": fake}}
    block = find_predictions(resp)
    assert block and block["predictions"] is fake, "응답 파싱 실패"
    assert _img_size(block, "없는파일.jpg") == (640, 480)
    assert find_predictions({"a": {"b": []}}) is None, "predictions 없을 때 None이어야 함"
    print("selfcheck ok")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image_dir", nargs="?", default=IMAGE_DIR, help="라벨링할 폴더(하위 폴더 포함)")
    parser.add_argument("--conf", type=float, default=CONF, help=f"신뢰도 임계값 (기본 {CONF})")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        _selfcheck()
    else:
        main(args.image_dir, args.conf)
