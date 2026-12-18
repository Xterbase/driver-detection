#!/usr/bin/env python3


# 라벨링 실행 (터미널에서, 프로젝트 루트 기준):
#   cd <프로젝트 루트>
#   python segmentation/seatbelt_autolabel.py
"""
Roboflow 세그멘테이션 모델(사이트와 동일한 서버리스 추론)로 폴더 내 이미지를
배치 추론해서 X-AnyLabeling(labelme) JSON 사이드카(.json)를 이미지 옆에 생성한다.

로보플로우 서버(serverless.roboflow.com)에 추론을 맡기므로, 사이트의 Deploy /
플레이그라운드와 같은 모델·같은 전처리로 돈다. 로컬 torch/GPU 불필요.

사용법:
  1) pip install inference-sdk
  2) 아래 값만 확인한다 (API_KEY는 환경변수 ROBOFLOW_API_KEY 권장)
  3) python seatbelt_autolabel.py

생성된 .json은 이미지와 같은 폴더에 같은 이름으로 저장되며,
X-AnyLabeling에서 그 폴더를 열면 폴리곤이 자동으로 뜬다. 손봐서 저장하면 됨.
"""
import os
import json

# ── 채워야 할 값 ──────────────────────────────────────────────
# 라벨링할 폴더. 이 한 줄만 바꾸면 됨. os.walk로 하위 폴더까지 재귀하므로:
#   .../driver_imgs/train  → train만
#   .../driver_imgs        → train + test 전부
BASE        = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "driver_imgs")
IMAGE_DIR   = os.path.join(BASE, "test")
API_URL     = "https://serverless.roboflow.com"               # 사이트가 쓰는 서버리스 엔드포인트
API_KEY     = os.getenv("ROBOFLOW_API_KEY", "여기에 API키 입력")
WORKSPACE   = "admin-qpzmt"
WORKFLOW_ID = "general-segmentation-api-4"
CLASSES     = "seat-belt"                                      # 워크플로 파라미터(프롬프트 클래스)
CONF        = 0.40                                             # 이 신뢰도 미만은 버림 (사이트 기본값은 0.40)
# ─────────────────────────────────────────────────────────────

EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")  # 대소문자 무시로 매칭


def to_labelme(preds, img_name, w, h, conf):
    """Roboflow 예측(dict 리스트) → labelme JSON dict. 순수 함수라 테스트 가능."""
    shapes = []
    for p in preds:
        if p.get("confidence", 1.0) < conf:
            continue
        pts = [[float(pt["x"]), float(pt["y"])] for pt in p.get("points", [])]
        if len(pts) < 3:  # 폴리곤은 최소 3점
            continue
        shapes.append({
            "label": p.get("class") or p.get("class_name") or "object",
            "points": pts,
            "group_id": None,
            "description": "",
            "shape_type": "polygon",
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


def merge_shapes(existing_doc, new_doc):
    """기존 라벨은 보존, 모델이 만든 라벨만 갱신. 재실행해도 중복 안 쌓임.
    (모델이 뱉는 라벨과 같은 label의 기존 shape만 새 것으로 교체)"""
    new_labels = {s["label"] for s in new_doc["shapes"]}
    kept = [s for s in existing_doc.get("shapes", []) if s.get("label") not in new_labels]
    new_doc["shapes"] = kept + new_doc["shapes"]
    return new_doc


def _img_size(result, path):
    """추론 응답의 image 크기를 쓰되, 없으면 PIL로 실제 파일에서 읽는다."""
    img = result.get("image") or {}
    w, h = img.get("width"), img.get("height")
    if not (w and h):
        from PIL import Image
        w, h = Image.open(path).size
    return int(w), int(h)


def find_predictions(node):
    """워크플로 응답에서 predictions를 담은 dict를 재귀로 찾는다.
    출력 블록 이름이 워크플로마다 달라서 키를 하드코딩하지 않는다."""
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
    """root 아래(하위 폴더 포함) 모든 이미지 경로. 정리로 폴더가 중첩돼도 다 찾음."""
    return sorted(os.path.join(dp, f)
                  for dp, _, fs in os.walk(root)
                  for f in fs if f.lower().endswith(EXTS))


def main(image_dir=IMAGE_DIR):
    from inference_sdk import InferenceHTTPClient
    client = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)

    files = find_images(image_dir)
    if not files:
        print(f"이미지 없음: {image_dir}")
        return

    total = skipped = 0
    for path in files:
        out = os.path.splitext(path)[0] + ".json"
        if os.path.exists(out):  # 손본 라벨이 모델 출력으로 덮어써지는 걸 막는다
            skipped += 1
            continue
        result = client.run_workflow(                    # 로보플로우 서버가 추론
            workspace_name=WORKSPACE,
            workflow_id=WORKFLOW_ID,
            images={"image": path},
            parameters={"classes": CLASSES},
            use_cache=True,                              # 워크플로 정의 15분 캐시
        )
        block = find_predictions(result) or {}
        w, h = _img_size(block, path)
        doc = to_labelme(block.get("predictions", []), os.path.basename(path), w, h, CONF)
        with open(out, "w", encoding="utf-8") as fp:
            json.dump(doc, fp, ensure_ascii=False, indent=2)
        n = len(doc["shapes"])
        total += n
        print(f"{os.path.basename(path)}: {n} 폴리곤 → {os.path.basename(out)}")

    print(f"\n완료. {len(files) - skipped}장 처리({skipped}장은 json 있어서 건너뜀), "
          f"{total} 폴리곤. X-AnyLabeling에서 '{image_dir}' 폴더 열기.")


def _selfcheck():
    fake = [{"class": "cinto", "confidence": 0.9,
             "points": [{"x": 1, "y": 2}, {"x": 3, "y": 4}, {"x": 5, "y": 6}]},
            {"class": "cinto", "confidence": 0.1, "points": [{"x": 0, "y": 0}]}]  # 버려짐
    doc = to_labelme(fake, "a.jpg", 100, 80, 0.30)
    assert len(doc["shapes"]) == 1, "저신뢰도/짧은 폴리곤 필터 실패"
    assert doc["shapes"][0]["points"] == [[1, 2], [3, 4], [5, 6]]
    assert doc["imageWidth"] == 100 and doc["imageHeight"] == 80

    # 병합: 기존 person은 보존, 기존 cinto는 새 것으로 교체, 재실행해도 중복 없음
    existing = {"shapes": [{"label": "person", "points": [[0, 0], [1, 1], [2, 2]]},
                           {"label": "cinto", "points": [[9, 9], [8, 8], [7, 7]]}]}
    merged = merge_shapes(existing, to_labelme(fake, "a.jpg", 100, 80, 0.30))
    labels = [s["label"] for s in merged["shapes"]]
    assert labels == ["person", "cinto"], f"병합 결과 예상과 다름: {labels}"
    assert merge_shapes(existing, to_labelme(fake, "a.jpg", 100, 80, 0.30))["shapes"][1]["points"] == [[1, 2], [3, 4], [5, 6]]

    # 워크플로 응답: 출력 블록 이름을 모르는 채로 predictions를 찾아낸다
    wf = [{"model_predictions": {"image": {"width": 640, "height": 480},
                                 "predictions": fake}}]
    block = find_predictions(wf)
    assert block and block["predictions"] is fake, "워크플로 응답 파싱 실패"
    assert _img_size(block, "없는파일.jpg") == (640, 480)
    assert find_predictions([{"a": {"b": []}}]) is None, "predictions 없을 때 None이어야 함"
    print("selfcheck ok")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("image_dir", nargs="?", default=IMAGE_DIR, help="라벨링할 폴더(하위 폴더 포함)")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        _selfcheck()
    else:
        main(args.image_dir)
