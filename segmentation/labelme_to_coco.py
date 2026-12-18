#!/usr/bin/env python3
"""
X-AnyLabeling/labelme의 '이미지당 json' 사이드카들을 모아 COCO 통합 json 하나로 만든다.
라벨(.json)이 있는 이미지만 포함하므로, 아직 라벨 안 한 이미지는 자동으로 빠진다.

사용법:
  python labelme_to_coco.py [폴더] [-o 출력.json]
  (폴더 생략 시 아래 IMAGE_DIR. 하위 폴더까지 재귀로 json을 찾음)
"""
import os
import json

BASE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "driver_imgs")
IMAGE_DIR = os.path.join(BASE, "train")


def _find_labelme_jsons(root):
    return sorted(os.path.join(dp, f)
                  for dp, _, fs in os.walk(root)
                  for f in fs if f.lower().endswith(".json"))


def _poly_area(pts):
    """shoelace. pts=[[x,y],...]"""
    a = 0.0
    for i in range(len(pts)):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % len(pts)]
        a += x1 * y2 - x2 * y1
    return abs(a) / 2.0


def to_coco(docs):
    """docs=[(file_name, labelme_dict), ...] → COCO dict. 순수 함수라 테스트 가능."""
    cats, cat_id = {}, {}
    images, annotations = [], []
    ann_id = 1
    for img_id, (file_name, d) in enumerate(docs, 1):
        images.append({
            "id": img_id,
            "file_name": file_name,
            "width": int(d.get("imageWidth", 0)),
            "height": int(d.get("imageHeight", 0)),
        })
        for s in d.get("shapes", []):
            if s.get("shape_type") != "polygon":
                continue
            pts = [[float(x), float(y)] for x, y in s["points"]]
            if len(pts) < 3:
                continue
            label = s.get("label", "object")
            if label not in cat_id:
                cat_id[label] = len(cat_id) + 1
                cats[label] = {"id": cat_id[label], "name": label, "supercategory": ""}
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0, y0 = min(xs), min(ys)
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_id[label],
                "segmentation": [[c for p in pts for c in p]],
                "bbox": [x0, y0, max(xs) - x0, max(ys) - y0],
                "area": _poly_area(pts),
                "iscrowd": 0,
            })
            ann_id += 1
    return {
        "images": images,
        "annotations": annotations,
        "categories": sorted(cats.values(), key=lambda c: c["id"]),
    }


def main(image_dir=IMAGE_DIR, out=None):
    out = out or os.path.join(image_dir, "coco_annotations.json")
    docs = []
    for jp in _find_labelme_jsons(image_dir):
        if os.path.abspath(jp) == os.path.abspath(out):
            continue  # 출력 파일 자기 자신은 건너뜀
        try:
            with open(jp, encoding="utf-8") as fp:
                d = json.load(fp)
        except json.JSONDecodeError:
            print(f"건너뜀(깨진 json): {jp}")
            continue
        if "shapes" not in d:
            continue
        file_name = d.get("imagePath") or os.path.splitext(os.path.basename(jp))[0] + ".jpg"
        docs.append((file_name, d))

    coco = to_coco(docs)
    with open(out, "w", encoding="utf-8") as fp:
        json.dump(coco, fp, ensure_ascii=False)
    n_ann = len(coco["annotations"])
    print(f"완료: 이미지 {len(coco['images'])}장, 어노테이션 {n_ann}개, "
          f"클래스 {[c['name'] for c in coco['categories']]} → {out}")


def _selfcheck():
    d = {"imageWidth": 100, "imageHeight": 80, "shapes": [
        {"label": "seat belt", "shape_type": "polygon",
         "points": [[0, 0], [10, 0], [10, 10], [0, 10]]},          # 정사각형, area=100
        {"label": "seat belt", "shape_type": "rectangle", "points": [[0, 0], [1, 1]]},  # polygon 아님 → 제외
    ]}
    coco = to_coco([("a.jpg", d), ("b.jpg", {"imageWidth": 5, "imageHeight": 5, "shapes": []})])
    assert len(coco["images"]) == 2, "이미지 수 오류"
    assert len(coco["annotations"]) == 1, "polygon만 세야 함"
    a = coco["annotations"][0]
    assert a["bbox"] == [0, 0, 10, 10], f"bbox 오류: {a['bbox']}"
    assert a["area"] == 100, f"area 오류: {a['area']}"
    assert a["segmentation"] == [[0, 0, 10, 0, 10, 10, 0, 10]], "segmentation 평탄화 오류"
    assert coco["categories"] == [{"id": 1, "name": "seat belt", "supercategory": ""}]
    print("selfcheck ok")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("image_dir", nargs="?", default=IMAGE_DIR)
    p.add_argument("-o", "--out", default=None, help="출력 json 경로")
    p.add_argument("--selfcheck", action="store_true")
    a = p.parse_args()
    if a.selfcheck:
        _selfcheck()
    else:
        main(a.image_dir, a.out)
