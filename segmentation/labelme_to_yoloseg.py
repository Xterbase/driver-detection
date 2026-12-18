#!/usr/bin/env python3
"""
labelme JSON 사이드카(.json) → YOLO 세그멘테이션 학습 데이터셋.

X-AnyLabeling에서 검수한 결과를 그대로 읽어서 ultralytics가 바로 먹는 폴더 구조로
만든다. 라벨 이름 표기 흔들림(seat belt / seat-belt)도 여기서 하나로 통일한다.

  python labelme_to_yoloseg.py                  # 기본 경로로 생성
  python labelme_to_yoloseg.py --selfcheck      # 변환 로직 자체 검증

만들어지는 구조 (ultralytics 규약):
  dataset/
    images/train/img_1.jpg   labels/train/img_1.txt
    images/val/img_2.jpg     labels/val/img_2.txt
    data.yaml
이미지는 심볼릭 링크라 4000장을 복사해도 디스크를 더 안 먹는다.
"""
import os
import csv
import json
import argparse

BASE    = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "driver_imgs")
SRC     = os.path.join(BASE, "train")         # 이 아래 모든 .json을 재귀로 수집
OUT     = os.path.join(BASE, "dataset")       # 학습 데이터셋 출력 위치
SUBJECT_CSV = os.path.join(BASE, "driver_imgs_list.csv")  # 운전자별 분할용(없으면 무시)
VAL_RATIO   = 0.2

# 라벨 이름 → 클래스 번호. 표기 흔들림·오타를 여기서 흡수한다.
# 안 쓸 클래스는 줄을 지우면 그 폴리곤은 학습에서 빠진다.
ALIAS = {
    "seat belt":     0,
    "seat-belt":     0,
    "seatbelt":      0,
    "no seat bealt": 1,   # 원본 모델 클래스명의 오타를 그대로 매핑
    "no seat belt":  1,
}
NAMES = ["seat-belt", "no-seat-belt"]  # 클래스 번호 순서대로


def to_yoloseg(doc, alias=ALIAS):
    """labelme 문서 → YOLO-seg 텍스트 줄 리스트. 좌표는 0~1로 정규화·클램프."""
    w, h = doc.get("imageWidth") or 0, doc.get("imageHeight") or 0
    if not (w and h):
        raise ValueError("imageWidth/Height 없음")
    lines, dropped = [], []
    for s in doc.get("shapes", []):
        label = s.get("label", "")
        cid = alias.get(label.strip().lower())
        if cid is None:
            dropped.append(label)
            continue
        pts = s.get("points", [])
        if len(pts) < 3:            # 폴리곤이 아니면 세그멘테이션 학습에 못 씀
            continue
        flat = []
        for x, y in pts:
            flat.append(min(max(x / w, 0.0), 1.0))
            flat.append(min(max(y / h, 0.0), 1.0))
        lines.append(f"{cid} " + " ".join(f"{v:.6f}" for v in flat))
    return lines, dropped


def subject_of(csv_path):
    """이미지 파일명 → 운전자 id. 같은 사람이 train과 val에 동시에 들어가면
    val 점수가 뻥튀기되므로(같은 장면 프레임들이라) 사람 단위로 나눈다."""
    if not os.path.exists(csv_path):
        return {}
    with open(csv_path) as fp:
        return {r["img"]: r["subject"] for r in csv.DictReader(fp)}


def find_pairs(root):
    """(이미지경로, json경로) 목록. json 있는 이미지만 학습에 쓴다."""
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    pairs = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            if not f.lower().endswith(exts):
                continue
            js = os.path.join(dp, os.path.splitext(f)[0] + ".json")
            if os.path.exists(js):
                pairs.append((os.path.join(dp, f), js))
    return sorted(pairs)


def main(src=SRC, out=OUT, val_ratio=VAL_RATIO):
    pairs = find_pairs(src)
    if not pairs:
        print(f"라벨된 이미지 없음: {src}")
        return

    subj = subject_of(SUBJECT_CSV)
    # 운전자 목록을 정렬해 뒤쪽 20%를 val로. 정렬 기준이 고정이라 매번 같은 분할이 나온다.
    people = sorted({subj[os.path.basename(p)] for p, _ in pairs if os.path.basename(p) in subj})
    val_people = set(people[-max(1, int(len(people) * val_ratio)):]) if people else set()

    for split in ("train", "val"):
        for kind in ("images", "labels"):
            os.makedirs(os.path.join(out, kind, split), exist_ok=True)

    seen, stat, unknown = {}, {"train": 0, "val": 0}, {}
    empty = 0
    for img, js in pairs:
        name = os.path.basename(img)
        if name in seen:  # 다른 폴더에 같은 파일명이 있으면 라벨이 섞인다
            raise SystemExit(f"파일명 중복: {name}\n  {seen[name]}\n  {img}")
        seen[name] = img

        with open(js, encoding="utf-8") as fp:
            doc = json.load(fp)
        lines, dropped = to_yoloseg(doc)
        for d in dropped:
            unknown[d] = unknown.get(d, 0) + 1

        person = subj.get(name)
        split = "val" if (person in val_people if person else hash(name) % 5 == 0) else "train"
        stat[split] += 1
        if not lines:
            empty += 1   # 빈 txt = 정답이 '아무것도 없음'인 배경 샘플. 오탐을 줄여준다.

        link = os.path.join(out, "images", split, name)
        if not os.path.lexists(link):
            os.symlink(os.path.abspath(img), link)
        txt = os.path.join(out, "labels", split, os.path.splitext(name)[0] + ".txt")
        with open(txt, "w") as fp:
            fp.write("\n".join(lines) + ("\n" if lines else ""))

    yaml = os.path.join(out, "data.yaml")
    with open(yaml, "w", encoding="utf-8") as fp:
        fp.write(f"path: {os.path.abspath(out)}\ntrain: images/train\nval: images/val\n\nnames:\n")
        fp.writelines(f"  {i}: {n}\n" for i, n in enumerate(NAMES))

    print(f"train {stat['train']}장 / val {stat['val']}장 (빈 라벨 {empty}장은 배경 샘플로 유지)")
    if people:
        print(f"운전자 {len(people)}명 중 {len(val_people)}명을 val로 분리: {sorted(val_people)}")
    if unknown:
        print(f"ALIAS에 없어서 버린 라벨: {unknown}")
    print(f"\n생성됨: {yaml}")


def _selfcheck():
    doc = {"imageWidth": 100, "imageHeight": 50, "shapes": [
        {"label": "Seat Belt", "points": [[10, 5], [90, 5], [90, 45]]},   # 대소문자·공백 흡수
        {"label": "no seat bealt", "points": [[0, 0], [200, -10], [50, 25]]},  # 범위 밖 → 클램프
        {"label": "car", "points": [[1, 1], [2, 2], [3, 3]]},             # ALIAS 없음 → 버림
        {"label": "seat belt", "points": [[1, 1], [2, 2]]},               # 2점 → 폴리곤 아님
    ]}
    lines, dropped = to_yoloseg(doc)
    assert len(lines) == 2, f"줄 수 예상과 다름: {lines}"
    assert lines[0].startswith("0 0.100000 0.100000 0.900000 0.100000"), lines[0]
    assert lines[1].startswith("1 "), lines[1]
    vals = [float(v) for v in lines[1].split()[1:]]
    assert all(0.0 <= v <= 1.0 for v in vals), f"정규화 범위 벗어남: {vals}"
    assert dropped == ["car"], dropped

    empty, _ = to_yoloseg({"imageWidth": 10, "imageHeight": 10, "shapes": []})
    assert empty == [], "빈 라벨은 빈 리스트여야 배경 샘플이 된다"
    print("selfcheck ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default=SRC, help="labelme json이 있는 폴더(재귀)")
    ap.add_argument("--out", default=OUT, help="데이터셋 출력 폴더")
    ap.add_argument("--val-ratio", type=float, default=VAL_RATIO)
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    _selfcheck() if a.selfcheck else main(a.src, a.out, a.val_ratio)
