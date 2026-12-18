#!/usr/bin/env python3
"""RGB 이미지를 합성 IR-룩으로 변환한다 (그레이스케일 → 감마 0.7 → 비네팅 0.6 → 가우시안 노이즈 σ=10).
세그멘테이션 단계에서 사용한 것과 같은 파이프라인. 재질별 반사율 차이는 재현 못 하는 근사치임에 유의.

사용법:
  python detect/ir_transform.py <입력파일...> --out-dir <출력폴더> [--prefix ir_]
"""
import os
import argparse
import numpy as np
import cv2


def to_ir_look(img_bgr, gamma=0.7, vignette_strength=0.6, noise_sigma=10):
    """BGR 이미지(np.ndarray) → 합성 IR-룩 BGR 이미지. 순수 함수라 테스트 가능."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    gray = np.power(gray, gamma)

    h, w = gray.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cy, cx = h / 2, w / 2
    r = np.sqrt(((yy - cy) / (h / 2)) ** 2 + ((xx - cx) / (w / 2)) ** 2)
    vignette = 1 - vignette_strength * np.clip(r, 0, 1) ** 2
    gray = gray * vignette

    noise = np.random.normal(0, noise_sigma / 255.0, gray.shape).astype(np.float32)
    gray = gray + noise

    gray = np.clip(gray * 255.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def main(files, out_dir, prefix="ir_"):
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for path in files:
        img = cv2.imread(path)
        if img is None:
            print(f"읽기 실패, 건너뜀: {path}")
            continue
        out_path = os.path.join(out_dir, prefix + os.path.basename(path))
        cv2.imwrite(out_path, to_ir_look(img))
        n += 1
    print(f"완료. {n}장 변환 → {out_dir}")


def _selfcheck():
    img = np.full((100, 100, 3), 200, dtype=np.uint8)
    out = to_ir_look(img)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    # 중심부가 가장자리보다 밝아야 함(비네팅)
    center = out[50, 50, 0].astype(int)
    corner = out[2, 2, 0].astype(int)
    assert center > corner, f"비네팅 효과 없음: center={center}, corner={corner}"
    print("selfcheck ok")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*", help="변환할 이미지 파일들")
    parser.add_argument("--out-dir", help="출력 폴더")
    parser.add_argument("--prefix", default="ir_")
    parser.add_argument("--selfcheck", action="store_true")
    args = parser.parse_args()
    if args.selfcheck:
        _selfcheck()
    else:
        main(args.files, args.out_dir, args.prefix)
