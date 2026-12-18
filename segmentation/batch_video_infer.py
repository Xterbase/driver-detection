#!/usr/bin/env python
"""폴더 안 영상을 순서대로 하나씩 추론해 오버레이 결과 영상을 저장한다.

사용: python batch_video_infer.py <입력폴더> <출력폴더> [--weights weights/best.pt]
"""
import argparse
import shutil
from pathlib import Path

DEFAULT_WEIGHTS = "weights/best.pt"  # 상대경로. 다른 가중치는 --weights로 지정


def run(src_dir, out_dir, weights=DEFAULT_WEIGHTS, conf=0.35, device="mps"):
    from ultralytics import YOLO

    src_dir = Path(src_dir)
    out_dir = Path(out_dir)
    videos = sorted(src_dir.glob("*.mp4"))
    if not videos:
        print(f"{src_dir}에 mp4 파일이 없습니다.")
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    model = YOLO(weights)
    for i, video in enumerate(videos, 1):
        print(f"[{i}/{len(videos)}] {video.name}")
        model.predict(
            source=str(video),
            conf=conf,
            device=device,
            save=True,
            project=str(out_dir),
            name="_tmp",
            exist_ok=True,
        )
        save_dir = Path(model.predictor.save_dir)
        shutil.move(str(save_dir / video.name), str(out_dir / video.name))
        shutil.rmtree(save_dir)
    print(f"완료. 저장 위치: {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("src", help="입력 영상 폴더")
    ap.add_argument("out", help="결과 저장 폴더")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS, help="사용할 .pt 경로 (기본: v5)")
    ap.add_argument("--conf", type=float, default=0.35, help="신뢰도 임계값")
    ap.add_argument("--device", default="mps")
    args = ap.parse_args()
    run(args.src, args.out, args.weights, args.conf, args.device)
