#!/usr/bin/env python
"""영상 파일에서 안전벨트 세그멘테이션 확인. best.pt로 추론해 오버레이 영상을 저장한다.

사용: python test_video.py <영상경로> [--weights weights/best.pt]
"""
import argparse
from pathlib import Path

DEFAULT_WEIGHTS = "weights/best.pt"  # 상대경로. 다른 가중치는 --weights로 지정


def run(video_path, weights=DEFAULT_WEIGHTS, conf=0.35, device="mps", show=False):
    from ultralytics import YOLO

    model = YOLO(weights)
    model.predict(source=video_path, conf=conf, device=device, save=True, show=show)
    print(f"저장 위치: {model.predictor.save_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video", help="영상 파일 경로")
    ap.add_argument("--weights", default=DEFAULT_WEIGHTS, help="사용할 .pt 경로 (기본: v5)")
    ap.add_argument("--conf", type=float, default=0.35, help="신뢰도 임계값")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--show", action="store_true", help="추론 중 실시간 창으로 보기")
    args = ap.parse_args()
    run(args.video, args.weights, args.conf, args.device, args.show)
