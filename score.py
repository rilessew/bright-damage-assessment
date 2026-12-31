"""Expand aligned COCO detections into three ranked damage hypotheses."""
import argparse
import json
import math
from pathlib import Path

def expand(detections, probabilities, mode="learned"):
    if mode not in ("learned", "equal", "prior"):
        raise ValueError(mode)
    if len(detections) != len(probabilities):
        raise ValueError("One aligned probability row required per detection")
    for det, row in zip(detections, probabilities):
        if not {"image_id", "score", "segmentation", "category_id"} <= det.keys():
            raise ValueError("Incomplete detection")
        if len(row) != 3 or not all(0 <= x <= 1 for x in row) or not math.isclose(sum(row), 1, abs_tol=1e-5):
            raise ValueError("Invalid class probabilities")
        if not 0 <= det["score"] <= 1:
            raise ValueError("Invalid detector confidence")
        if mode == "equal":
            row = [1/3]*3
        if mode == "prior":
            row = [n/11952 for n in (5976, 2905, 3071)]
        for category, p in enumerate(row, 1):
            yield dict(det, category_id=category, score=float(det["score"])*float(p))

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("detections", "probabilities", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--mode", choices=["learned", "equal", "prior"], default="learned")
    args = parser.parse_args()
    detections = json.loads(args.detections.read_text())
    if args.probabilities.suffix == ".npy":
        import numpy as np
        probs = np.load(args.probabilities, allow_pickle=False).astype(float)
    else:
        probs = json.loads(args.probabilities.read_text())
    result = list(expand(detections, probs, args.mode))
    with args.output.open("x") as stream:
        json.dump(result, stream, allow_nan=False)
