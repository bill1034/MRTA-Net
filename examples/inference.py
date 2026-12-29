import argparse
from pathlib import Path

import torch

from mrta import MRTANet


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("../deps"))
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--labels", type=int, default=1)
    parser.add_argument("--both-branches", action="store_true")
    args = parser.parse_args()
    if args.labels < 1:
        parser.error("--labels must be positive")

    torch.manual_seed(17)
    weights = args.weights or args.root / "pvt_v2_b2.pth"
    model = MRTANet(args.root, weights, primary_only=not args.both_branches,
                    num_labels=args.labels).eval()
    image = torch.rand(1, 3, 352, 352)
    with torch.inference_mode():
        if args.both_branches:
            for name, branch in model(image).items():
                print(name, [tuple(x.shape) for x in branch["logits"]])
        probability = model.predict(image)
    assert probability.shape == (1, args.labels, 352, 352)
    assert ((probability >= 0) & (probability <= 1)).all()
    print("Foreground probabilities", tuple(probability.shape))


if __name__ == "__main__":
    main()
