from __future__ import annotations

import argparse
import json

from .train import TrainConfig, train
from .evaluate import evaluate
from .predict import predict


def cmd_train(args: argparse.Namespace) -> int:
    cfg = TrainConfig(batch_size=args.batch_size, epochs=args.epochs, learning_rate=args.learning_rate, out_dir=args.out_dir)
    metrics = train(cfg)
    print(json.dumps(metrics, indent=2))
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    metrics = evaluate(args.run_dir)
    print(json.dumps(metrics, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    out = predict(args.run_dir, args.image_path)
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="dl_image_classification")
    sub = p.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--out-dir", required=True)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--batch-size", type=int, default=64)
    t.add_argument("--learning-rate", type=float, default=1e-3)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate")
    e.add_argument("--run-dir", required=True)
    e.set_defaults(func=cmd_evaluate)

    pr = sub.add_parser("predict")
    pr.add_argument("--run-dir", required=True)
    pr.add_argument("--image-path", required=True)
    pr.set_defaults(func=cmd_predict)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
