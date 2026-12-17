"""Command-line entry point: python -m auditstem.science train|analyze."""
import argparse
import json

from . import evaluate_model, run_analysis, train_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("train")
    train.add_argument("--data-root", required=True)
    train.add_argument("--split", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--steps", type=int, default=30)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--patch-size", type=int, default=128)
    train.add_argument("--warmup-epochs", type=int)
    train.add_argument("--learning-rate", type=float, default=0.001)
    analyze = sub.add_parser("analyze")
    analyze.add_argument("--image", required=True)
    analyze.add_argument("--output", required=True)
    analyze.add_argument("--fraction", type=float, default=0.2)
    analyze.add_argument("--method", choices=["direct", "reconstruction", "full"], default="direct")
    analyze.add_argument("--checkpoint")
    analyze.add_argument("--annotations")
    evaluate = sub.add_parser("evaluate")
    evaluate.add_argument("--data-root", required=True)
    evaluate.add_argument("--split", required=True)
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--output", required=True)
    evaluate.add_argument("--split-name", choices=["train", "validation", "test"], default="test")
    evaluate.add_argument("--fractions", type=float, nargs="+", default=[0.2, 0.4])
    evaluate.add_argument("--seeds", type=int, nargs="+", default=[125])
    evaluate.add_argument("--methods", nargs="+", choices=["direct", "reconstruction"], default=["direct", "reconstruction"])
    evaluate.add_argument("--allow-confirmation", action="store_true")
    normalized = sub.add_parser("train-normalized")
    normalized.add_argument("--data-root", required=True)
    normalized.add_argument("--split", required=True)
    normalized.add_argument("--initial-checkpoint", required=True)
    normalized.add_argument("--output", required=True)
    normalized.add_argument("--epochs", type=int, default=12)
    normalized.add_argument("--steps", type=int, default=100)
    normalized.add_argument("--batch-size", type=int, default=4)
    normalized.add_argument("--patch-size", type=int, default=128)
    normalized.add_argument("--learning-rate", type=float, default=0.0003)
    normalized.add_argument("--seed", type=int, default=1252026)
    args = parser.parse_args()
    if args.command == "train":
        result = train_model(args.data_root, args.split, args.output, args.epochs,
                             args.steps, args.batch_size, args.patch_size,
                             progress_callback=lambda row: print(json.dumps(row), flush=True),
                             warmup_epochs=args.warmup_epochs, learning_rate=args.learning_rate)
    elif args.command == "train-normalized":
        from .training_v2 import train_normalized_model
        result = train_normalized_model(args.data_root, args.split, args.initial_checkpoint,
                                        args.output, epochs=args.epochs, steps_per_epoch=args.steps,
                                        batch_size=args.batch_size, patch_size=args.patch_size,
                                        learning_rate=args.learning_rate, seed=args.seed,
                                        progress_callback=lambda row: print(json.dumps(row), flush=True))
        result = {k: v for k, v in result.items() if k not in {"candidates", "calibration", "metadata"}}
    elif args.command == "evaluate":
        result = evaluate_model(args.data_root, args.split, args.checkpoint, args.output,
                                split_name=args.split_name, fractions=args.fractions,
                                seeds=args.seeds, methods=args.methods, allow_confirmation=args.allow_confirmation,
                                progress_callback=lambda row: print(json.dumps(row), flush=True))
        result = {k: v for k, v in result.items() if k not in {"cases", "model_metadata"}}
    else:
        result = run_analysis(args.image, args.output, args.fraction, args.method,
                              checkpoint_path=args.checkpoint, annotations_path=args.annotations)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
