"""Train a binary CNN on local images, or run a synthetic smoke test."""
import argparse
from pathlib import Path
from src.classifier import ROOT, train

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "dataset")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--smoke", action="store_true", help="Generate and train on synthetic shapes, not cats/dogs.")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.epochs is not None and args.epochs < 1):
        parser.error("Epochs and batch size must be positive.")
    data = args.dataset
    output = args.output or ROOT / "artifacts" / ("smoke" if args.smoke else "model")
    if args.smoke:
        from src.demo_data import generate
        data = generate(ROOT / "artifacts" / "smoke_data")
        generate(ROOT / "artifacts" / "smoke_examples", count=2, seed=43)
    try:
        metadata = train(data, output, args.epochs or (3 if args.smoke else 5), args.batch_size, args.smoke)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(f"Saved model, class labels, metrics and charts to {output}")
    print(metadata["scope"])

if __name__ == "__main__":
    main()
