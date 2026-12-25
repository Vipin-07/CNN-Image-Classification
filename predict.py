"""Classify one or more images with a previously trained model."""
import argparse
import json
from pathlib import Path
from src.classifier import ROOT, predict

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="Path(s) to new images")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "artifacts" / "model")
    args = parser.parse_args()
    try:
        print(json.dumps(predict(args.model_dir, args.images), indent=2))
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))

if __name__ == "__main__":
    main()
