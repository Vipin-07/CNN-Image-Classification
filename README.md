# CNN Image Classification

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/) [![TensorFlow](https://img.shields.io/badge/TensorFlow-2.19-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/) [![CNN smoke test](https://github.com/Vipin-07/CNN-Image-Classification/actions/workflows/smoke.yml/badge.svg)](https://github.com/Vipin-07/CNN-Image-Classification/actions/workflows/smoke.yml)

A compact computer vision project by **Vipin Bhardwaj** demonstrating binary image classification with a convolutional neural network (CNN). The pipeline supports training on labeled local images (such as cats and dogs), exporting a model and learning curves, and predicting on new images.

![CNN architecture](docs/architecture.svg)

[Download source ZIP](https://github.com/Vipin-07/CNN-Image-Classification/archive/refs/heads/main.zip) · [Portfolio](https://vipin-07.github.io/Vipin-portfolio/)

## What it demonstrates

- Image resizing and normalization with consistent training and prediction preprocessing.
- Two convolutional blocks with max pooling, global average pooling, and a sigmoid output.
- Reproducible train/validation split with a fixed seed.
- Model export in the portable Keras format, class-label metadata and saved accuracy/loss charts.
- Command-line prediction for custom images without needing the original training dataset.
- A self-contained smoke test using generated circles and squares, with no dataset download required.

## Quick start

Install Python 3.12, then clone or extract the ZIP. A virtual environment is recommended.

```bash
git clone https://github.com/Vipin-07/CNN-Image-Classification.git
cd CNN-Image-Classification
python -m venv .venv
```

Activate: `.venv\Scripts\Activate.ps1` on Windows PowerShell, or `source .venv/bin/activate` on macOS/Linux.

```bash
python -m pip install -r requirements.txt
python main.py --smoke
python -m unittest discover -s tests
```

The smoke test trains a small CNN on generated **shapes**, verifies model export and classification, and writes its learning curves. Its metrics are **not cat/dog accuracy**.

To predict a separately generated demo image:

```bash
python predict.py artifacts/smoke_examples/circles/000.png --model-dir artifacts/smoke
```

## Train on cats and dogs

Add your own licensed images in two separate folders (at least five per class for the split; substantially more for meaningful training).

```text
dataset/
├── cats/
│   ├── cat001.jpg
│   └── ...
└── dogs/
    ├── dog001.jpg
    └── ...
```

```bash
python main.py --epochs 5
python predict.py path/to/a/new_image.jpg
```

Use `--dataset PATH` or `--output PATH` to customize training. Prediction accepts multiple image paths and an optional `--model-dir PATH`. The model returns a class label and a score; scores are not calibrated probabilities.

## Outputs

| Artifact | Purpose |
|---|---|
| `classifier.keras` | Saved trained network |
| `metadata.json` | Ordered class labels, seed and actual training history |
| `training_curves.png` | Training and validation accuracy/loss |

Real training writes these files to `artifacts/model/`. The smoke test writes separate files to `artifacts/smoke/`, so its model never replaces the real one by default.

## Repository structure

```text
.
├── main.py                 # Training entry point
├── predict.py              # Custom-image prediction
├── src/                    # CNN, input pipeline and synthetic demo generator
├── docs/                   # Architecture and original project screenshots
├── tests/                  # End-to-end smoke checks
├── .github/workflows/      # Automated CI
└── requirements.txt
```

## Evaluation and limitations

The original cat/dog dataset and trained weights are not distributed in this repository. A random held-out validation split supports experimentation, but a separate unseen, de-duplicated test set is required to establish real-world performance. No animal-classification accuracy is claimed based on the smoke test. The project can be extended with augmentation, transfer learning, an independent test split and a web interface.

## Contribute

Try the generated-shape smoke test or [help improve the independent test-set evaluation checklist](https://github.com/Vipin-07/CNN-Image-Classification/issues/2).

[Contribution guide](CONTRIBUTING.md) · [Open issues](https://github.com/Vipin-07/CNN-Image-Classification/issues)

If this project has been useful to you, consider starring it on GitHub. Feedback and thoughtful contributions are welcome.

**Vipin Bhardwaj** · [GitHub](https://github.com/Vipin-07) · [Portfolio](https://vipin-07.github.io/Vipin-portfolio/)

## License

The original source code is licensed under the [MIT License](LICENSE) within the explicitly stated code-only scope. Branding, screenshots, datasets, model weights, media, third-party materials and other non-code content are excluded. Third-party components retain their own licenses.
