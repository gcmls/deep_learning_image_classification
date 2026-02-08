# Deep learning image classification

A compact TensorFlow Keras project that trains a CNN on CIFAR 10, exports a SavedModel, and supports simple inference from the command line.

## What this project includes

* Training script with configurable hyperparameters
* Evaluation with accuracy and confusion matrix
* SavedModel export
* Single image prediction CLI
* Smoke tests for model construction

## Quick start

Create a virtual environment and install dependencies.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Train.

```bash
python -m dl_image_classification.cli train --epochs 3 --out-dir artifacts/run1
```

Evaluate.

```bash
python -m dl_image_classification.cli evaluate --run-dir artifacts/run1
```

Predict on an example image.

```bash
python -m dl_image_classification.cli predict --run-dir artifacts/run1 --image-path examples/sample.png
```

Run tests.

```bash
pytest
```

