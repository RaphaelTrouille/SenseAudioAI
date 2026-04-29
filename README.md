# SenseAudioAI

SenseAudioAI is a music genre classification system trained on the [GTZAN dataset](https://marsyas.info/downloads/data_sets.html). It uses convolutional neural networks — a standard CNN and a custom ResNet variant — to classify 30-second audio clips into 10 genres based on their mel spectrogram representations.

## Overview

Raw audio files are converted into log-scaled mel spectrograms, which are treated as 2D images and fed into a CNN for classification. The system supports training with early stopping, TensorBoard logging, confusion matrix visualization, and checkpoint saving.

**Supported genres:** Blues, Classical, Country, Disco, Hip-hop, Jazz, Metal, Pop, Reggae, Rock.

## Project Structure

```
SenseAudioAI/
├── model.py        # CNN and ResNet model definitions
├── dataset.py      # GTZANDataset — mel spectrogram preprocessing and loading
├── train.py        # Training loop with early stopping and TensorBoard logging
├── evaluate.py     # Loads a saved model and evaluates it on the full dataset
├── analyze.py      # Dataset exploration: spectrograms, feature extraction, cleaning
├── download.py     # CLI script to download and extract the dataset
└── README.md
```

## Requirements

- Python 3.8+
- PyTorch
- librosa
- scikit-learn
- matplotlib / seaborn
- tqdm
- torchsummary
- tensorboard

Install all dependencies:

```bash
pip install -r requirements.txt
```

## Quickstart

### 1. Download the dataset

```bash
python download.py \
  --url https://opihi.cs.uvic.ca/sound/genres.tar.gz \
  --dataset_path gtzan/genres_original \
  --zip_file gtzan.zip
```

### 2. (Optional) Explore and clean the dataset

```python
from analyze import GTZANAnalyzer

analyzer = GTZANAnalyzer("gtzan/genres_original")
analyzer.plot_genre_distribution()
analyzer.clean_dataset()
analyzer.plot_spectrogram("blues.00000.wav")
analyzer.extract_features("blues.00000.wav")
```

### 3. Train the model

```bash
python train.py
```

Training produces:
- `resnet_best_model.pth` — best checkpoint by test accuracy
- `resnet_last_model.pth` — final checkpoint at the end of training
- TensorBoard logs in `runs/`

Monitor training:

```bash
tensorboard --logdir=runs
```

### 4. Evaluate a saved model

```bash
python evaluate.py
```

This loads `resnet_best_model.pth`, runs inference on the full dataset, and saves a confusion matrix to `resnet_confusion_matrix.png`.

## Models

### `GenreClassifierCNN`
A 5-block CNN with batch normalization, max pooling, and dropout. Simple and fast to train.

### `ClassifierResNET`
A ResNet-style model with configurable residual blocks and adaptive average pooling. More robust to overfitting and better suited for deeper feature learning.

Both models accept input tensors of shape `(B, 1, 128, 1293)` corresponding to single-channel mel spectrograms with 128 mel bins and a fixed time length.

## Configuration

Key hyperparameters in `train.py`:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `batch_size` | 64 | Number of samples per training batch |
| `epochs` | 100 | Maximum training epochs |
| `lr` | 0.001 | Adam learning rate |
| `patience` | 5 | Early stopping patience |
| `test_size` | 0.2 | Fraction of data used for testing |

## Contributing

Contributions are welcome. Please open an issue before submitting a pull request for significant changes.