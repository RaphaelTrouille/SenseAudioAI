"""
Central configuration for SenseAudioAI.
All hyperparameters and paths are defined here so they never need to be
hardcoded or duplicated across training, dataset, and evaluation scripts.
"""

import torch
from dataclasses import dataclass, field


def _detect_device() -> str:
    """Returns the best available device: MPS (Apple Silicon), CUDA, or CPU."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# Number of mel frequency bins used when computing spectrograms.
N_MELS = 128

# Fixed time-frame width for all spectrograms (frames at sr=22050, hop_length=512).
# A 30-second clip at sr=22050 with hop_length=512 produces ~1293 frames.
SPEC_TIME_FRAMES = 1293

# Sample rate used when loading audio files.
SAMPLE_RATE = 22050


@dataclass
class TrainConfig:
    """All hyperparameters needed for a training run."""

    # --- Paths ---
    data_path: str = "Data/genres_original"
    best_model_path: str = "resnet_best_model.pth"
    last_model_path: str = "resnet_last_model.pth"
    norm_stats_path: str = "norm_stats.pt"

    # --- Device ---
    # Auto-detected: MPS on Apple Silicon, CUDA on NVIDIA, CPU as fallback.
    device: str = field(default_factory=_detect_device)
    # pin_memory speeds up CPU->GPU transfers but is not supported on MPS.
    pin_memory: bool = field(default_factory=lambda: torch.cuda.is_available())

    # --- Data ---
    test_size: float = 0.2
    random_seed: int = 42
    batch_size: int = 64
    num_workers: int = 2

    # --- Model ---
    num_classes: int = 10
    resnet_layers: tuple = (2, 2, 2, 2, 2)

    # --- Training ---
    epochs: int = 100
    learning_rate: float = 0.001
    patience: int = 5
    min_delta: float = 0.01

    # --- SpecAugment ---
    freq_mask_param: int = 20   # Max frequency bins to mask
    time_mask_param: int = 80   # Max time frames to mask

    # --- Debug ---
    detect_anomaly: bool = False  # Set True only when debugging NaN/Inf gradients