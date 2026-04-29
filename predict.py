"""
Inference script for SenseAudioAI.
Predicts the music genre of a single .wav file using a trained model.

Usage:
    python predict.py path/to/audio.wav
    python predict.py path/to/audio.wav --model resnet_best_model.pth
    python predict.py path/to/audio.wav --top 3
"""

import argparse
import torch
import torch.nn.functional as F
import librosa
import numpy as np

from model import ClassifierResNET, ResidualBlock
from dataset import pad_or_truncate
from config import TrainConfig, N_MELS, SPEC_TIME_FRAMES, SAMPLE_RATE

# The 10 GTZAN genres in sorted order — must match the order used during training.
GENRES = ['blues', 'classical', 'country', 'disco', 'hiphop',
          'jazz', 'metal', 'pop', 'reggae', 'rock']


def load_model(model_path: str, num_classes: int, device: torch.device):
    """
    Loads a trained ClassifierResNET from a checkpoint file.

    Args:
        model_path (str): Path to the saved .pth state dict.
        num_classes (int): Number of output classes.
        device (torch.device): Device to load the model onto.

    Returns:
        nn.Module: Loaded model in evaluation mode.
    """
    cfg = TrainConfig()
    model = ClassifierResNET(
        block=ResidualBlock,
        layers=list(cfg.resnet_layers),
        num_classes=num_classes,
    )
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def preprocess(file_path: str, mean: float, std: float) -> torch.Tensor:
    """
    Loads a .wav file and converts it to a normalized mel spectrogram tensor.
    Applies the same preprocessing pipeline used during training.

    Args:
        file_path (str): Path to the .wav audio file.
        mean (float): Global mean used for normalization (from norm_stats.pt).
        std (float): Global std used for normalization (from norm_stats.pt).

    Returns:
        torch.Tensor: Preprocessed tensor of shape (1, 1, N_MELS, SPEC_TIME_FRAMES).
    """
    waveform, sr = librosa.load(file_path, sr=SAMPLE_RATE)

    mel_spec = librosa.feature.melspectrogram(y=waveform, sr=sr, n_mels=N_MELS)
    mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
    mel_spec = torch.tensor(mel_spec, dtype=torch.float32).unsqueeze(0)
    mel_spec = pad_or_truncate(mel_spec)
    mel_spec = (mel_spec - mean) / (std + 1e-8)

    return mel_spec.unsqueeze(0)  # Add batch dimension -> (1, 1, H, W)


def predict(file_path: str, model_path: str, top_k: int = 1):
    """
    Runs inference on a single audio file and prints the predicted genre(s).

    Args:
        file_path (str): Path to the input .wav file.
        model_path (str): Path to the trained model checkpoint.
        top_k (int): Number of top predictions to display.
    """
    cfg = TrainConfig()
    device = torch.device(cfg.device)

    # Load normalization stats saved during training
    if not __import__('os').path.exists(cfg.norm_stats_path):
        raise FileNotFoundError(
            f"Normalization stats not found at '{cfg.norm_stats_path}'. "
            "Run train.py first to generate them."
        )
    stats = torch.load(cfg.norm_stats_path, map_location="cpu")
    mean, std = stats["mean"].item(), stats["std"].item()

    print(f"Loading model from '{model_path}' on {cfg.device}...")
    model = load_model(model_path, num_classes=len(GENRES), device=device)

    print(f"Processing '{file_path}'...")
    tensor = preprocess(file_path, mean, std).to(device)

    with torch.no_grad():
        logits = model(tensor)                          # (1, num_classes)
        probabilities = F.softmax(logits, dim=1)[0]    # (num_classes,)

    top_probs, top_indices = torch.topk(probabilities, k=min(top_k, len(GENRES)))

    print(f"\nPrediction for: {file_path}")
    print("-" * 40)
    for rank, (idx, prob) in enumerate(zip(top_indices.tolist(), top_probs.tolist()), start=1):
        marker = "<-- predicted" if rank == 1 else ""
        print(f"  {rank}. {GENRES[idx]:<12}  {prob * 100:.1f}%  {marker}")
    print("-" * 40)

    return GENRES[top_indices[0].item()], top_probs[0].item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict the music genre of a .wav file.")
    parser.add_argument("file", type=str, help="Path to the input .wav audio file.")
    parser.add_argument(
        "--model", type=str, default="resnet_best_model.pth",
        help="Path to the model checkpoint (default: resnet_best_model.pth)."
    )
    parser.add_argument(
        "--top", type=int, default=1,
        help="Number of top genre predictions to display (default: 1)."
    )
    args = parser.parse_args()

    predict(file_path=args.file, model_path=args.model, top_k=args.top)