import os
import librosa
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from tqdm import tqdm
from config import N_MELS, SPEC_TIME_FRAMES, SAMPLE_RATE


def pad_or_truncate(tensor, target_length=SPEC_TIME_FRAMES):
    """
    Adjusts the last dimension of a tensor to a fixed target length.
    Pads with zeros on the right if shorter, truncates if longer.

    Args:
        tensor (torch.Tensor): Input tensor of shape (C, H, W).
        target_length (int): Target size for the last dimension (W).

    Returns:
        torch.Tensor: Tensor of shape (C, H, target_length).
    """
    _, _h, w = tensor.shape

    if w < target_length:
        tensor = torch.nn.functional.pad(tensor, (0, target_length - w))
    elif w > target_length:
        tensor = tensor[:, :, :target_length]

    return tensor


def compute_norm_stats(dataset):
    """
    Computes the mean and standard deviation of mel spectrograms across a dataset.
    These statistics should be computed on the training split only, then saved
    and reused for the test split and at inference time.

    Args:
        dataset: A GTZANDataset instance (or any dataset returning (spectrogram, label) pairs).

    Returns:
        tuple: (mean, std) as scalar float tensors.
    """
    print("Computing normalization statistics on training set...")
    all_specs = []
    for i in tqdm(range(len(dataset))):
        spec, _ = dataset[i]
        all_specs.append(spec)

    stacked = torch.stack(all_specs)       # (N, 1, H, W)
    mean = stacked.mean()
    std = stacked.std()
    print(f"Normalization stats: mean={mean:.4f}, std={std:.4f}")
    return mean, std


class GTZANDataset(Dataset):
    """
    PyTorch Dataset for the GTZAN music genre classification dataset.
    Loads .wav files, computes log-scaled mel spectrograms, and returns
    fixed-length tensors suitable for CNN input.

    Supports optional normalization (mean/std) and an arbitrary transform
    pipeline (e.g. SpecAugment) applied after normalization.

    Directory structure expected:
        dataset_path/
            blues/
                blues.00000.wav
                ...
            classical/
                ...
    """

    def __init__(self, dataset_path, transform=None, mean=None, std=None):
        """
        Args:
            dataset_path (str): Path to the root directory of the GTZAN dataset.
            transform (callable, optional): Transform applied after normalization
                (e.g. SpecAugment for training augmentation).
            mean (float or None): Global mean for normalization. If None, no normalization is applied.
            std (float or None): Global std for normalization. If None, no normalization is applied.
        """
        self.dataset_path = dataset_path
        self.transform = transform
        self.mean = mean
        self.std = std
        self.data = []
        self.labels = []
        self.genres = sorted(os.listdir(dataset_path))
        self.genre_to_idx = {genre: i for i, genre in enumerate(self.genres)}

        for genre in self.genres:
            genre_path = os.path.join(dataset_path, genre)
            if os.path.isdir(genre_path):
                for file in sorted(os.listdir(genre_path)):
                    if file.endswith('.wav'):
                        self.data.append(os.path.join(genre_path, file))
                        self.labels.append(self.genre_to_idx[genre])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        """
        Loads an audio file and returns its processed mel spectrogram as a tensor.

        Processing steps:
            1. Load waveform at a fixed sample rate.
            2. Compute log-scaled mel spectrogram.
            3. Pad or truncate to a fixed time length.
            4. Normalize using global mean/std (if provided).
            5. Apply optional transform (e.g. SpecAugment).

        Args:
            idx (int): Index of the sample.

        Returns:
            tuple: (mel_spec, label) where mel_spec is a float32 tensor of shape
                   (1, N_MELS, SPEC_TIME_FRAMES) and label is an integer class index.
        """
        file_path = self.data[idx]
        label = self.labels[idx]

        waveform, sr = librosa.load(file_path, sr=SAMPLE_RATE)

        mel_spec = librosa.feature.melspectrogram(y=waveform, sr=sr, n_mels=N_MELS)
        mel_spec = librosa.power_to_db(mel_spec, ref=np.max)
        mel_spec = torch.tensor(mel_spec, dtype=torch.float32).unsqueeze(0)
        mel_spec = pad_or_truncate(mel_spec)

        # Global normalization: stabilizes training by centering and scaling inputs
        if self.mean is not None and self.std is not None:
            mel_spec = (mel_spec - self.mean) / (self.std + 1e-8)

        if self.transform:
            mel_spec = self.transform(mel_spec)

        return mel_spec, label


class SpecAugment(nn.Module):
    """
    SpecAugment data augmentation for mel spectrograms (Park et al., 2019).
    Randomly masks contiguous bands of frequency bins and time frames with zeros.
    Applied only during training to improve generalization on small datasets.

    Reference: https://arxiv.org/abs/1904.08779
    """

    def __init__(self, freq_mask_param=20, time_mask_param=80):
        """
        Args:
            freq_mask_param (int): Maximum number of consecutive frequency bins to mask.
            time_mask_param (int): Maximum number of consecutive time frames to mask.
        """
        super(SpecAugment, self).__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): Mel spectrogram of shape (1, F, T).

        Returns:
            torch.Tensor: Augmented spectrogram with the same shape.
        """
        _, freq_bins, time_frames = x.shape

        # Frequency masking: zero out a random band of frequency bins
        f = torch.randint(0, self.freq_mask_param + 1, (1,)).item()
        f0 = torch.randint(0, max(1, freq_bins - f), (1,)).item()
        x[:, f0:f0 + f, :] = 0.0

        # Time masking: zero out a random band of time frames
        t = torch.randint(0, self.time_mask_param + 1, (1,)).item()
        t0 = torch.randint(0, max(1, time_frames - t), (1,)).item()
        x[:, :, t0:t0 + t] = 0.0

        return x