import os
import librosa
import librosa.display
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import audioread
import IPython.display as ipd

from tqdm import tqdm


class GTZANAnalyzer:
    """
    Utility class for exploring and analyzing the GTZAN music genre dataset.
    Provides methods for dataset statistics, audio playback, spectrogram visualization,
    feature extraction, and corrupt file removal.
    """

    def __init__(self, dataset_path="Data/genres_original"):
        """
        Args:
            dataset_path (str): Path to the root directory of the GTZAN dataset.
        """
        self.dataset_path = dataset_path
        self.df = self._load_metadata()

    def _load_metadata(self):
        """
        Scans the dataset directory and builds a DataFrame with file metadata.

        Returns:
            pd.DataFrame: DataFrame with columns ['filename', 'genre', 'filepath'].
        """
        data = []
        genres = os.listdir(self.dataset_path)
        for genre in genres:
            genre_path = os.path.join(self.dataset_path, genre)
            if os.path.isdir(genre_path):
                for file in os.listdir(genre_path):
                    if file.endswith('.wav'):
                        data.append({
                            "filename": file,
                            "genre": genre,
                            "filepath": os.path.join(genre_path, file)
                        })
        return pd.DataFrame(data)

    def plot_genre_distribution(self):
        """Plots the number of audio samples per genre as a horizontal bar chart."""
        plt.figure(figsize=(10, 5))
        sns.countplot(
            y=self.df["genre"],
            order=self.df["genre"].value_counts().index,
            palette="pastel",
            hue=self.df["genre"],
            legend=False
        )
        plt.xlabel("Number of samples")
        plt.ylabel("Music genre")
        plt.title("Genre distribution - GTZAN dataset")
        plt.tight_layout()
        plt.show()

    def play_random_sample(self):
        """
        Selects and returns a random audio sample for playback in a notebook.

        Returns:
            IPython.display.Audio: Audio player widget for the selected sample.
        """
        sample = self.df.sample(1).iloc[0]
        print(f"Playing: {sample['filename']} ({sample['genre']})")
        return ipd.Audio(sample['filepath'])

    def plot_spectrogram(self, filename):
        """
        Plots the log-scaled mel spectrogram for a given audio file.

        Args:
            filename (str): Name of the file (e.g., 'blues.00000.wav').
        """
        file_path = self.df[self.df['filename'] == filename]['filepath'].values[0]
        y, sr = librosa.load(file_path, sr=None)

        S = librosa.feature.melspectrogram(y=y, sr=sr)
        S_dB = librosa.power_to_db(S, ref=np.max)

        plt.figure(figsize=(10, 5))
        librosa.display.specshow(S_dB, sr=sr, x_axis="time", y_axis="mel")
        plt.colorbar(format="%+2.0f dB")
        plt.title(f"Mel spectrogram: {filename}")
        plt.tight_layout()
        plt.show()

    def extract_features(self, filename, plot=True):
        """
        Extracts and optionally plots standard audio features for a given file.

        Features computed:
            - MFCCs: Mel-frequency cepstral coefficients (timbral texture).
            - Chroma: Pitch class energy distribution (harmonic content).
            - Spectral contrast: Energy difference between spectral peaks and valleys.
            - Zero-crossing rate: Rate at which the signal crosses zero (useful for onset detection).
            - RMS energy: Root mean square energy (overall loudness).

        Args:
            filename (str): Name of the audio file to analyze.
            plot (bool): Whether to display feature plots. Default is True.

        Returns:
            dict: Dictionary containing each feature as a numpy array.
        """
        file_path = self.df[self.df["filename"] == filename]["filepath"].values[0]
        y, sr = librosa.load(file_path, sr=None)

        mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        spectral_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        zero_crossing_rate = librosa.feature.zero_crossing_rate(y)
        rms = librosa.feature.rms(y=y)

        if plot:
            plt.figure(figsize=(12, 8))

            plt.subplot(3, 2, 1)
            librosa.display.specshow(mfccs, x_axis='time')
            plt.colorbar()
            plt.title("MFCCs")

            plt.subplot(3, 2, 2)
            librosa.display.specshow(chroma, x_axis='time', y_axis='chroma')
            plt.colorbar()
            plt.title("Chroma")

            plt.subplot(3, 2, 3)
            plt.plot(spectral_contrast.mean(axis=1))
            plt.title("Spectral contrast")

            plt.subplot(3, 2, 4)
            plt.plot(zero_crossing_rate[0])
            plt.title("Zero-crossing rate")

            plt.subplot(3, 2, 5)
            plt.plot(rms[0])
            plt.title("RMS energy")

            plt.tight_layout()
            plt.show()

        return {
            "mfccs": mfccs,
            "chroma": chroma,
            "spectral_contrast": spectral_contrast,
            "zero_crossing_rate": zero_crossing_rate,
            "rms": rms
        }

    def clean_dataset(self):
        """
        Scans the dataset for corrupted audio files and removes them.
        A file is considered corrupted if librosa fails to load it
        due to a missing audio backend.
        """
        genres = os.listdir(self.dataset_path)
        for genre in tqdm(genres, desc="Cleaning dataset"):
            genre_path = os.path.join(self.dataset_path, genre)
            if os.path.isdir(genre_path):
                for file in os.listdir(genre_path):
                    if file.endswith('.wav'):
                        file_path = os.path.join(genre_path, file)
                        try:
                            librosa.load(file_path)
                        except audioread.exceptions.NoBackendError:
                            print(f"Corrupted file removed: {file}")
                            os.remove(file_path)


if __name__ == "__main__":
    analyzer = GTZANAnalyzer()
    analyzer.clean_dataset()
    analyzer.plot_genre_distribution()
    #analyzer.extract_features("blues.00000.wav")