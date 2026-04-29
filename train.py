from model import ClassifierResNET, ResidualBlock
from dataset import GTZANDataset, SpecAugment, compute_norm_stats
from config import TrainConfig
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import os


class EarlyStopper:
    """Stops training if validation loss does not improve after a given number of epochs."""

    def __init__(self, patience=5, min_delta=0.01):
        """
        Args:
            patience (int): Number of epochs with no improvement before stopping.
            min_delta (float): Minimum change in loss to qualify as an improvement.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float('inf')
        self.counter = 0

    def should_stop(self, loss: float) -> bool:
        """
        Args:
            loss (float): Current validation loss.

        Returns:
            bool: True if training should stop, False otherwise.
        """
        if loss < self.best_loss - self.min_delta:
            self.best_loss = loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


def make_stratified_splits(dataset, test_size=0.2, random_seed=42):
    """
    Splits a GTZANDataset into stratified train and test subsets.
    Stratification ensures each genre is proportionally represented in both splits,
    which is important for small, balanced datasets like GTZAN.

    Args:
        dataset (GTZANDataset): The full dataset to split.
        test_size (float): Fraction of data to use for the test set.
        random_seed (int): Random seed for reproducibility.

    Returns:
        tuple: (train_subset, test_subset) as torch Subset objects.
    """
    indices = list(range(len(dataset)))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_seed,
        stratify=dataset.labels,
    )
    return Subset(dataset, train_idx), Subset(dataset, test_idx)


def train(model, train_loader, test_loader, criterion, optimizer, cfg: TrainConfig):
    """
    Full training loop with device support, early stopping, LR scheduling,
    TensorBoard logging, and model checkpointing.

    Args:
        model (nn.Module): The neural network to train (already moved to device).
        train_loader (DataLoader): DataLoader for the training set.
        test_loader (DataLoader): DataLoader for the test set.
        criterion: Loss function (e.g. CrossEntropyLoss).
        optimizer: Optimizer (e.g. Adam).
        cfg (TrainConfig): Training configuration dataclass.
    """
    device = torch.device(cfg.device)
    writer = SummaryWriter()
    early_stopper = EarlyStopper(patience=cfg.patience, min_delta=cfg.min_delta)

    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3
    )

    if cfg.detect_anomaly:
        torch.autograd.set_detect_anomaly(True)

    best_acc = 0.0

    for epoch in range(cfg.epochs):
        print(f"\nEpoch {epoch + 1}/{cfg.epochs}")
        model.train()
        running_loss = 0.0
        all_preds, all_labels = [], []

        for batch_idx, (inputs, labels) in enumerate(tqdm(train_loader, desc="Training")):
            # Move batch to the target device (MPS / CUDA / CPU)
            inputs, labels = inputs.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels.long())
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            if batch_idx % 10 == 0:
                step = epoch * len(train_loader) + batch_idx
                writer.add_scalar("Loss/train_batch", loss.item(), step)
                writer.add_scalar("Accuracy/train_batch", accuracy_score(all_labels, all_preds), step)

        epoch_loss = running_loss / len(train_loader)
        epoch_acc = accuracy_score(all_labels, all_preds)
        print(f"Train | Loss: {epoch_loss:.4f}  Accuracy: {epoch_acc:.4f}")
        writer.add_scalar("Loss/train_epoch", epoch_loss, epoch)
        writer.add_scalar("Accuracy/train_epoch", epoch_acc, epoch)

        test_loss, test_labels, test_preds = evaluate(model, test_loader, criterion, device)
        test_acc = accuracy_score(test_labels, test_preds)
        report = classification_report(test_labels, test_preds, output_dict=True)

        print(f"Test  | Loss: {test_loss:.4f}  Accuracy: {test_acc:.4f}  "
              f"F1: {report['weighted avg']['f1-score']:.4f}")

        writer.add_scalar("Loss/test", test_loss, epoch)
        writer.add_scalar("Accuracy/test", test_acc, epoch)
        writer.add_scalar("Precision/test", report["weighted avg"]["precision"], epoch)
        writer.add_scalar("Recall/test", report["weighted avg"]["recall"], epoch)
        writer.add_scalar("F1/test", report["weighted avg"]["f1-score"], epoch)
        writer.add_scalar("LR", optimizer.param_groups[0]['lr'], epoch)

        prev_lr = optimizer.param_groups[0]['lr']
        scheduler.step(test_loss)
        new_lr = optimizer.param_groups[0]['lr']
        if new_lr != prev_lr:
            print(f"Learning rate reduced: {prev_lr:.6f} -> {new_lr:.6f}")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), cfg.best_model_path)
            print(f"Best model saved: '{cfg.best_model_path}' (accuracy: {best_acc:.4f})")

        if early_stopper.should_stop(test_loss):
            print("Early stopping triggered.")
            break

    torch.save(model.state_dict(), cfg.last_model_path)
    print(f"Last model saved: '{cfg.last_model_path}'")
    writer.close()


def evaluate(model, data_loader, criterion, device):
    """
    Runs a full evaluation pass over a DataLoader on the given device.

    Args:
        model (nn.Module): The model to evaluate.
        data_loader (DataLoader): DataLoader for the evaluation set.
        criterion: Loss function.
        device (torch.device): Device to run inference on.

    Returns:
        tuple: (avg_loss, all_labels, all_preds)
    """
    model.eval()
    total_loss = 0.0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, labels.long())
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    return total_loss / len(data_loader), all_labels, all_preds


def plot_confusion_matrix(labels, preds, classes, epoch, save_dir="conf_matrices_resnet"):
    """
    Plots and saves a confusion matrix. Keeps only the 3 most recent files.

    Args:
        labels (list): Ground-truth class indices.
        preds (list): Predicted class indices.
        classes (list[str]): Class names for axis labels.
        epoch (int or str): Epoch identifier used in the filename.
        save_dir (str): Directory to save confusion matrix images.
    """
    os.makedirs(save_dir, exist_ok=True)

    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title(f'Confusion Matrix - Epoch {epoch}')
    plt.tight_layout()

    filename = os.path.join(save_dir, f"conf_matrix_epoch_{epoch}.png")
    plt.savefig(filename)
    plt.close()
    print(f"Confusion matrix saved: {filename}")

    all_files = sorted(os.listdir(save_dir))
    files_to_keep = set(all_files[-3:])
    for f in all_files:
        if f not in files_to_keep:
            os.remove(os.path.join(save_dir, f))


if __name__ == '__main__':
    cfg = TrainConfig()
    print(f"Using device: {cfg.device}")

    # --- Dataset and splits ---
    base_dataset = GTZANDataset(dataset_path=cfg.data_path)
    train_subset, test_subset = make_stratified_splits(
        base_dataset, test_size=cfg.test_size, random_seed=cfg.random_seed
    )

    # Compute or load normalization stats from the training split only
    if os.path.exists(cfg.norm_stats_path):
        stats = torch.load(cfg.norm_stats_path)
        mean, std = stats["mean"], stats["std"]
        print(f"Loaded normalization stats: mean={mean:.4f}, std={std:.4f}")
    else:
        mean, std = compute_norm_stats(train_subset)
        torch.save({"mean": mean, "std": std}, cfg.norm_stats_path)

    # Training set: normalization + SpecAugment
    # Test set: normalization only (no augmentation at eval time)
    train_aug = SpecAugment(freq_mask_param=cfg.freq_mask_param, time_mask_param=cfg.time_mask_param)
    train_dataset = GTZANDataset(cfg.data_path, transform=train_aug, mean=mean, std=std)
    test_dataset  = GTZANDataset(cfg.data_path, mean=mean, std=std)

    train_data = Subset(train_dataset, train_subset.indices)
    test_data  = Subset(test_dataset,  test_subset.indices)

    train_loader = DataLoader(train_data, batch_size=cfg.batch_size, shuffle=True,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)
    test_loader  = DataLoader(test_data,  batch_size=cfg.batch_size, shuffle=False,
                              num_workers=cfg.num_workers, pin_memory=cfg.pin_memory)

    # --- Model, loss, optimizer ---
    device = torch.device(cfg.device)
    model = ClassifierResNET(ResidualBlock, list(cfg.resnet_layers), num_classes=cfg.num_classes)
    model = model.to(device)  # Move model to MPS / CUDA / CPU
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate)

    train(model, train_loader, test_loader, criterion, optimizer, cfg)

    print("Training complete.")