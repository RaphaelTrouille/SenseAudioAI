import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, confusion_matrix
from torch.utils.data import DataLoader
from model import ClassifierResNET, ResidualBlock
from dataset import GTZANDataset
from config import TrainConfig

cfg = TrainConfig()
CONF_MATRIX_PATH = "resnet_confusion_matrix.png"


def load_model(model_path, num_classes):
    """
    Loads a trained ClassifierResNET from a checkpoint file.

    Args:
        model_path (str): Path to the saved .pth state dict.
        num_classes (int): Number of output classes the model was trained with.

    Returns:
        nn.Module: Loaded model in evaluation mode.
    """
    model = ClassifierResNET(block=ResidualBlock, layers=list(cfg.resnet_layers), num_classes=num_classes)
    model.load_state_dict(torch.load(model_path, map_location=torch.device(cfg.device)))
    model.eval()
    return model


def evaluate(model, test_loader):
    """
    Runs inference on the full test set.

    Args:
        model (nn.Module): The model to evaluate.
        test_loader (DataLoader): DataLoader for the evaluation set.

    Returns:
        tuple: (all_labels, all_preds) — lists of ground-truth and predicted class indices.
    """
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            outputs = model(inputs).to(cfg.device)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy: {accuracy:.4f}")
    return all_labels, all_preds


def plot_confusion_matrix(labels, preds, classes, save_path):
    """
    Plots and saves a confusion matrix.

    Args:
        labels (list): Ground-truth class indices.
        preds (list): Predicted class indices.
        classes (list[str]): Class names for axis labeling.
        save_path (str): File path to save the image.
    """
    cm = confusion_matrix(labels, preds)
    plt.figure(figsize=(10, 7))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=classes, yticklabels=classes, cmap='Blues')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.title('Confusion Matrix')
    plt.tight_layout()
    plt.savefig(save_path)
    plt.show()


if __name__ == "__main__":
    # Load normalization stats saved during training — must match the training split
    import os
    if not os.path.exists(cfg.norm_stats_path):
        raise FileNotFoundError(
            f"Normalization stats not found at '{cfg.norm_stats_path}'. "
            "Run train.py first to generate them."
        )
    stats = torch.load(cfg.norm_stats_path)
    mean, std = stats["mean"], stats["std"]

    dataset = GTZANDataset(dataset_path=cfg.data_path, mean=mean, std=std)
    test_loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=False,
                             num_workers=cfg.num_workers)

    model = load_model(cfg.best_model_path, num_classes=len(dataset.genres))

    labels, preds = evaluate(model, test_loader)

    plot_confusion_matrix(labels, preds, dataset.genres, CONF_MATRIX_PATH)
    print(f"Confusion matrix saved to '{CONF_MATRIX_PATH}'")