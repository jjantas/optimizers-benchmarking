import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from typing import Dict, Any, List
from models.models import ScalableResNet, count_parameters

def show_images(images: torch.Tensor, labels: list, classes: List[str], title: str) -> None:
    """
    Displays two images with their corresponding labels.
    Args:
        images: Tensor of images to display.
        labels: List of labels corresponding to the images.
        classes: List of class names.
        title: Title for the plot.
    """
    images = images[:2].cpu()

    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])

    fig, axes = plt.subplots(1, 2, figsize=(6, 3))
    for i in range(2):
        img = images[i].permute(1, 2, 0).numpy()
        img = std * img + mean
        img = np.clip(img, 0, 1)

        axes[i].imshow(img)
        axes[i].set_title(classes[labels[i]])
        axes[i].axis("off")

    plt.suptitle(title)
    plt.show()

def plot_extended(histories: Dict[str, Any], title_prefix: str = "") -> None:
    """
    Plots Validation Accuracy, Loss, and Time per Epoch.
    Args:
        histories: Dictionary with training histories.
        title_prefix: Prefix for the plot titles.
    """
    epochs = len(next(iter(histories.values()))["val_acc"])
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for name, h in histories.items():
        axes[0].plot(range(1, epochs+1), h["val_acc"], label=name)
    axes[0].set_title(f"{title_prefix} Val Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy (%)")
    axes[0].legend()
    axes[0].grid(True)

    for name, h in histories.items():
        axes[1].plot(range(1, epochs+1), h["val_loss"], label=name)
    axes[1].set_title(f"{title_prefix} Val Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True)

    for name, h in histories.items():
        axes[2].plot(range(1, epochs+1), h["epoch_time"], label=name)
    axes[2].set_title(f"{title_prefix} Time per Epoch")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Time (s)")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.show()

def plot_metrics_curves(history: Dict[str, Any], epochs: int, num_classes: int) -> None:
    """
    Plots Accuracy and Loss grids separated by network scale.
    Args:
        history: Dictionary containing training histories.
        epochs: Number of training epochs.
        num_classes: Number of output classes.
    """
    sns.set_style("whitegrid")
    
    scales = sorted(list(set(d['scale'] for d in history.values())))
    n_cols = len(scales)
    
    fig, axes = plt.subplots(2, n_cols, figsize=(6 * n_cols, 10))
    if n_cols == 1: axes = np.array([[axes[0]], [axes[1]]])

    for i, scale in enumerate(scales):
        temp_model = ScalableResNet(num_classes=num_classes, width_mult=scale)
        n_params = count_parameters(temp_model)
        l1, l2, l3 = int(16*scale), int(32*scale), int(64*scale)
        title = f"Size {scale}x: {l1}-{l2}-{l3} filters\n({int(n_params/1000)}k params)"
        
        ax_acc = axes[0, i]
        for data in history.values():
            if data['scale'] == scale:
                label = f"{data['optimizer']}\n({data['params_str']})"
                ax_acc.plot(range(1, epochs+1), data['acc_history'], marker='o', markersize=4, label=label)
        ax_acc.set_title(title, fontsize=12, fontweight='bold')
        ax_acc.set_ylabel("Val Accuracy (%)")
        ax_acc.grid(True)
        ax_acc.legend(fontsize=9)

        ax_loss = axes[1, i]
        for data in history.values():
            if data['scale'] == scale:
                label = f"{data['optimizer']}"
                ax_loss.plot(range(1, epochs+1), data['loss_history'], marker='x', markersize=4, linestyle='--', label=label)
        ax_loss.set_title("Training Loss")
        ax_loss.set_ylabel("Loss")
        ax_loss.grid(True)

    plt.tight_layout()
    plt.show()

def plot_scaling_structure(df: pd.DataFrame) -> None:
    """
    Plots Bar charts comparing Accuracy and Time across scales.
    Args:
        df: DataFrame containing 'Label', 'Accuracy', 'Time', and 'Optimizer'
    """
    sns.set_style("whitegrid")
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    sns.barplot(data=df, x="Label", y="Accuracy", hue="Optimizer", palette="viridis", ax=axes[0])
    axes[0].set_title("Accuracy vs Network Size")
    axes[0].set_ylim(bottom=max(0, df["Accuracy"].min() - 10))
    
    sns.barplot(data=df, x="Label", y="Time", hue="Optimizer", palette="magma", ax=axes[1])
    axes[1].set_title("Training Time vs Network Size")
    
    plt.tight_layout()
    plt.show()

def plot_confusion_matrix_final(name: str, model: torch.nn.Module, loader: torch.utils.data.DataLoader, device: str, classes: List[str]) -> None:
    """
    Generates and plots a confusion matrix for the given model.
    Args:
        name: Name of the model/configuration.
        model: Trained PyTorch model.
        loader: DataLoader for the test dataset.
        device: Device to run the model on ('cpu' or 'cuda').
        classes: List of class names.
    """
    from sklearn.metrics import confusion_matrix
    
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    cm = confusion_matrix(all_labels, all_preds)
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.title(f"Confusion Matrix: {name}")
    plt.ylabel('True Class')
    plt.xlabel('Predicted Class')
    plt.show()