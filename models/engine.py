import torch
import torch.nn as nn
from torch.utils.data import DataLoader

def train_one_epoch(
    model: nn.Module, 
    loader: DataLoader, 
    optimizer: torch.optim.Optimizer, 
    criterion: nn.Module, 
    device: str
) -> float:
    """
    Trains the model for one epoch and returns the average loss.
    Args:
        model (nn.Module): The neural network model to train.
        loader (DataLoader): DataLoader for the training dataset.
        optimizer (torch.optim.Optimizer): Optimizer for updating model weights.
        criterion (nn.Module): Loss function.
        device (str): Device to run the training on ('cpu' or 'cuda').
    """
    model.train()
    total_loss = 0.0
    
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    return total_loss / len(loader)

def evaluate_accuracy(model: nn.Module, loader: DataLoader, device: str) -> float:
    """
    Calculates accuracy on the given dataset.
    Args:
        model (nn.Module): The neural network model to evaluate.
        loader (DataLoader): DataLoader for the evaluation dataset.
        device (str): Device to run the evaluation on ('cpu' or 'cuda').
    """
    model.eval()
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    return 100.0 * correct / total

def evaluate_loss(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: str) -> float:
    """
    Calculates average loss on the given dataset.
    Args:
        model (nn.Module): The neural network model to evaluate.
        loader (DataLoader): DataLoader for the evaluation dataset.
        criterion (nn.Module): Loss function.
        device (str): Device to run the evaluation on ('cpu' or 'cuda').
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_samples += batch_size
            
    return total_loss / max(1, total_samples)

def epochs_to_reach(acc_history: list[float], threshold: float) -> int | None:
    """
    Returns the epoch number (1-based) where threshold was met, or None.
    Args:
        acc_history (list[float]): List of accuracy values per epoch.
        threshold (float): Accuracy threshold to check against.
    """
    for i, acc in enumerate(acc_history, start=1):
        if acc >= threshold:
            return i
    return None