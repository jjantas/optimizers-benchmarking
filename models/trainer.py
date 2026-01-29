import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Callable

def train_one_epoch(
    model: nn.Module, 
    loader: DataLoader, 
    optimizer: torch.optim.Optimizer, 
    criterion: nn.Module, 
    device: str
) -> float:
    """Trains the model for one epoch and returns average loss."""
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

def evaluate(model: nn.Module, loader: DataLoader, device: str) -> float:
    """
    Calculates accuracy percentage on the given loader.
    Args:
        model: The neural network model to evaluate.
        loader: DataLoader providing the evaluation data.
        device: Device to perform computations on ('cpu' or 'cuda').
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
    Calculates average loss on the given loader.
    Args:
        model: The neural network model to evaluate.
        loader: DataLoader providing the evaluation data.
        criterion: Loss function to use.
        device: Device to perform computations on ('cpu' or 'cuda').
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