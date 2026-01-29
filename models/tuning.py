import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Callable, Tuple, List, Dict, Any, Type
from models.trainer import train_one_epoch, evaluate
from models.models import ScalableResNet
from src.config import LR_CANDIDATES, MOMENTUM_CANDIDATES

def find_best_lr(
    model_factory: Callable[[], nn.Module],
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer_cls: Type[torch.optim.Optimizer],
    device: str,
    lr_candidates: List[float]
) -> float:
    """
    Performs grid search to find the best learning rate for a given optimizer class.
    Args:
        model_factory: A callable that returns a new instance of the model.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        optimizer_cls: The optimizer class to be used (e.g., optim.Adam).
        device: Device to run the model on ('cpu' or 'cuda').
        lr_candidates: List of learning rates to try.
    """
    best_acc = -1.0
    best_lr = lr_candidates[0]
    criterion = nn.CrossEntropyLoss()

    print(f"--- Tuning Learning Rate for {optimizer_cls.__name__} ---")
    for lr in lr_candidates:
        model = model_factory().to(device)
        optimizer = optimizer_cls(model.parameters(), lr=lr)
        
        for _ in range(2):
            train_one_epoch(model, train_loader, optimizer, criterion, device)
            
        acc = evaluate(model, val_loader, device)
        print(f"LR: {lr} -> Acc: {acc:.2f}%")
        
        if acc > best_acc:
            best_acc = acc
            best_lr = lr
            
    return best_lr

def find_best_sgd_params(
    model_factory: Callable[[], nn.Module],
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    lr_candidates: List[float] = LR_CANDIDATES,
    momentum_candidates: List[float] = MOMENTUM_CANDIDATES
) -> Tuple[float, float]:
    """
    Performs grid search for SGD parameters (Learning Rate and Momentum).
    Args:
        model_factory: A callable that returns a new instance of the model.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        device: Device to run the model on ('cpu' or 'cuda').
        lr_candidates: List of learning rates to try.
        momentum_candidates: List of momentum values to try.
    """
    
    best_acc = -1.0
    best_params = (0.01, 0.0)
    criterion = nn.CrossEntropyLoss()

    print(f"--- Tuning SGD Parameters (LR + Momentum) ---")
    for lr in lr_candidates:
        for mom in momentum_candidates:
            model = model_factory().to(device)
            optimizer = optim.SGD(model.parameters(), lr=lr, momentum=mom)
            
            for _ in range(2):
                train_one_epoch(model, train_loader, optimizer, criterion, device)
                
            acc = evaluate(model, val_loader, device)
            print(f"LR: {lr}, Momentum: {mom} -> Acc: {acc:.2f}%")
            
            if acc > best_acc:
                best_acc = acc
                best_params = (lr, mom)
                
    return best_params

def perform_scale_dependent_tuning(
    scales: List[float],
    num_classes: int,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: str,
    lr_candidates: List[float] = LR_CANDIDATES
) -> Dict[float, Dict[str, Dict[str, float]]]:
    """
    Runs hyperparameter tuning for each defined network scale.
    Args:
        scales: List of width multipliers for the ScalableResNet.
        num_classes: Number of output classes for the model.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        device: Device to run the model on ('cpu' or 'cuda').
        lr_candidates: List of learning rates to try.
    
    """
    
    best_params = {}
    
    for scale in scales:
        print(f"\n>>> Tuning for Scale: {scale}x")
        model_fn = lambda: ScalableResNet(num_classes=num_classes, width_mult=scale)
        
        sgd_lr, sgd_mom = find_best_sgd_params(model_fn, train_loader, val_loader, device)
        adam_lr = find_best_lr(model_fn, train_loader, val_loader, optim.Adam, device, lr_candidates)
        rms_lr = find_best_lr(model_fn, train_loader, val_loader, optim.RMSprop, device, lr_candidates)
        
        best_params[scale] = {
            'SGD': {'lr': sgd_lr, 'mom': sgd_mom},
            'Adam': {'lr': adam_lr},
            'RMSprop': {'lr': rms_lr}
        }
        
    return best_params