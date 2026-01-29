import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
from typing import Dict, Any, Tuple

from models.models import ScalableResNet, count_parameters
from models.trainer import evaluate, train_one_epoch, evaluate, evaluate_loss
from vis import plot_metrics_curves, plot_extended
from models.engine import epochs_to_reach

def run_optimizer_comparison(
    model_fn: callable, train_loader: DataLoader, val_loader: DataLoader, optimizers_config: Dict[str, callable], 
    criterion: nn.Module, device: str, epochs: int, acc_threshold: float
):
    """
    Detailed single-scale comparison engine.
    Args:
        model_fn: Function that returns a new instance of the model.
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        optimizers_config: Dictionary mapping optimizer names to their factory functions.
        criterion: Loss function.
        device: Device to run the model on ('cpu' or 'cuda').
        epochs: Number of epochs to train each model.
        acc_threshold: Accuracy threshold to determine epochs to reach.

    """
    histories = {}
    summary_rows = []

    for name, optim_fn in optimizers_config.items():
        print(f"\n===== Optimizer: {name} =====")
        model = model_fn().to(device)
        optimizer = optim_fn(model.parameters())
        
        train_losses, val_losses, val_accs, times = [], [], [], []
        start_total = time.time()

        for epoch in range(1, epochs + 1):
            start_ep = time.time()
            t_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
            v_acc = evaluate(model, val_loader, device)
            v_loss = evaluate_loss(model, val_loader, criterion, device)
            ep_time = time.time() - start_ep
            
            train_losses.append(t_loss)
            val_losses.append(v_loss)
            val_accs.append(v_acc)
            times.append(ep_time)
            
            print(f"Epoch {epoch}/{epochs} | Loss: {t_loss:.4f} | Acc: {v_acc:.2f}% | Time: {ep_time:.1f}s")

        total_time = time.time() - start_total
        reach_ep = epochs_to_reach(val_accs, acc_threshold)

        histories[name] = {
            "train_loss": train_losses, "val_loss": val_losses,
            "val_acc": val_accs, "epoch_time": times, "total_time": total_time
        }
        
        summary_rows.append({
            "optimizer": name,
            "final_val_acc_%": val_accs[-1],
            "avg_time_per_epoch_s": sum(times)/len(times),
            "epoch_reach_threshold": reach_ep
        })

    return histories, pd.DataFrame(summary_rows).sort_values("final_val_acc_%", ascending=False)


def run_scaling_experiment_optimized(
        train_loader: DataLoader, 
        val_loader: DataLoader, 
        best_params_dict: Dict[float, Any], 
        device: str, 
        epochs: int = 8, 
        num_classes: int = 10
    ) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Runs scaling experiments with optimized hyperparameters.
    Args:
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        best_params_dict: Dictionary mapping scale factors to their best hyperparameters.
        device: Device to run the model on ('cpu' or 'cuda').
        epochs: Number of epochs to train each model.
        num_classes: Number of output classes.
    """
    results = []
    full_history = {}

    scales_to_test = list(best_params_dict.keys())


    for scale in scales_to_test:
        scale_params = best_params_dict[scale]

        l1, l2, l3 = int(16*scale), int(32*scale), int(64*scale)
        structure_desc = f"{l1}-{l2}-{l3}"

        temp_model = ScalableResNet(num_classes=num_classes, width_mult=scale)
        num_params = count_parameters(temp_model)

        label = f"{scale}x (Channels: {structure_desc}) {int(num_params/1000)}k params"
        simple_label = f"{scale}x Model"


        optimizers_to_run = [
            ("SGD", lambda p: optim.SGD(p, lr=scale_params['SGD']['lr'], momentum=scale_params['SGD']['mom'])),
            ("Adam", lambda p: optim.Adam(p, lr=scale_params['Adam']['lr'])),
            ("RMSprop", lambda p: optim.RMSprop(p, lr=scale_params['RMSprop']['lr']))
        ]

        for opt_name, opt_constructor in optimizers_to_run:
            if opt_name == 'SGD':
                param_str = f"lr={scale_params['SGD']['lr']}, mom={scale_params['SGD']['mom']}"
            else:
                param_str = f"lr={scale_params[opt_name]['lr']}"

            print(f"\n===== Optimizer: {opt_name} ({param_str}) =====")

            model = ScalableResNet(num_classes=num_classes, width_mult=scale).to(device)
            optimizer = opt_constructor(model.parameters())
            criterion = torch.nn.CrossEntropyLoss()

            start_time = time.time()
            model.train()

            epoch_accs = []
            epoch_losses = []

            for epoch in range(epochs):
                loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
                acc = evaluate(model, val_loader, device)

                epoch_accs.append(acc)
                epoch_losses.append(loss)

                print(f"  Epoch {epoch+1}/{epochs} | Loss: {loss:.4f} | Acc: {acc:.2f}%")

            total_time = time.time() - start_time
            final_acc = epoch_accs[-1]

            history_key = f"{simple_label} | {opt_name}"
            full_history[history_key] = {
                "scale": scale,
                "optimizer": opt_name,
                "params_str": param_str,
                "acc_history": epoch_accs,
                "loss_history": epoch_losses
            }

            results.append({
                "Scale": scale,
                "Label": label,
                "Structure": structure_desc,
                "Params": num_params,
                "Optimizer": opt_name,
                "Hyperparams": param_str,
                "Accuracy": final_acc,
                "Time": total_time
            })

    return pd.DataFrame(results), full_history

def run_full_scale_analysis(
        dataset_name: str,
        train_loader: DataLoader,
        val_loader: DataLoader,
        best_params_dict: Dict[float, Any],
        device: str,
        num_classes: int,
        acc_threshold: float = 50.0,
        epochs: int = 10
) -> None:
    """
    Runs the full comparison experiment across different scales.
    Args:
        dataset_name: Name of the dataset (for logging purposes).
        train_loader: DataLoader for training data.
        val_loader: DataLoader for validation data.
        best_params_dict: Dictionary mapping scales to their best hyperparameters.
        device: Device to run the model on ('cpu' or 'cuda').
        num_classes: Number of output classes for the classification task.
        epochs: Number of epochs to train each model.
    """
    scales = sorted(list(best_params_dict.keys()))

    print(f"\n{'='*60}")
    print(f" STARTING FULL ANALYSIS FOR: {dataset_name} ({len(scales)} scales)")
    print(f"{'='*60}")

    for scale in scales:
        print(f"\n\n>>> NETWORK SIZE: {scale}x <<<")

        params = best_params_dict[scale]

        current_optimizers_config = {
            f"SGD (lr={params['SGD']['lr']}, mom={params['SGD']['mom']})":
                lambda p, par=params['SGD']: optim.SGD(p, lr=par['lr'], momentum=par['mom']),

            f"Adam (lr={params['Adam']['lr']})":
                lambda p, par=params['Adam']: optim.Adam(p, lr=par['lr']),

            f"RMSprop (lr={params['RMSprop']['lr']})":
                lambda p, par=params['RMSprop']: optim.RMSprop(p, lr=par['lr'])
        }

        l1, l2, l3 = int(16*scale), int(32*scale), int(64*scale)
        structure_desc = f"{l1}-{l2}-{l3}"

        model_creator = lambda: ScalableResNet(num_classes=num_classes, width_mult=scale)

        temp_model = model_creator()
        num_params = sum(p.numel() for p in temp_model.parameters() if p.requires_grad)

        simple_label = f"{scale}x Model"
        rich_title = f"{dataset_name} {scale}x (Channels: {structure_desc}) {int(num_params/1000)}k params"

        hist, summary = run_optimizer_comparison(
            model_fn=model_creator,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizers_config=current_optimizers_config,
            criterion=nn.CrossEntropyLoss(),
            device=device,
            epochs=epochs,
            acc_threshold=acc_threshold
        )

        print(f"\n--- Results Table ({rich_title}) ---")
        print(summary[['optimizer', 'final_val_acc_%', 'avg_time_per_epoch_s', 'epoch_reach_threshold']])

        plot_extended(hist, title_prefix=rich_title)