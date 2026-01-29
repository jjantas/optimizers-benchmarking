from src.config import DEVICE, CIFAR10_MEAN, CIFAR10_STD
from src.data_loader import get_cifar10_loaders, get_tiny_imagenet_loaders
from src.experiments import run_full_scale_analysis
from src.vis import plot_scaling_structure, plot_confusion_matrix_final, show_images
from models.models import ScalableResNet
from models.engine import train_one_epoch
from models.tuning import perform_scale_dependent_tuning
import torch.optim as optim
import torch.nn as nn

def main():
    print(f"Using Device: {DEVICE}")
    
    print("\n--- Loading CIFAR-10 ---")
    cifar_train, cifar_test = get_cifar10_loaders()
    show_images(cifar_train, cifar_train.dataset.classes, "CIFAR-10 Samples", CIFAR10_MEAN, CIFAR10_STD)

    scales = [0.5, 1.0, 2.0]
    print("\n--- Tuning Hyperparameters for CIFAR-10 ---")
    best_params_cifar = perform_scale_dependent_tuning(
        scales, 10, cifar_train, cifar_test, DEVICE
    )
    
    results_cifar, _ = run_full_scale_analysis(
        "CIFAR-10", cifar_train, cifar_test, best_params_cifar, 
        num_classes=10, acc_threshold=70.0, epochs=10
    )
    plot_scaling_structure(results_cifar)

    print("\n--- Generating Confusion Matrix (CIFAR-10 Best Model) ---")
    params = best_params_cifar[1.0]['Adam']
    model = ScalableResNet(num_classes=10, width_mult=1.0).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=params['lr'])
    for _ in range(5): train_one_epoch(model, cifar_train, opt, nn.CrossEntropyLoss(), DEVICE)
    
    plot_confusion_matrix_final("Adam 1.0x", model, cifar_test, DEVICE, cifar_train.dataset.classes)

    try:
        print("\n--- Loading Tiny ImageNet ---")
        tiny_train, tiny_val = get_tiny_imagenet_loaders()
        
        print("\n--- Tuning Hyperparameters for Tiny ImageNet ---")
        best_params_tiny = perform_scale_dependent_tuning(
            scales, 200, tiny_train, tiny_val, DEVICE
        )
        
        run_full_scale_analysis(
            "TinyImageNet", tiny_train, tiny_val, best_params_tiny, 
            num_classes=200, acc_threshold=25.0, epochs=15
        )
    except Exception as e:
        print(f"\nSkipping Tiny ImageNet: {e}")

if __name__ == "__main__":
    main()