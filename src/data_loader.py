import os
import zipfile
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from .config import DATA_DIR, BATCH_SIZE, NUM_WORKERS, PIN_MEMORY, CIFAR10_MEAN, CIFAR10_STD, TINY_IMAGENET_MEAN, TINY_IMAGENET_STD

def dataset_stats(dataset, max_samples=5000):
    """
    Computes the mean and standard deviation of a dataset.
    Args:
        dataset: PyTorch Dataset object.
        max_samples: Maximum number of samples to use for computation.
    """
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    mean = 0.
    std = 0.
    total_images = 0

    for images, _ in loader:
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)

        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images += batch_samples

        if total_images >= max_samples:
            break

    mean /= total_images
    std /= total_images

    return mean, std

def get_cifar10_loaders() -> tuple[DataLoader, DataLoader]:
    """
    Returns train and test dataloaders for CIFAR-10.
    """
    train_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD)
    ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=CIFAR10_MEAN, std=CIFAR10_STD)
    ])

    train_set = torchvision.datasets.CIFAR10(root=DATA_DIR, train=True, download=True, transform=train_transform)
    test_set = torchvision.datasets.CIFAR10(root=DATA_DIR, train=False, download=True, transform=test_transform)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    return train_loader, test_loader

def prepare_tiny_imagenet(data_dir: str) -> None:
    """
    Organizes Tiny ImageNet validation set into class folders.
    Args:
        data_dir (str): Directory where Tiny ImageNet is located.
    """
    val_dir = os.path.join(data_dir, "tiny-imagenet-200", "val")
    val_img_dir = os.path.join(val_dir, "images")
    val_annotations = os.path.join(val_dir, "val_annotations.txt")

    if not os.path.exists(val_img_dir):
        return 

    with open(val_annotations, "r") as f:
        lines = f.readlines()

    for line in lines:
        parts = line.strip().split("\t")
        img_name, class_name = parts[0], parts[1]
        class_dir = os.path.join(val_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        src_path = os.path.join(val_img_dir, img_name)
        dst_path = os.path.join(class_dir, img_name)
        
        if os.path.exists(src_path):
            os.rename(src_path, dst_path)
            
    if os.path.exists(val_img_dir) and not os.listdir(val_img_dir):
        os.rmdir(val_img_dir)

def get_tiny_imagenet_loaders() -> tuple[DataLoader, DataLoader]:
    """
    Returns train and val dataloaders for Tiny ImageNet.
    """
    dataset_path = os.path.join(DATA_DIR, "tiny-imagenet-200")
    
    if not os.path.exists(dataset_path):
        zip_path = os.path.join(DATA_DIR, "tiny-imagenet.zip")
        if os.path.exists(zip_path):
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(DATA_DIR)
        else:
            raise FileNotFoundError(f"Tiny ImageNet not found at {dataset_path} and no zip file found.")
            
    prepare_tiny_imagenet(DATA_DIR)

    train_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.RandomCrop(224, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=TINY_IMAGENET_MEAN, std=TINY_IMAGENET_STD)
    ])

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=TINY_IMAGENET_MEAN, std=TINY_IMAGENET_STD)
    ])

    train_set = ImageFolder(root=os.path.join(dataset_path, "train"), transform=train_transform)
    val_set = ImageFolder(root=os.path.join(dataset_path, "val"), transform=val_transform)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

    return train_loader, val_loader