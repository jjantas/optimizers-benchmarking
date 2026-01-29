# Optimizer Benchmarking Analysis

A modular framework to benchmark optimizers (SGD, Adam, RMSprop) across different neural network scales using PyTorch.

## Project Structure
* `data/`: Datasets (CIFAR-10 downloaded automatically).
* `src/`: Core logic modules.
* `models/`: Model architectures, training engine, and tuning logic.
* `figures/`: Generated plots (e.g., training dynamics, validation accuracy).
* `main.py`: Entry point for all experiments.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
    ```
2. Run experiments:
    ```bash
    python main.py
    ```

## Key Features
- **Data Loading**: Efficient loading and preprocessing of CIFAR-10 dataset.
- **Model Architecture**: Scalable ResNet implementation.
- **Optimizer Tuning**: Hyperparameter tuning for different optimizers and scales.
- **Experimentation**: Systematic evaluation of optimizers across scales.
- **Visualization**: Plotting of results and confusion matrices.
- **Modularity**: Easily extendable for new models, optimizers, or datasets.
- **Reproducibility**: Consistent results with fixed random seeds.

