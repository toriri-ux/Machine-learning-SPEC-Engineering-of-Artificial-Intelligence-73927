
import os
import json
import time
import random
import argparse
from pathlib import Path

import yaml
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms

import mlflow
from torch.utils.data import DataLoader, random_split

from thop import profile


# ============================================================
# CONFIGURATION
# ============================================================

def load_config(path="config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)


# ============================================================
# REPRODUCIBILITY
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ============================================================
# DEVICE
# ============================================================

def get_device(config):

    requested = config["training"]["device"]

    if requested == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    return torch.device(requested)


# ============================================================
# DATASET
# ============================================================

def get_dataloaders(config, device):

    data_cfg = config["data"]

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(
            tuple(data_cfg["normalization"]["mean"]),
            tuple(data_cfg["normalization"]["std"])
        )
    ])

    dataset = torchvision.datasets.FashionMNIST(
        root=data_cfg["root"],
        train=True,
        download=data_cfg["download"],
        transform=transform
    )

    test_dataset = torchvision.datasets.FashionMNIST(
        root=data_cfg["root"],
        train=False,
        download=data_cfg["download"],
        transform=transform
    )

    train_dataset, val_dataset = random_split(
        dataset,
        [
            data_cfg["train_size"],
            data_cfg["val_size"]
        ],
        generator=torch.Generator().manual_seed(config["seed"])
    )

    loader_args = {
        "batch_size": data_cfg["batch_size"],
        "num_workers": data_cfg["num_workers"],
        "pin_memory": data_cfg["pin_memory"] and device.type == "cuda"
    }

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=torch.Generator().manual_seed(config["seed"]),
        **loader_args
    )

    val_loader = DataLoader(
        val_dataset,
        shuffle=False,
        **loader_args
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        **loader_args
    )

    return train_loader, val_loader, test_loader


# ============================================================
# MODELS
# ============================================================

class MLP(nn.Module):

    def __init__(self):
        super().__init__()

        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        return self.network(x)


class CNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Linear(
            32 * 7 * 7,
            10
        )

    def forward(self, x):

        x = self.features(x)

        x = torch.flatten(x, 1)

        return self.classifier(x)


class AttentionModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.patch_embedding = nn.Linear(49, 64)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=64,
            nhead=4,
            dim_feedforward=128,
            batch_first=True
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=2
        )

        self.fc = nn.Linear(64, 10)

    def forward(self, x):

        batch_size = x.size(0)

        patches = (
            x.unfold(2, 7, 7)
             .unfold(3, 7, 7)
        )

        patches = patches.contiguous().view(
            batch_size, 16, 49
        )

        x = self.patch_embedding(patches)

        x = self.transformer(x)

        x = x.mean(dim=1)

        return self.fc(x)


MODEL_REGISTRY = {
    "MLP": MLP,
    "CNN": CNN,
    "Attention": AttentionModel
}


# ============================================================
# EVALUATION
# ============================================================

def evaluate(model, loader, device):

    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():

        for images, labels in loader:

            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return 100 * correct / total


# ============================================================
# CHECKPOINT SAVING
# ============================================================

def save_checkpoint(
    model,
    optimizer,
    epoch,
    best_accuracy,
    model_name,
    config,
    path
):

    Path(path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    torch.save({

        "epoch": epoch,

        "model_name": model_name,

        "model_state_dict": model.state_dict(),

        "optimizer_state_dict": optimizer.state_dict(),

        "best_val_accuracy": best_accuracy,

        "seed": config["seed"],

        "config": config

    }, path)


# ============================================================
# TRAINING
# ============================================================

def train_model(
    model,
    model_name,
    train_loader,
    val_loader,
    config,
    device
):

    training_cfg = config["training"]

    epochs = training_cfg["epochs"]
    lr = training_cfg["learning_rate"]

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr
    )

    best_accuracy = -1

    checkpoint_dir = Path(
        training_cfg["checkpoint_dir"]
    )

    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    best_path = checkpoint_dir / f"{model_name}_best.pt"
    last_path = checkpoint_dir / f"{model_name}_last.pt"

    history = {
        "train_loss": [],
        "val_accuracy": []
    }

    for epoch in range(epochs):

        model.train()

        running_loss = 0
        total = 0

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)

            loss = criterion(outputs, labels)

            loss.backward()

            optimizer.step()

            running_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        avg_loss = running_loss / total

        val_acc = evaluate(
            model,
            val_loader,
            device
        )

        history["train_loss"].append(avg_loss)
        history["val_accuracy"].append(val_acc)

        # MLflow epoch metrics
        mlflow.log_metrics({

            "train_loss": avg_loss,

            "val_accuracy": val_acc

        }, step=epoch + 1)

        print(
            f"{model_name} | "
            f"Epoch {epoch+1}/{epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Val Acc: {val_acc:.2f}%"
        )

        # Save best checkpoint
        if val_acc > best_accuracy:

            best_accuracy = val_acc

            if training_cfg["save_checkpoints"]:

                save_checkpoint(
                    model,
                    optimizer,
                    epoch + 1,
                    best_accuracy,
                    model_name,
                    config,
                    best_path
                )

        # Save latest checkpoint
        if training_cfg["save_checkpoints"]:

            save_checkpoint(
                model,
                optimizer,
                epoch + 1,
                best_accuracy,
                model_name,
                config,
                last_path
            )

    # Log checkpoints to MLflow
    if training_cfg["save_checkpoints"]:

        mlflow.log_artifact(
            str(best_path),
            artifact_path="checkpoints"
        )

        mlflow.log_artifact(
            str(last_path),
            artifact_path="checkpoints"
        )

    return model, history, best_accuracy


# ============================================================
# MODEL PROFILING
# ============================================================

def count_parameters(model):

    return sum(
        p.numel() for p in model.parameters()
    )


def measure_latency(model, input_tensor, runs, device):

    model.eval()

    timings = []

    with torch.no_grad():

        # Warm-up
        for _ in range(10):
            model(input_tensor)

        for _ in range(runs):

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            model(input_tensor)

            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()

            timings.append(
                (end - start) * 1000
            )

    return float(np.median(timings))


def profile_model(model, config, device):

    params = count_parameters(model)

    flops = None

    if config["benchmark"]["profile_flops"]:

        dummy = torch.randn(1, 1, 28, 28)

        model.cpu()

        flops, _ = profile(
            model,
            inputs=(dummy,),
            verbose=False
        )

        model.to(device)

    latencies = {}

    for batch_size in config["benchmark"]["latency_batch_sizes"]:

        x = torch.randn(
            batch_size, 1, 28, 28
        ).to(device)

        latencies[f"latency_batch_{batch_size}"] = (
            measure_latency(
                model,
                x,
                config["benchmark"]["latency_runs"],
                device
            )
        )

    return params, flops, latencies


# ============================================================
# PLOTS
# ============================================================

def generate_plots(results, output_dir):

    names = list(results.keys())

    accuracies = [
        results[n]["accuracy"] for n in names
    ]

    params = [
        results[n]["params"] for n in names
    ]

    latencies = [
        results[n]["latency_batch_1"] for n in names
    ]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Accuracy vs parameters

    plt.figure(figsize=(8, 6))

    plt.scatter(params, accuracies, s=120)

    for i, name in enumerate(names):
        plt.annotate(
            name,
            (params[i], accuracies[i])
        )

    plt.xlabel("Parameters")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy vs Parameters")
    plt.grid(True)

    path1 = output_dir / "Accuracy_VS_Parameters.png"

    plt.savefig(path1)
    plt.close()

    # Accuracy vs latency

    plt.figure(figsize=(8, 6))

    plt.scatter(latencies, accuracies, s=120)

    for i, name in enumerate(names):
        plt.annotate(
            name,
            (latencies[i], accuracies[i])
        )

    plt.xlabel("Latency (ms)")
    plt.ylabel("Accuracy (%)")
    plt.title("Accuracy vs Latency")
    plt.grid(True)

    path2 = output_dir / "Accuracy_VS_Latency.png"

    plt.savefig(path2)
    plt.close()

    return [path1, path2]


# ============================================================
# MAIN EXPERIMENT
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default="config.yaml"
    )

    args = parser.parse_args()

    config = load_config(args.config)

    # Seed
    set_seed(config["seed"])

    # Device
    device = get_device(config)

    print("Using device:", device)

    # MLflow setup
    mlflow.set_tracking_uri(
        config["experiment"]["tracking_uri"]
    )

    mlflow.set_experiment(
        config["experiment"]["name"]
    )

    # Dataset
    train_loader, val_loader, test_loader = (
        get_dataloaders(config, device)
    )

    results = {}

    artifact_dir = Path(
        config["experiment"]["artifact_dir"]
    )

    artifact_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # Train each enabled model
    for model_cfg in config["models"]:

        if not model_cfg["enabled"]:
            continue

        model_name = model_cfg["name"]

        print(f"\nTraining {model_name}")

        # Reset seed so initialization is reproducible
        set_seed(config["seed"])

        model = MODEL_REGISTRY[model_name]()

        with mlflow.start_run(
            run_name=f"{config['experiment']['run_name_prefix']}-{model_name}"
        ):

            # Log parameters
            mlflow.log_params({

                "seed": config["seed"],

                "model": model_name,

                "epochs": config["training"]["epochs"],

                "learning_rate": config["training"]["learning_rate"],

                "batch_size": config["data"]["batch_size"],

                "optimizer": config["training"]["optimizer"],

                "device": str(device)

            })

            # Save config artifact
            config_path = artifact_dir / "config.yaml"

            with open(config_path, "w") as f:
                yaml.safe_dump(config, f)

            mlflow.log_artifact(
                str(config_path),
                artifact_path="config"
            )

            # Training
            model, history, best_val = train_model(
                model,
                model_name,
                train_loader,
                val_loader,
                config,
                device
            )

            # Test
            test_acc = evaluate(
                model,
                test_loader,
                device
            )

            # Profiling
            params, flops, latencies = profile_model(
                model,
                config,
                device
            )

            metrics = {
                "accuracy": test_acc,
                "params": params,
                "flops": flops,
                "best_val_accuracy": best_val,
                **latencies
            }

            # Log metrics
            mlflow.log_metrics({
                k: float(v)
                for k, v in metrics.items()
                if v is not None
            })

            # Save training history
            history_path = artifact_dir / f"{model_name}_history.json"

            with open(history_path, "w") as f:
                json.dump(history, f, indent=4)

            mlflow.log_artifact(
                str(history_path),
                artifact_path="training"
            )

            results[model_name] = metrics

            print(
                f"{model_name} Test Accuracy: "
                f"{test_acc:.2f}%"
            )

    # ========================================================
    # FINAL REPORT
    # ========================================================

    best_model = max(
        results,
        key=lambda name: results[name]["accuracy"]
    )

    report_path = artifact_dir / "Results_Report.txt"

    with open(report_path, "w") as f:

        f.write("FASHION-MNIST MODEL COMPARISON\n")
        f.write("=" * 50 + "\n\n")

        for name, metrics in results.items():

            f.write(f"{name}\n")

            f.write(
                f"Accuracy: {metrics['accuracy']:.2f}%\n"
            )

            f.write(
                f"Parameters: {metrics['params']:,}\n"
            )

            f.write(
                f"FLOPs: {metrics['flops']}\n"
            )

            for key, value in metrics.items():
                if key.startswith("latency_batch_"):
                    f.write(f"{key}: {value:.4f} ms\n")

            f.write("\n")

        f.write(
            f"Best Model: {best_model}\n"
        )

    results_path = artifact_dir / "results.json"

    with open(results_path, "w") as f:
        json.dump(results, f, indent=4)

    # Generate plots
    plot_paths = []

    if config["benchmark"]["generate_plots"]:

        plot_paths = generate_plots(
            results,
            artifact_dir
        )

    # Log comparison artifacts
    with mlflow.start_run(
        run_name="fashion-mnist-comparison"
    ):

        mlflow.log_params({
            "seed": config["seed"],
            "models": ",".join(results.keys())
        })

        mlflow.log_metrics({
            f"{name}_test_accuracy": metrics["accuracy"]
            for name, metrics in results.items()
        })

        mlflow.log_artifact(str(report_path))
        mlflow.log_artifact(str(results_path))

        for path in plot_paths:
            mlflow.log_artifact(str(path))

    print("\nFINAL RESULTS")

    for name, metrics in results.items():

        print(
            f"{name}: {metrics['accuracy']:.2f}%"
        )

    print(
        f"\nBest Model: {best_model}"
    )

    print("\nExperiment completed successfully!")


if __name__ == "__main__":
    main()
