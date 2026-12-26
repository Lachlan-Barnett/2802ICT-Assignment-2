"""
Runs the required experiments (a) Baseline, (b) Learning Rate, (c) Mini-batch Size
from the assignment spec and generates all graphs/tables needed for the report.

This script only calls the already-implemented functions in nn.py / train.py
(no NotImplementedError placeholders left in those files) -- it just automates
running the many configurations the report asks for and builds the comparison
charts on top of the individual per-run training curves train.py already knows
how to plot.

Usage: python generate_report_graphs.py
Outputs land in ./results/ (per-run training curves + comparison charts + CSV tables).
"""
import matplotlib
matplotlib.use("Agg")  # headless: never try to pop up a window / block on plt.show()

import os
import csv
import time
import shutil

import numpy as np
import matplotlib.pyplot as plt

from nn import LinearClassifier, TwoLayerMLP, ThreeLayerMLP
from train import (
    load_fashion_mnist_data,
    create_validation_split,
    train_model,
    plot_training_history,
)

DATA_DIR = "./data"
TEST_FILE = "fashion-mnist_test.csv.gz"
RESULTS_DIR = "./results"
SEED = 42

DATASET_FILES = {
    "full": "fashion-mnist_train.csv.gz",
    "50pct": "fashion-mnist_train_pruned_50percent.csv.gz",
    "10pct": "fashion-mnist_train_pruned_10percent.csv.gz",
}

# Architecture used for experiments (b) and (c), per the assignment's own
# example command line (--model mlp --nhidden 30).
FIXED_ARCH = "mlp"

os.makedirs(RESULTS_DIR, exist_ok=True)

_dataset_cache = {}


def get_dataset(tag):
    if tag not in _dataset_cache:
        train_file = os.path.join(DATA_DIR, DATASET_FILES[tag])
        test_file = os.path.join(DATA_DIR, TEST_FILE)
        _dataset_cache[tag] = load_fashion_mnist_data(train_file, test_file)
    return _dataset_cache[tag]


def make_model(key):
    if key == "linear":
        return LinearClassifier(784, 10), "Linear"
    if key == "mlp":
        return TwoLayerMLP(784, 30, 10), "Two-Layer MLP"
    if key == "mlp3":
        return ThreeLayerMLP(784, 30, 30, 10, use_residual=False), "Three-Layer MLP"
    if key == "mlp3_res":
        return ThreeLayerMLP(784, 30, 30, 10, use_residual=True), "Three-Layer MLP (Residual)"
    raise ValueError(key)


def save_run_plot(history, tag):
    """Save the per-run training curve (reusing train.py's own plotting code)
    into RESULTS_DIR under a unique name for this run."""
    plot_training_history(
        history["train_losses"], history["val_losses"], history["test_losses"],
        history["train_accuracies"], history["val_accuracies"], history["test_accuracies"],
        tag, history["best_epoch"],
    )
    generated_name = f"{tag.lower().replace(' ', '_')}_training_history.png"
    dest = os.path.join(RESULTS_DIR, generated_name)
    if os.path.exists(generated_name):
        shutil.move(generated_name, dest)
    plt.close("all")


def run_one(model_key, dataset_tag, epochs=20, lr=0.01, batch_size=4, tag=None):
    np.random.seed(SEED)
    model, label = make_model(model_key)

    X_train_full, y_train_full, X_test, y_test = get_dataset(dataset_tag)
    X_train, y_train, X_val, y_val = create_validation_split(
        X_train_full, y_train_full, 0.2, SEED
    )

    np.random.seed(SEED)  # reseed so batch shuffling is reproducible per run
    start = time.time()
    model, history, best_test_acc = train_model(
        model, X_train, y_train, X_val, y_val, X_test, y_test, epochs, lr, batch_size
    )
    elapsed = time.time() - start

    run_tag = tag or f"{label}_{dataset_tag}"
    save_run_plot(history, run_tag)

    return {
        "model": label,
        "dataset": dataset_tag,
        "lr": lr,
        "batch_size": batch_size,
        "epochs": epochs,
        "train_acc": history["train_accuracies"][-1],
        "best_val_acc": history["best_val_accuracy"],
        "best_test_acc": best_test_acc,
        "final_test_acc": history["test_accuracies"][-1],
        "final_train_loss": history["train_losses"][-1],
        "training_time_s": elapsed,
        "history": history,
    }


def write_csv(rows, fieldnames, filename):
    path = os.path.join(RESULTS_DIR, filename)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})
    print(f"Wrote {path}")


def experiment_a():
    print("\n" + "=" * 70)
    print("EXPERIMENT (a): Baseline Network Training")
    print("=" * 70)
    models = ["linear", "mlp", "mlp3", "mlp3_res"]
    datasets = ["full", "50pct", "10pct"]
    results = []
    for m in models:
        for d in datasets:
            print(f"\n--- (a) model={m} dataset={d} ---")
            r = run_one(m, d, epochs=20, lr=0.01, batch_size=4)
            results.append(r)

    write_csv(
        results,
        ["model", "dataset", "final_train_loss", "train_acc", "best_val_acc", "best_test_acc", "training_time_s"],
        "experiment_a_summary.csv",
    )

    # Grouped bar chart: test accuracy per model per dataset
    dataset_order = ["full", "50pct", "10pct"]
    model_order = ["Linear", "Two-Layer MLP", "Three-Layer MLP", "Three-Layer MLP (Residual)"]
    x = np.arange(len(dataset_order))
    width = 0.2
    plt.figure(figsize=(10, 6))
    for i, model_name in enumerate(model_order):
        accs = []
        for d in dataset_order:
            match = [r for r in results if r["model"] == model_name and r["dataset"] == d]
            accs.append(match[0]["best_test_acc"] if match else 0)
        plt.bar(x + (i - 1.5) * width, accs, width, label=model_name)
    plt.xticks(x, dataset_order)
    plt.xlabel("Dataset")
    plt.ylabel("Test Accuracy (%)")
    plt.title("Experiment (a): Test Accuracy by Model and Dataset Size")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "experiment_a_accuracy_comparison.png"), dpi=150)
    plt.close("all")

    return results


def experiment_b(baseline_run):
    print("\n" + "=" * 70)
    print("EXPERIMENT (b): Learning Rate Analysis")
    print("=" * 70)
    lrs = [0.001, 0.01, 1.0, 10, 100]
    results = []
    for lr in lrs:
        if lr == 0.01 and baseline_run is not None:
            print(f"\n--- (b) lr={lr} (reusing experiment-a baseline run) ---")
            r = dict(baseline_run)
            save_run_plot(r["history"], f"{FIXED_ARCH}_lr{lr}")
            results.append(r)
            continue
        print(f"\n--- (b) lr={lr} ---")
        r = run_one(FIXED_ARCH, "full", epochs=20, lr=lr, batch_size=4, tag=f"{FIXED_ARCH}_lr{lr}")
        results.append(r)

    write_csv(
        results,
        ["lr", "final_train_loss", "train_acc", "best_val_acc", "best_test_acc", "training_time_s"],
        "experiment_b_summary.csv",
    )

    # Test accuracy vs learning rate (log-x)
    plt.figure(figsize=(8, 6))
    plt.plot([r["lr"] for r in results], [r["best_test_acc"] for r in results], "o-", linewidth=2, markersize=8)
    plt.xscale("log")
    plt.xlabel("Learning Rate (log scale)")
    plt.ylabel("Best Test Accuracy (%)")
    plt.title(f"Experiment (b): Test Accuracy vs Learning Rate ({FIXED_ARCH})")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "experiment_b_accuracy_vs_lr.png"), dpi=150)
    plt.close("all")

    # Overlaid validation loss curves to visualise instability at high LR
    plt.figure(figsize=(8, 6))
    for r in results:
        plt.plot(r["history"]["val_losses"], label=f"lr={r['lr']}")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss")
    plt.yscale("log")
    plt.title(f"Experiment (b): Validation Loss Curves by Learning Rate ({FIXED_ARCH})")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "experiment_b_loss_curves.png"), dpi=150)
    plt.close("all")

    return results


def experiment_c(baseline_run):
    print("\n" + "=" * 70)
    print("EXPERIMENT (c): Mini-batch Size Study")
    print("=" * 70)
    batch_sizes = [1, 4, 8, 16]
    results = []
    for bs in batch_sizes:
        if bs == 4 and baseline_run is not None:
            print(f"\n--- (c) batch_size={bs} (reusing experiment-a baseline run) ---")
            r = dict(baseline_run)
            save_run_plot(r["history"], f"{FIXED_ARCH}_batch{bs}")
            results.append(r)
            continue
        print(f"\n--- (c) batch_size={bs} ---")
        r = run_one(FIXED_ARCH, "full", epochs=20, lr=0.01, batch_size=bs, tag=f"{FIXED_ARCH}_batch{bs}")
        results.append(r)

    write_csv(
        results,
        ["batch_size", "final_train_loss", "train_acc", "best_val_acc", "best_test_acc", "training_time_s"],
        "experiment_c_summary.csv",
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    bs_labels = [str(r["batch_size"]) for r in results]

    axes[0].bar(bs_labels, [r["best_test_acc"] for r in results], color="steelblue")
    axes[0].set_xlabel("Mini-batch Size")
    axes[0].set_ylabel("Best Test Accuracy (%)")
    axes[0].set_title(f"Experiment (c): Test Accuracy vs Batch Size ({FIXED_ARCH})")
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(bs_labels, [r["training_time_s"] for r in results], color="indianred")
    axes[1].set_xlabel("Mini-batch Size")
    axes[1].set_ylabel("Training Time (s)")
    axes[1].set_title(f"Experiment (c): Training Time vs Batch Size ({FIXED_ARCH})")
    axes[1].grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "experiment_c_batch_size_comparison.png"), dpi=150)
    plt.close("all")

    return results


def main():
    overall_start = time.time()

    results_a = experiment_a()
    baseline_for_bc = next(
        (r for r in results_a if r["model"] == "Two-Layer MLP" and r["dataset"] == "full"), None
    )

    results_b = experiment_b(baseline_for_bc)
    results_c = experiment_c(baseline_for_bc)

    print("\n" + "=" * 70)
    print(f"ALL EXPERIMENTS COMPLETE in {time.time() - overall_start:.1f}s")
    print(f"Results (PNGs + CSVs) saved under: {os.path.abspath(RESULTS_DIR)}")
    print("=" * 70)


if __name__ == "__main__":
    main()
