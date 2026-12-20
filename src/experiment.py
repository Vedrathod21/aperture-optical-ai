"""
Aperture Experiment Runner
Simulates lensless optical encoding + MNIST-style classification.
"""

from __future__ import annotations

import sys
import os
import json
import numpy as np

# Ensure local imports work
sys.path.insert(0, os.path.dirname(__file__))

from optical_encoder import OpticalEncoder, SensorConfig, MaskConfig, generate_mnist_like_batch
from classifier import train_optical_classifier


def run_baseline_experiment(n_samples: int = 800, epochs: int = 60, seed: int = 42) -> dict:
    print("=" * 60)
    print("APERTURE — Camera Sensor as AI Compute Substrate")
    print("Cloud Dynasty Research Prototype — Simulation Mode")
    print("=" * 60)

    # 1. Generate synthetic digit dataset (class-separable)
    print("\n[1] Generating synthetic digit dataset...")
    images, labels = generate_mnist_like_batch(n_samples=n_samples, seed=seed)
    print(f"    Shape: {images.shape}  Classes: {np.unique(labels)}")

    # 2. Build optical encoder (random binary coded aperture)
    print("\n[2] Instantiating OpticalEncoder (random binary mask)...")
    sensor = SensorConfig(height=28, width=28, read_noise_std=0.015)
    mask = MaskConfig(height=28, width=28, type="random_binary", sparsity=0.45, seed=seed)
    encoder = OpticalEncoder(sensor=sensor, mask=mask)
    print(f"    Mask sparsity: {encoder.mask.mean():.3f}")

    # 3. Train digital backend on optical measurements
    print("\n[3] Training digital classifier on optical measurements...")
    results = train_optical_classifier(
        encoder, images, labels, epochs=epochs, test_split=0.2, seed=seed
    )

    # 4. Summary
    summary = {
        "project": "Aperture",
        "mode": "simulation",
        "n_samples": n_samples,
        "epochs": epochs,
        "mask_type": mask.type,
        "mask_sparsity": float(encoder.mask.mean()),
        "train_accuracy": results["train_acc"],
        "test_accuracy": results["test_acc"],
        "measurement_dim": int(results["X_test"].shape[1]),
        "status": "VERIFIED" if results["test_acc"] > 0.25 else "LOW_SIGNAL",
    }

    print("\n" + "=" * 60)
    print("EXPERIMENT SUMMARY")
    print(json.dumps(summary, indent=2))
    print("=" * 60)

    return summary


def run_noise_sweep(n_samples: int = 400, epochs: int = 40) -> list:
    """Verify that signal survives realistic noise levels."""
    print("\n[Noise Sweep] Testing robustness...")
    images, labels = generate_mnist_like_batch(n_samples=n_samples, seed=7)
    results = []
    for noise in [0.005, 0.02, 0.05, 0.10]:
        sensor = SensorConfig(read_noise_std=noise)
        encoder = OpticalEncoder(sensor=sensor, mask=MaskConfig(seed=7))
        out = train_optical_classifier(encoder, images, labels, epochs=epochs, verbose=False)
        results.append({"noise_std": noise, "test_acc": out["test_acc"]})
        print(f"  noise={noise:.3f}  test_acc={out['test_acc']*100:.1f}%")
    return results


if __name__ == "__main__":
    summary = run_baseline_experiment(n_samples=600, epochs=50)
    # Optional noise sweep for verification
    # run_noise_sweep()
    # Persist summary for the report
    out_path = os.path.join(os.path.dirname(__file__), "..", "demo", "experiment_summary.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary written to {out_path}")
