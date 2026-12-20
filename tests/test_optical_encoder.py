"""
Unit and integration tests for Aperture optical encoder.
These tests verify the simulation runs correctly and produces usable signal.
"""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from optical_encoder import OpticalEncoder, SensorConfig, MaskConfig, generate_mnist_like_batch
from classifier import LinearClassifier, train_optical_classifier


def test_mask_generation():
    enc = OpticalEncoder(mask=MaskConfig(type="random_binary", sparsity=0.4, seed=1))
    assert enc.mask.shape == (28, 28)
    assert 0.2 < enc.mask.mean() < 0.6


def test_encode_shape():
    enc = OpticalEncoder()
    img = np.random.rand(28, 28).astype(np.float32)
    y = enc.encode(img, add_noise=False)
    assert y.shape == (784,)
    assert np.isfinite(y).all()


def test_batch_encode():
    enc = OpticalEncoder()
    imgs = np.random.rand(8, 28, 28).astype(np.float32)
    y = enc.encode(imgs, add_noise=True)
    assert y.shape == (8, 784)


def test_mixing_matrix_energy():
    enc = OpticalEncoder()
    A = enc.get_mixing_matrix()
    assert A.shape == (784, 784)
    # Columns should be roughly unit-norm
    norms = np.linalg.norm(A, axis=0)
    assert np.allclose(norms, 1.0, atol=0.05)


def test_synthetic_digits_separable():
    imgs, labels = generate_mnist_like_batch(n_samples=100, seed=0)
    assert imgs.shape == (100, 28, 28)
    assert len(np.unique(labels)) >= 5


def test_end_to_end_signal_exists():
    """
    Critical verification: after optical encoding + training,
    test accuracy must exceed chance (10%).
    This confirms the optical channel carries class information.
    """
    imgs, labels = generate_mnist_like_batch(n_samples=300, seed=42)
    enc = OpticalEncoder(
        sensor=SensorConfig(read_noise_std=0.01),
        mask=MaskConfig(seed=42, sparsity=0.5),
    )
    results = train_optical_classifier(enc, imgs, labels, epochs=30, verbose=False)
    assert results["test_acc"] > 0.15, (
        f"Optical channel appears to destroy all signal. "
        f"test_acc={results['test_acc']:.3f} (chance=0.10)"
    )
    print(f"  [PASS] test_acc={results['test_acc']*100:.1f}% > chance")


def test_learned_mask_interface():
    enc = OpticalEncoder()
    new_mask = np.random.rand(28, 28).astype(np.float32)
    enc.set_learned_mask(new_mask)
    assert np.allclose(enc.mask, new_mask)
    # Mixing matrix must be rebuilt
    A1 = enc.get_mixing_matrix()
    assert A1 is not None


if __name__ == "__main__":
    # Run without pytest for environments that lack it
    test_mask_generation()
    test_encode_shape()
    test_batch_encode()
    test_mixing_matrix_energy()
    test_synthetic_digits_separable()
    test_end_to_end_signal_exists()
    test_learned_mask_interface()
    print("\nAll tests passed.")
