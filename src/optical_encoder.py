"""
Aperture — Optical Encoder Simulation
Camera Sensor as AI Compute Substrate
Cloud Dynasty / Infinity Dynasty Research Prototype

Simulates a lensless coded-aperture system where a thin mask + image sensor
acts as an analog optical preprocessor (optical neural network front-end).
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Optional
from dataclasses import dataclass


@dataclass
class SensorConfig:
    """Physical / simulated sensor parameters."""
    height: int = 28
    width: int = 28
    pixel_size_um: float = 1.4  # typical mobile pixel
    bit_depth: int = 10
    read_noise_std: float = 0.02
    dark_current: float = 0.005
    quantum_efficiency: float = 0.6


@dataclass
class MaskConfig:
    """Coded aperture / optical mask parameters."""
    height: int = 28
    width: int = 28
    type: str = "random_binary"  # random_binary | random_gaussian | learned
    sparsity: float = 0.5
    seed: int = 42


class OpticalEncoder:
    """
    Forward model of a mask-based lensless imager.

    Measurement model (simplified but physics-inspired):
        y = A x + n
    where A is the optical mixing matrix induced by the mask + free-space
    propagation (approximated here by a convolution with a learned/fixed PSF
    or a dense random projection for the MNIST-scale case).
    """

    def __init__(
        self,
        sensor: Optional[SensorConfig] = None,
        mask: Optional[MaskConfig] = None,
        propagation_mode: str = "dense",  # dense | convolutional
    ):
        self.sensor = sensor or SensorConfig()
        self.mask_cfg = mask or MaskConfig()
        self.propagation_mode = propagation_mode
        self.mask = self._generate_mask()
        self._mixing_matrix: Optional[np.ndarray] = None

    def _generate_mask(self) -> np.ndarray:
        rng = np.random.default_rng(self.mask_cfg.seed)
        h, w = self.mask_cfg.height, self.mask_cfg.width

        if self.mask_cfg.type == "random_binary":
            m = (rng.random((h, w)) < self.mask_cfg.sparsity).astype(np.float32)
        elif self.mask_cfg.type == "random_gaussian":
            m = rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
            m = (m - m.min()) / (m.max() - m.min() + 1e-8)
        else:
            # Placeholder for a learned mask; start from random binary
            m = (rng.random((h, w)) < 0.5).astype(np.float32)
        return m

    def get_mixing_matrix(self) -> np.ndarray:
        """
        Build the linear mixing matrix A (shape: sensor_pixels x object_pixels).
        For MNIST-scale (28x28) we use a dense random projection modulated
        by the mask. This approximates the highly multiplexed measurements
        of a real coded-aperture system.
        """
        if self._mixing_matrix is not None:
            return self._mixing_matrix

        n = self.sensor.height * self.sensor.width
        rng = np.random.default_rng(self.mask_cfg.seed + 7)

        # Base random projection (simulates free-space + mask multiplexing)
        A = rng.normal(0.0, 1.0 / np.sqrt(n), size=(n, n)).astype(np.float32)

        # Modulate by flattened mask (element-wise on rows)
        mask_flat = self.mask.flatten()
        A = A * mask_flat[:, None]

        # Normalize columns for energy preservation
        col_norms = np.linalg.norm(A, axis=0, keepdims=True) + 1e-8
        A = A / col_norms

        self._mixing_matrix = A
        return A

    def encode(
        self,
        image: np.ndarray,
        add_noise: bool = True,
        return_flat: bool = True,
    ) -> np.ndarray:
        """
        Optical forward pass: object plane intensity → sensor measurement.

        Parameters
        ----------
        image : (H, W) or (N, H, W) float array in [0, 1]
        add_noise : inject realistic sensor noise
        return_flat : return flattened vector(s)

        Returns
        -------
        measurement : (H*W,) or (N, H*W) or same spatial shape
        """
        single = image.ndim == 2
        if single:
            image = image[None, ...]

        batch, h, w = image.shape
        assert h == self.sensor.height and w == self.sensor.width

        A = self.get_mixing_matrix()
        x = image.reshape(batch, -1).astype(np.float32)

        # Optical mixing
        y = x @ A.T  # (batch, n)

        # Photon / sensor noise model
        if add_noise:
            # Poisson-like shot noise + read noise + dark current
            signal = np.clip(y, 0, None) * self.sensor.quantum_efficiency
            shot = np.random.poisson(signal * 255.0) / 255.0  # scale for stability
            read = np.random.normal(0.0, self.sensor.read_noise_std, size=y.shape)
            dark = self.sensor.dark_current
            y = np.clip(shot + read + dark, 0.0, 1.0).astype(np.float32)

        if return_flat:
            return y.squeeze() if single else y
        else:
            spatial = y.reshape(batch, h, w)
            return spatial.squeeze() if single else spatial

    def set_learned_mask(self, mask: np.ndarray) -> None:
        """Replace the optical mask with a learned pattern (values in [0,1])."""
        assert mask.shape == (self.mask_cfg.height, self.mask_cfg.width)
        self.mask = np.clip(mask, 0.0, 1.0).astype(np.float32)
        self._mixing_matrix = None  # force rebuild


def generate_mnist_like_batch(
    n_samples: int = 64,
    seed: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Lightweight synthetic digit generator for offline testing
    (avoids heavy torchvision dependency in minimal environments).
    Produces crude but class-separable 28x28 digits.
    """
    rng = np.random.default_rng(seed)
    images = np.zeros((n_samples, 28, 28), dtype=np.float32)
    labels = rng.integers(0, 10, size=n_samples)

    for i, lab in enumerate(labels):
        # Simple stroke patterns that differ by class
        cx, cy = 14, 14
        if lab == 0:  # circle-ish
            for t in np.linspace(0, 2 * np.pi, 40):
                x = int(cx + 8 * np.cos(t))
                y = int(cy + 10 * np.sin(t))
                if 0 <= x < 28 and 0 <= y < 28:
                    images[i, y, x] = 1.0
        elif lab == 1:  # vertical bar
            images[i, 4:24, 13:15] = 1.0
        elif lab == 2:
            images[i, 5, 8:20] = 1.0
            images[i, 5:14, 19] = 1.0
            images[i, 14, 8:20] = 1.0
            images[i, 14:23, 8] = 1.0
            images[i, 22, 8:20] = 1.0
        else:
            # Random blob + class-dependent offset
            images[i, 8:20, 8:20] = rng.random((12, 12)) > 0.6
            images[i] = np.roll(images[i], lab % 5, axis=0)

        # Soft blur
        from scipy.ndimage import gaussian_filter
        images[i] = gaussian_filter(images[i], sigma=0.7)
        images[i] = (images[i] - images[i].min()) / (images[i].max() + 1e-8)

    return images, labels


if __name__ == "__main__":
    enc = OpticalEncoder()
    img = np.random.rand(28, 28).astype(np.float32)
    meas = enc.encode(img)
    print("Mask shape:", enc.mask.shape)
    print("Measurement shape:", meas.shape)
    print("Measurement energy:", float(meas.sum()))
    print("OpticalEncoder self-test OK")
