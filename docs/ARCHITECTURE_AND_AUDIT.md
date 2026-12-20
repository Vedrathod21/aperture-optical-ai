# Aperture — Cloud Dynasty Architecture, Audit & Roadmap

**Organization:** Cloud Dynasty  
**Tagline:** *Beyond Boundaries. Beyond Time.*  
**Runtime:** Node.js 22 (Express + TypeScript + Vite/React)  
**Mode:** Simulation (clearly separated from physical hardware validation)

## 1. Architecture Overview

| Layer | Module | Responsibility |
|-------|--------|----------------|
| Wave Optics | `server/fft2d.ts` | Exact radix-2 Cooley-Tukey 2D FFT & Fresnel angular-spectrum propagator |
| Optical Front-End | `server/opticalEncoder.ts` | Coded-aperture masks (`random_binary`, `random_gaussian`, `mura_optimized`, `fresnel_zone_plate`, `learned`), 3 propagation modes (`dense`, `convolutional_psf`, `fresnel`), extended CMOS sensor noise physics, 3 synthetic benchmarks |
| AI Backends | `server/classifier.ts`, `server/models.ts` | Preserved `LinearClassifier` + modular `LogisticRegressionBackend` & 2-layer ReLU `MLPBackend`, Precision/Recall/Macro-F1, FLOPs/params/latency profiling |
| Reconstruction & Benchmark | `server/generativeEncoder.ts` | L2 Conjugate Gradient, L1 ISTA sparse recovery, MSE/PSNR/SSIM metrics, residual error maps, class-conditional optical synthesis, controlled 4-mask comparison |
| Scenario Stress Engine | `server/scenarios.ts` | Executable Best-Case / Expected-Case / Worst-Case CMOS sensor stress tests |
| Experiment Intelligence | `server/intelligence.ts` | Deterministic analyzer detecting overfitting, noise sensitivity, and untested configs strictly from recorded runs |
| Report Generator | `server/reports.ts` | Real binary `.docx` and `.pdf` Master Project Report export from live test and experiment records |
| Verification Suite | `server/experiment.ts` | Preserved 7 baseline tests + extended optical, sensor, MLP, reconstruction, mask comparison, edge-case, and scenario tests |
| API Server | `server.ts` | Express REST API on port 3000 with input clamping/validation and Vite middleware |
| Web Console | `src/App.tsx`, `src/components/*` | Asymmetric Split Console with Overview, Optical Lab (live draw + camera capture), Generative Lab, Experiments, Reports & Knowledge Graph, and Hardware Exporter |

## 2. Independent Audit Matrix (Levels A / B / C)

- **Level A (Technical Audit):** PASS — TypeScript strict check (`tsc --noEmit`), Vite production build, and automated Node.js verification suite all pass without errors.
- **Level B (Professional Audit):** PARTIAL — Simulation physics, sensor noise modeling, reconstruction metrics, and real DOCX/PDF reporting are production-quality; real external MNIST/CIFAR-10 binary loaders and full PyTorch/SLM training remain future work due to the sandbox runtime.
- **Level C (Master Vision Audit):** ON TRACK — Proves class signal survives lensless multiplexing across multiple propagation models and demonstrates proof-of-concept optical reconstruction & synthesis with zero fabricated energy claims.

## 3. Known Limitations & Blockers

1. **Datasets:** Only synthetic 28×28 datasets (`synthetic_digits`, `synthetic_fashion`, `synthetic_shapes`) are bundled offline; real MNIST/Fashion-MNIST/CIFAR-10/EMNIST require external dataset files.
2. **Hardware:** Android Camera2 RAW capture, USB/Raspberry Pi cameras, and programmable SLM control are software-prepared (photomask SVG export, Fresnel calculator, checklist) but **not tested on physical hardware** in this environment.
3. **Energy Benchmarks:** CPU latency, FLOPs, and parameter counts are genuinely computed/measured; physical millijoule energy-per-inference requires external power instrumentation on target mobile hardware.

## 4. Prioritized Roadmap

1. Capture real Camera2 DNG frames on an Android device using the exported 1:1 mm binary mask and calibrate the empirical PSF + dark frame + flat-field map.
2. Ingest real MNIST/CIFAR-10 subsets and compare empirical vs simulated confusion matrices.
3. Add a lightweight learned decoder (autoencoder / VAE) jointly trained with a continuous optical phase mask on GPU-equipped compute.
4. Measure wall-power / battery energy per inference on-device against a conventional CNN baseline.
