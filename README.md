# 🚀 Aperture — Optical AI Platform

**Cloud Dynasty · Beyond Boundaries, Beyond Time.**  
*Built on Vision, United by Purpose, Defined by Infinity.*

---

## 📌 What is this project?

**Aperture — Optical AI Platform** is a modular computational imaging and lensless coded-aperture optical encoder simulation platform. It helps developers, researchers, and students explore how an idle smartphone camera sensor with a thin coded-aperture mask can act as an analog optical pre-processor paired with lightweight digital AI backends—without requiring a dedicated GPU.

---

## 🎯 Problem Statement

Many users and developers face challenges such as:

- **High compute barriers for AI:** Running generative and vision models typically depends on expensive GPUs or specialized NPUs unavailable on low-end devices.
- **Unexplored camera-sensor optics:** Consumer smartphone camera sensors are rarely explored as open-source optical compute substrates outside academic photonics labs.
- **Fragmented simulation tools:** Testing coded-aperture masks, diffraction models, sensor noise physics, inverse reconstruction, and printable photomasks usually requires piecing together disconnected scripts.
- **Reproducibility & honesty gaps:** Optical AI prototypes often hide noise sensitivity, synthetic-vs-real dataset limitations, or failed mask optimizations instead of reporting verifiable metrics.

---

## ✨ Features

- **Cloud Dynasty Experience & Workbench:** Celestial Sovereignty design system featuring the Seven Pillars brand showcase, the Eternal Ivory Light Realm contrast section, Midnight Glass workbench panels, and full reduced-motion support.
- **Three Optical Propagation Modes:**
  - `dense` — Simplified dense random linear projection modulated by mask (fast baseline approximation).
  - `convolutional_psf` — Spatial 2D convolution using the mask-derived Point Spread Function (PSF).
  - `fresnel` — 2D Cooley-Tukey FFT Fresnel angular-spectrum wave propagation (physical diffraction model).
- **Four Coded-Aperture Masks + Multi-Layer Optics:** `random_binary`, `random_gaussian`, `mura_optimized`, and `fresnel_zone_plate`, plus `1–3` cascaded optical encoding layers with configurable sparsity, wavelength (`nm`), and mask-to-sensor gap (`mm`).
- **Physical CMOS Sensor Simulation:** Read noise (`σ`), shot noise, temperature-coupled dark current, quantum efficiency, PRNU pixel response non-uniformity, exposure, analog gain, and optional `4–16`-bit ADC quantization.
- **Swappable AI Backends & Compute Profiling:** `logistic_regression` (linear) and 2-layer ReLU `mlp`, reporting accuracy, macro precision/recall/F1, confusion matrix, parameter count, FLOPs/inference, float32 weight memory, and measured CPU latency vs a `784→128→10` digital reference.
- **Interactive Optical Lab:** Draw patterns directly on a `196×196` pad, capture frames via browser camera (`getUserMedia`), or safely upload PNG/JPEG/WebP images (decoded via Canvas, max `5 MB`) for live optical encoding, classification, and Conjugate Gradient reconstruction.
- **Generative Reconstruction & Mask Optimizer:** Compare L2 Conjugate Gradient vs L1 ISTA sparse recovery with MSE, PSNR (dB), global SSIM, residual error maps, and class-conditional synthesis. Run coordinate-wise Fisher-ratio mask optimization under a sparsity budget, view honest before-vs-after held-out accuracy deltas, and save/load masks in `localStorage`.
- **Controlled Benchmarks, Intelligence & Stress Scenarios:** Run identical-condition 4-mask comparisons, read-noise sweeps, deterministic experiment intelligence insights, and executable Best / Expected / Worst-case sensor stress scenarios.
- **Real Report Exports & 16-Check Verification Suite:** Download live populated `.docx` (`docx`) and `.pdf` (`jspdf`) reports, export experiment logs as JSON/CSV, and execute all **16 automated verification checks** (preserving all 7 original baseline checks from `Vedrathod21/aperture-optical-ai`).
- **Android Hardware Photomask Exporter:** Calculate feature pitch, Fresnel number, and Airy diffraction spot estimates; export scaled `1:1 mm` binary SVG photomasks with fiducial alignment ticks; and track a persistent physical build checklist alongside `docs/PHYSICAL_BUILD_GUIDE.md`.

---

## 🛠️ Tech Stack

- **Frontend:** React 19, TypeScript 5.7, Vite 6, Tailwind CSS v4, HTML5 Canvas & inline SVG
- **Backend / API Server:** Node.js 22, Express 4, `tsx` (ESM runtime serving Vite middleware in dev and static `dist/` in production)
- **Optical & ML Engine (Pure TypeScript):** Custom 2D radix-2 Cooley-Tukey FFT, seeded Mulberry32 PRNG, `Float32Array` matrix ops, Logistic Regression, 2-layer MLP, Conjugate Gradient (L2), ISTA (L1), Fisher-ratio Mask Optimizer
- **Report Generation:** `docx` (binary `.docx` Word reports) & `jspdf` (binary `.pdf` reports)
- **Typography:** Cormorant Garamond, Instrument Serif, Manrope, Space Grotesk, IBM Plex Mono

---

## 📥 Installation

### Prerequisites

- **Node.js** `>= 20` (tested on Node.js 22)
- **npm** `>= 9`

### Setup

```bash
git clone https://github.com/Vedrathod21/aperture-optical-ai.git
cd aperture-optical-ai
npm install
```

---

## 🚀 How to Use

### Start Development Server

```bash
npm run dev
```

The app runs on `http://localhost:3000`.

### Type-Check & Build for Production

```bash
npm run lint    # runs tsc --noEmit
npm run build   # builds client bundle into dist/
npm start       # serves production build on port 3000
```

### Run the 16-Check Automated Verification Suite (CLI)

```bash
npx tsx -e 'import { runOpticalEncoderTests } from "./server/experiment.ts"; console.log(runOpticalEncoderTests());'
```

### API Endpoints

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/api/summary` | Load saved baseline summary (`demo/experiment_summary.json`) |
| `GET` | `/api/docs/build-guide` | Load `docs/PHYSICAL_BUILD_GUIDE.md` |
| `GET` | `/api/docs/architecture` | Load `docs/ARCHITECTURE_AND_AUDIT.md` |
| `POST` | `/api/experiment` | Run full optical encoding + AI backend training experiment |
| `POST` | `/api/encode` | Encode a single synthetic sample across active optics |
| `POST` | `/api/predict` | Encode, classify, and reconstruct an uploaded/drawn `28×28` image |
| `POST` | `/api/generative` | Run L2 CG vs L1 ISTA recovery and class-conditional synthesis |
| `POST` | `/api/optimize-mask` | Run task-aware Fisher-ratio mask optimization |
| `POST` | `/api/mask-comparison` | Compare all 4 masks under identical seed, noise, and model |
| `POST` | `/api/noise-sweep` | Sweep read noise levels (`0.005`–`0.1`) |
| `POST` | `/api/scenarios` | Run Best / Expected / Worst-case sensor stress scenarios |
| `POST` | `/api/intelligence` | Analyze recorded experiment runs deterministically |
| `POST` | `/api/reports/docx` | Generate and download real binary `.docx` report |
| `POST` | `/api/reports/pdf` | Generate and download real binary `.pdf` report |
| `POST` | `/api/tests` | Run all 16 automated verification tests |

---

## 🏗️ Project Architecture

The project follows a modular architecture:

- **Input Layer:** `src/components/DrawPad.tsx` (draw pad, camera capture, Canvas-decoded image upload), sidebar configuration state in `src/App.tsx`, and synthetic benchmark generators (`synthetic_digits`, `synthetic_fashion`, `synthetic_shapes`) in `server/opticalEncoder.ts`.
- **Processing Layer:** `server/fft2d.ts` (2D radix-2 FFT Fresnel diffraction), `server/opticalEncoder.ts` (coded-aperture masks, PSF convolution, 1–3 optical layers, CMOS sensor physics & quantization), and `server/maskOptimizer.ts` (Fisher-ratio ascent optimizer).
- **Logic Layer:** `server/models.ts` (Logistic Regression & 2-layer MLP backends, compute profiler), `server/classifier.ts` (original baseline classifier port), `server/generativeEncoder.ts` (L2 CG, L1 ISTA, SSIM/PSNR/MSE metrics, controlled mask comparison), `server/scenarios.ts` (stress suite), `server/intelligence.ts` (deterministic run auditor), and `server/experiment.ts` (experiment runner & 16-test verification suite).
- **Output Layer:** `server.ts` (Express REST API + Vite middleware), `server/reports.ts` (binary DOCX/PDF generators), `src/components/CloudDynastyShowcase.tsx` (Seven Pillars & Light Realm brand architecture), `src/components/MatrixCanvas.tsx`, `src/components/MaskOptimizerPanel.tsx`, `src/components/ReportsPanel.tsx`, and `src/components/AndroidMaskExporter.tsx` (`1:1 mm` SVG photomask export).

> **Honest Scope & Limitations:** All classification and reconstruction benchmarks currently run on synthetic `28×28` datasets inside a browser/Node.js simulation. Physical Android Camera2 RAW capture, SLM hardware control, external MNIST/CIFAR-10 datasets, and physical millijoule energy measurements are not executed in this web environment.

---

## 💡 Why use this project?

- **End-to-end learning sandbox:** Move from wave optics and coded-aperture physics to classification, compressed-sensing reconstruction, and printable hardware masks in one tool.
- **Zero external AI keys or paid APIs required:** Every simulation, optimizer, and intelligence insight runs deterministically in local TypeScript.
- **Transparent, reproducible research:** Fixed seeds, real held-out accuracy deltas (never inflated), controlled mask comparisons, and 16 automated checks.
- **Hardware-ready bridge:** Export scaled `1:1 mm` binary photomask SVGs and follow the documented Android build guide (`docs/PHYSICAL_BUILD_GUIDE.md`).

---

## ❓ Frequently Asked Questions (FAQ)

**What is this project?**  
Aperture is a lensless coded-aperture optical AI simulation and computational imaging platform created under Cloud Dynasty to explore using camera sensors as analog AI pre-processors.

**Is this project free?**  
Yes, the source code is open for learning, research, and experimentation.

**How can I install it?**  
Clone the repository, run `npm install`, and start the server with `npm run dev`.

**Can developers contribute?**  
Yes! Read `CONTRIBUTING.md` for the fork, branch, test, and pull-request workflow.

**Is it suitable for beginners?**  
Yes. You can start visually in the browser by drawing digits, tweaking noise sliders, and comparing masks without writing code, then inspect the modular TypeScript backend as you learn.

For more answers, see [`FAQ.md`](./FAQ.md).

---

## 🤝 Contributing

Contributions are welcome! Please review [`CONTRIBUTING.md`](./CONTRIBUTING.md) before opening a pull request, and keep all tests passing with honest simulation metrics.

---

## 🐛 Issues and Feedback

Found a bug or have an idea? Open a GitHub Issue using [`.github/ISSUE_TEMPLATE/bug_report.md`](./.github/ISSUE_TEMPLATE/bug_report.md) with reproduction steps, expected vs actual behavior, and logs.

---

## 📄 License

Released for open research, education, and community exploration. Confirm or add a specific license file (e.g., MIT) before commercial redistribution.

---

## ⭐ Support

- Read about the creator in [`AUTHOR/ABOUT.md`](./AUTHOR/ABOUT.md).
- Star the repository at [github.com/Vedrathod21/aperture-optical-ai](https://github.com/Vedrathod21/aperture-optical-ai) if this work helps your research.
- Reach out via email at `vedrathod2003@gmail.com`.

**Repository Keywords:** `optical-computing`, `computational-imaging`, `lensless-imaging`, `coded-aperture`, `fresnel-diffraction`, `compressed-sensing`, `camera-sensor-ai`, `typescript`, `react`, `cloud-dynasty`

---
*Built on Vision. United by Purpose. Defined by Infinity.*
