# 🧑‍🔬 Frequently Asked Questions (FAQ) — Aperture Optical AI Platform

**Cloud Dynasty · Beyond Boundaries, Beyond Time.**

---

## General Questions

### What is Aperture Optical AI Platform?
Aperture is a modular lensless coded-aperture optical encoder simulation, generative reconstruction lab, and computational imaging platform built under Cloud Dynasty. It demonstrates how a smartphone camera sensor placed behind a thin coded-aperture mask can act as an analog optical pre-processor paired with lightweight digital AI backends.

### Why was this project created?
Traditional generative and vision AI depend heavily on power-hungry GPUs or dedicated NPUs. Aperture explores whether open-source optical computing concepts—combining coded apertures, wave-optics modeling, and compressed sensing—can help unlock efficient AI workflows for low-end devices.

### Who can use this project?
Students, independent researchers, optical computing enthusiasts, frontend/backend TypeScript developers, and hardware makers building low-cost lensless camera prototypes on older Android phones.

---

## Installation Questions

### How do I install this project?
1. Clone the repository: `git clone https://github.com/Vedrathod21/aperture-optical-ai.git`
2. Move into the project folder: `cd aperture-optical-ai`
3. Install dependencies: `npm install`
4. Start the development server: `npm run dev`
5. Open `http://localhost:3000` in your browser.

### What are the requirements?
- **Node.js** `>= 20` (tested with Node.js 22)
- **npm** `>= 9`
- A modern desktop or mobile browser (Chrome, Firefox, Edge, Safari)
- Optional: a webcam/phone camera for live frame capture in the Optical Lab tab

No Python environment, GPU, or external API key is required for the current web platform.

---

## Technical Questions

### Which technologies are used?
- **Frontend:** React 19, TypeScript, Vite 6, Tailwind CSS v4, HTML5 Canvas, inline SVG
- **Backend:** Node.js, Express 4, `tsx`
- **Optical & ML Engine:** Custom 2D radix-2 Cooley-Tukey FFT Fresnel propagation, spatial PSF convolution, CMOS sensor physics (read/shot/dark noise, PRNU, temperature scaling, bit-depth quantization), Logistic Regression, 2-layer ReLU MLP, L2 Conjugate Gradient, L1 ISTA, and Fisher-ratio mask optimization
- **Reporting:** `docx` (binary `.docx`) and `jspdf` (binary `.pdf`)

### Can I modify the source code?
Yes. The codebase is organized into clean, self-contained modules inside `server/` (optics, ML backends, reconstruction, optimizer, reports, tests) and `src/components/` (UI views and visualizers). After editing, run `npm run lint`, `npm run build`, and the 16-check verification suite to verify nothing broke.

### Does it support APIs?
Yes. The Express server exposes JSON and binary REST APIs on port `3000`, including `/api/experiment`, `/api/encode`, `/api/predict`, `/api/generative`, `/api/optimize-mask`, `/api/mask-comparison`, `/api/noise-sweep`, `/api/scenarios`, `/api/intelligence`, `/api/reports/docx`, `/api/reports/pdf`, and `/api/tests`. See [`README.md`](./README.md) for the full table.

### Does this run on real camera hardware or real MNIST data?
Not yet in the browser simulation. Current benchmarks use synthetic `28×28` datasets (`synthetic_digits`, `synthetic_fashion`, `synthetic_shapes`). Live browser camera frames and safe image uploads (`PNG`, `JPEG`, `WebP`, up to `5 MB`) can be encoded through the simulated optics, and `Hardware` exports printable `1:1 mm` SVG photomasks for physical Android Camera2 RAW experiments.

---

## Contribution Questions

### How can I contribute?
Read [`CONTRIBUTING.md`](./CONTRIBUTING.md), fork the repository, create a feature branch, implement your changes with clean TypeScript code, verify with `npm run lint`, `npm run build`, and the 16-check test suite, and open a Pull Request.

### How can I report bugs?
Open an issue on GitHub using [`.github/ISSUE_TEMPLATE/bug_report.md`](./.github/ISSUE_TEMPLATE/bug_report.md). Include clear reproduction steps, expected vs actual behavior, your OS/Node version, and any relevant logs or screenshots.

---

## Support

- **Creator Profile:** [`AUTHOR/ABOUT.md`](./AUTHOR/ABOUT.md)
- **GitHub:** [https://github.com/Vedrathod21](https://github.com/Vedrathod21)
- **Email:** `vedrathod2003@gmail.com`
- **Documentation:** [`README.md`](./README.md), [`docs/PHYSICAL_BUILD_GUIDE.md`](./docs/PHYSICAL_BUILD_GUIDE.md), [`docs/ARCHITECTURE_AND_AUDIT.md`](./docs/ARCHITECTURE_AND_AUDIT.md)
