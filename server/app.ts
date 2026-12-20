import express, { Express, Request, Response } from "express";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  OpticalEncoder,
  MaskType,
  PropagationMode,
  DatasetId,
  generateSingleDigit,
  generateSyntheticDataset,
} from "./opticalEncoder.ts";
import {
  trainOpticalModel,
  OpticalBackendModel,
  ModelType,
} from "./models.ts";
import {
  runBaselineExperiment,
  runNoiseSweep,
  runOpticalEncoderTests,
  ExperimentParams,
} from "./experiment.ts";
import {
  runGenerativeEncoderLab,
  reconstructConjugateGradient,
  runMaskComparison,
} from "./generativeEncoder.ts";
import { analyzeExperiments, RecordedExperiment } from "./intelligence.ts";
import { runScenarioStressSuite } from "./scenarios.ts";
import { generateDocxReport, generatePdfReport, ReportPayload } from "./reports.ts";
import { optimizeMaskForClassification } from "./maskOptimizer.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PROJECT_ROOT = path.resolve(__dirname, "..");

function resolveDataFile(...segments: string[]): string {
  const fromCwd = path.join(process.cwd(), ...segments);
  if (fs.existsSync(fromCwd)) return fromCwd;
  return path.join(PROJECT_ROOT, ...segments);
}

function safeMaskType(value: unknown): MaskType {
  if (
    value === "random_gaussian" ||
    value === "mura_optimized" ||
    value === "fresnel_zone_plate" ||
    value === "learned"
  ) {
    return value;
  }
  return "random_binary";
}

function safePropMode(value: unknown): PropagationMode {
  if (value === "convolutional_psf" || value === "fresnel") return value;
  return "dense";
}

function safeDataset(value: unknown): DatasetId {
  if (value === "synthetic_fashion" || value === "synthetic_shapes") return value;
  return "synthetic_digits";
}

function safeModelType(value: unknown): ModelType {
  return value === "mlp" ? "mlp" : "logistic_regression";
}

function safeNumber(value: unknown, fallback: number, min: number, max: number): number {
  const n = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

export function createApiApp(): Express {
  const app = express();
  app.use(express.json({ limit: "1mb" }));

  // Lightweight readiness check for deployment verification
  app.get("/api/health", (_req: Request, res: Response) => {
    res.json({ ok: true, mode: "simulation" });
  });

  // Load saved baseline summary from demo/experiment_summary.json
  app.get("/api/summary", (_req: Request, res: Response) => {
    try {
      const summaryPath = resolveDataFile("demo", "experiment_summary.json");
      const raw = fs.readFileSync(summaryPath, "utf-8");
      res.json(JSON.parse(raw));
    } catch (err) {
      res.status(404).json({
        error: "Baseline summary not found",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Load physical build guide markdown
  app.get("/api/docs/build-guide", (_req: Request, res: Response) => {
    try {
      const docPath = resolveDataFile("docs", "PHYSICAL_BUILD_GUIDE.md");
      const content = fs.readFileSync(docPath, "utf-8");
      res.json({ content });
    } catch (err) {
      res.status(404).json({
        error: "Build guide not found",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Run full optical encoding + AI backend training experiment
  app.post("/api/experiment", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const params: ExperimentParams = {
        n_samples: Math.trunc(safeNumber(body.n_samples, 600, 100, 1000)),
        epochs: Math.trunc(safeNumber(body.epochs, 50, 10, 120)),
        seed: Math.trunc(safeNumber(body.seed, 42, 0, 999999)),
        dataset: safeDataset(body.dataset),
        propagation_mode: safePropMode(body.propagation_mode),
        model_type: safeModelType(body.model_type),
        mask_type: safeMaskType(body.mask_type),
        sparsity: safeNumber(body.sparsity, 0.45, 0.1, 1.0),
        read_noise_std: safeNumber(body.read_noise_std, 0.015, 0, 0.25),
        dark_current: safeNumber(body.dark_current, 0.005, 0, 0.1),
        quantum_efficiency: safeNumber(body.quantum_efficiency, 0.6, 0.05, 1.0),
        prnu_std: safeNumber(body.prnu_std, 0.0, 0, 0.15),
        exposure: safeNumber(body.exposure, 1.0, 0.1, 3.0),
        gain: safeNumber(body.gain, 1.0, 0.5, 4.0),
        temperature_c: safeNumber(body.temperature_c, 25, 0, 80),
        wavelength_nm: safeNumber(body.wavelength_nm, 550, 400, 750),
        distance_mm: safeNumber(body.distance_mm, 1.0, 0.2, 5.0),
        bit_depth: Math.trunc(safeNumber(body.bit_depth, 10, 4, 16)),
        enable_quantization: Boolean(body.enable_quantization),
        num_layers: Math.trunc(safeNumber(body.num_layers, 1, 1, 3)),
      };
      const result = runBaselineExperiment(params);
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error: "Experiment failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Encode a single synthetic sample across the active propagation model
  app.post("/api/encode", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const label = Math.trunc(safeNumber(body.label, 0, 0, 9));
      const seed = Math.trunc(safeNumber(body.seed, 42, 0, 999999));
      const dataset = safeDataset(body.dataset);
      const propMode = safePropMode(body.propagation_mode);
      const maskType = safeMaskType(body.mask_type);
      const sparsity = safeNumber(body.sparsity, 0.45, 0.1, 1.0);

      const image = generateSingleDigit(label, seed, dataset);
      const encoder = new OpticalEncoder(
        {
          height: 28,
          width: 28,
          read_noise_std: safeNumber(body.read_noise_std, 0.015, 0, 0.25),
          dark_current: safeNumber(body.dark_current, 0.005, 0, 0.1),
          quantum_efficiency: safeNumber(body.quantum_efficiency, 0.6, 0.05, 1.0),
          prnu_std: safeNumber(body.prnu_std, 0.0, 0, 0.15),
          exposure: safeNumber(body.exposure, 1.0, 0.1, 3.0),
          gain: safeNumber(body.gain, 1.0, 0.5, 4.0),
          temperature_c: safeNumber(body.temperature_c, 25, 0, 80),
          wavelength_nm: safeNumber(body.wavelength_nm, 550, 400, 750),
          distance_mm: safeNumber(body.distance_mm, 1.0, 0.2, 5.0),
          bit_depth: Math.trunc(safeNumber(body.bit_depth, 10, 4, 16)),
          enable_quantization: Boolean(body.enable_quantization),
          num_layers: Math.trunc(safeNumber(body.num_layers, 1, 1, 3)),
        },
        { height: 28, width: 28, type: maskType, sparsity, seed },
        propMode
      );

      const clean = encoder.encodeSingle(image, false);
      const noisy = encoder.encodeSingle(image, true, seed + label + 31);
      const psf = encoder.getPsf();

      let energy = 0;
      for (let i = 0; i < noisy.length; i++) energy += noisy[i];

      res.json({
        label,
        dataset,
        propagation_mode: propMode,
        mask_sparsity: encoder.getMaskSparsity(),
        measurement_energy: energy,
        original: Array.from(image),
        mask: Array.from(encoder.mask),
        psf: Array.from(psf),
        clean_measurement: Array.from(clean),
        noisy_measurement: Array.from(noisy),
      });
    } catch (err) {
      res.status(500).json({
        error: "Optical encode failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Cache trained encoder+model pairs by config key for interactive draw/camera inference
  const modelCache = new Map<string, { encoder: OpticalEncoder; model: OpticalBackendModel }>();

  function getOrTrainModel(
    dataset: DatasetId,
    propMode: PropagationMode,
    modelType: ModelType,
    maskType: MaskType,
    sparsity: number,
    readNoiseStd: number,
    darkCurrent: number,
    quantumEfficiency: number,
    seed: number
  ) {
    const key = [
      dataset,
      propMode,
      modelType,
      maskType,
      sparsity.toFixed(2),
      readNoiseStd.toFixed(3),
      darkCurrent.toFixed(3),
      quantumEfficiency.toFixed(2),
      seed,
    ].join("|");
    const cached = modelCache.get(key);
    if (cached) return cached;

    const { images, labels } = generateSyntheticDataset(dataset, 420, seed);
    const encoder = new OpticalEncoder(
      {
        height: 28,
        width: 28,
        read_noise_std: readNoiseStd,
        dark_current: darkCurrent,
        quantum_efficiency: quantumEfficiency,
      },
      { height: 28, width: 28, type: maskType, sparsity, seed },
      propMode
    );
    const trained = trainOpticalModel(encoder, images, labels, modelType, 35, 0.15, seed);
    const entry = { encoder, model: trained.model };
    if (modelCache.size > 6) {
      const oldest = modelCache.keys().next().value;
      if (oldest) modelCache.delete(oldest);
    }
    modelCache.set(key, entry);
    return entry;
  }

  // Classify & reconstruct an arbitrary 28x28 input (drawn pattern, camera capture, or uploaded image)
  app.post("/api/predict", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const rawPixels = body.pixels;
      if (!Array.isArray(rawPixels) || rawPixels.length !== 784) {
        res.status(400).json({ error: "Expected pixels array of length 784" });
        return;
      }

      const pixels = new Float32Array(784);
      for (let i = 0; i < 784; i++) {
        const v = Number(rawPixels[i]);
        pixels[i] = Number.isFinite(v) ? Math.max(0, Math.min(1, v)) : 0;
      }

      const dataset = safeDataset(body.dataset);
      const propMode = safePropMode(body.propagation_mode);
      const modelType = safeModelType(body.model_type);
      const maskType = safeMaskType(body.mask_type);
      const sparsity = safeNumber(body.sparsity, 0.45, 0.1, 1.0);
      const readNoiseStd = safeNumber(body.read_noise_std, 0.015, 0, 0.25);
      const darkCurrent = safeNumber(body.dark_current, 0.005, 0, 0.1);
      const quantumEfficiency = safeNumber(body.quantum_efficiency, 0.6, 0.05, 1.0);
      const seed = Math.trunc(safeNumber(body.seed, 42, 0, 999999));

      const { encoder, model } = getOrTrainModel(
        dataset,
        propMode,
        modelType,
        maskType,
        sparsity,
        readNoiseStd,
        darkCurrent,
        quantumEfficiency,
        seed
      );

      const clean = encoder.encodeSingle(pixels, false);
      const noisy = encoder.encodeSingle(pixels, true, seed + 513);
      const reconstruction = reconstructConjugateGradient(encoder, noisy, {
        lambda: 0.08,
        iterations: 24,
      });

      const probsArr = model.predictProbsOne(noisy);
      const probabilities = Array.from(probsArr);
      let bestClass = 0;
      for (let c = 1; c < probabilities.length; c++) {
        if (probabilities[c] > probabilities[bestClass]) bestClass = c;
      }

      res.json({
        predicted: bestClass,
        confidence: probabilities[bestClass],
        probabilities,
        model_type: modelType,
        propagation_mode: propMode,
        mask: Array.from(encoder.mask),
        clean_measurement: Array.from(clean),
        noisy_measurement: Array.from(noisy),
        reconstruction: Array.from(reconstruction),
      });
    } catch (err) {
      res.status(500).json({
        error: "Prediction failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Generative optical encoder co-design, L2 CG vs L1 ISTA, SSIM/PSNR/MSE, and synthesis
  app.post("/api/generative", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const result = runGenerativeEncoderLab({
        target_digit: Math.trunc(safeNumber(body.target_digit, 0, 0, 9)),
        dataset: safeDataset(body.dataset),
        mask_type: safeMaskType(body.mask_type),
        sparsity: safeNumber(body.sparsity, 0.45, 0.15, 1.0),
        read_noise_std: safeNumber(body.read_noise_std, 0.015, 0, 0.2),
        dark_current: safeNumber(body.dark_current, 0.005, 0, 0.1),
        quantum_efficiency: safeNumber(body.quantum_efficiency, 0.6, 0.1, 1.0),
        compression_ratio: safeNumber(body.compression_ratio, 0.75, 0.2, 1.0),
        regularization: safeNumber(body.regularization, 0.08, 0.005, 1.0),
        latent_spread: safeNumber(body.latent_spread, 0.35, 0, 1.5),
        seed: Math.trunc(safeNumber(body.seed, 42, 0, 999999)),
      });
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error: "Generative lab failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Controlled mask comparison under identical experimental conditions
  app.post("/api/mask-comparison", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const rows = runMaskComparison({
        dataset: safeDataset(body.dataset),
        model_type: safeModelType(body.model_type),
        propagation_mode: safePropMode(body.propagation_mode),
        sparsity: safeNumber(body.sparsity, 0.45, 0.15, 1.0),
        read_noise_std: safeNumber(body.read_noise_std, 0.015, 0, 0.2),
        n_samples: Math.trunc(safeNumber(body.n_samples, 300, 120, 500)),
        epochs: Math.trunc(safeNumber(body.epochs, 30, 15, 60)),
        seed: Math.trunc(safeNumber(body.seed, 42, 0, 999999)),
      });
      res.json({ rows });
    } catch (err) {
      res.status(500).json({
        error: "Mask comparison failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Deterministic Experiment Intelligence analyzer
  app.post("/api/intelligence", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const runs = Array.isArray(body.runs) ? (body.runs as RecordedExperiment[]) : [];
      res.json(analyzeExperiments(runs));
    } catch (err) {
      res.status(500).json({
        error: "Intelligence analysis failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Noise robustness sweep
  app.post("/api/noise-sweep", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const results = runNoiseSweep(
        Math.trunc(safeNumber(body.n_samples, 400, 100, 800)),
        Math.trunc(safeNumber(body.epochs, 40, 10, 80)),
        safeDataset(body.dataset),
        safePropMode(body.propagation_mode),
        safeModelType(body.model_type)
      );
      res.json({ results });
    } catch (err) {
      res.status(500).json({
        error: "Noise sweep failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Architecture & Audit documentation markdown
  app.get("/api/docs/architecture", (_req: Request, res: Response) => {
    try {
      const docPath = resolveDataFile("docs", "ARCHITECTURE_AND_AUDIT.md");
      const content = fs.readFileSync(docPath, "utf-8");
      res.json({ content });
    } catch (err) {
      res.status(404).json({
        error: "Architecture doc not found",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Executable Best/Expected/Worst-case sensor stress scenarios
  app.post("/api/scenarios", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const result = runScenarioStressSuite({
        dataset: safeDataset(body.dataset),
        propagation_mode: safePropMode(body.propagation_mode),
        model_type: safeModelType(body.model_type),
        mask_type: safeMaskType(body.mask_type),
        sparsity: safeNumber(body.sparsity, 0.45, 0.2, 1.0),
        seed: Math.trunc(safeNumber(body.seed, 42, 0, 999999)),
      });
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error: "Scenario suite failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Real binary DOCX Master Project Report download
  app.post("/api/reports/docx", async (req: Request, res: Response) => {
    try {
      const payload = (req.body ?? {}) as ReportPayload;
      const buf = await generateDocxReport(payload);
      res.setHeader(
        "Content-Type",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
      );
      res.setHeader("Content-Disposition", 'attachment; filename="Aperture_Master_Report.docx"');
      res.send(buf);
    } catch (err) {
      res.status(500).json({
        error: "DOCX generation failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Real binary PDF Master Project Report download
  app.post("/api/reports/pdf", (req: Request, res: Response) => {
    try {
      const payload = (req.body ?? {}) as ReportPayload;
      const buf = generatePdfReport(payload);
      res.setHeader("Content-Type", "application/pdf");
      res.setHeader("Content-Disposition", 'attachment; filename="Aperture_Master_Report.pdf"');
      res.send(buf);
    } catch (err) {
      res.status(500).json({
        error: "PDF generation failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Task-aware coded-aperture mask optimizer (Fisher-ratio ascent under sparsity budget)
  app.post("/api/optimize-mask", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const result = optimizeMaskForClassification({
        dataset: safeDataset(body.dataset),
        propagation_mode: safePropMode(body.propagation_mode),
        model_type: safeModelType(body.model_type),
        target_sparsity: safeNumber(body.target_sparsity, 0.45, 0.2, 0.9),
        read_noise_std: safeNumber(body.read_noise_std, 0.015, 0, 0.2),
        iterations: Math.trunc(safeNumber(body.iterations, 6, 2, 10)),
        n_samples: Math.trunc(safeNumber(body.n_samples, 260, 160, 400)),
        seed: Math.trunc(safeNumber(body.seed, 42, 0, 999999)),
      });
      res.json(result);
    } catch (err) {
      res.status(500).json({
        error: "Mask optimization failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // 16-test verification suite (7 original + 9 extended)
  app.post("/api/tests", (_req: Request, res: Response) => {
    try {
      res.json(runOpticalEncoderTests());
    } catch (err) {
      res.status(500).json({
        error: "Test runner failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  return app;
}
