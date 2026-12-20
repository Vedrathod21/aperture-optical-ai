import express, { Request, Response } from "express";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  OpticalEncoder,
  MaskType,
  generateSingleDigit,
} from "./server/opticalEncoder.ts";
import {
  runBaselineExperiment,
  runNoiseSweep,
  runOpticalEncoderTests,
  ExperimentParams,
} from "./server/experiment.ts";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const PORT = 3000;
const HOST = "0.0.0.0";

function safeMaskType(value: unknown): MaskType {
  if (value === "random_gaussian" || value === "learned") return value;
  return "random_binary";
}

function safeNumber(value: unknown, fallback: number, min: number, max: number): number {
  const n = typeof value === "number" ? value : Number(value);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: "1mb" }));

  // Load saved baseline summary from demo/experiment_summary.json
  app.get("/api/summary", (_req: Request, res: Response) => {
    try {
      const summaryPath = path.join(__dirname, "demo", "experiment_summary.json");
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
      const docPath = path.join(__dirname, "docs", "PHYSICAL_BUILD_GUIDE.md");
      const content = fs.readFileSync(docPath, "utf-8");
      res.json({ content });
    } catch (err) {
      res.status(404).json({
        error: "Build guide not found",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Run full optical encoding + linear classifier training experiment
  app.post("/api/experiment", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const params: ExperimentParams = {
        n_samples: Math.trunc(safeNumber(body.n_samples, 600, 100, 1000)),
        epochs: Math.trunc(safeNumber(body.epochs, 50, 10, 120)),
        seed: Math.trunc(safeNumber(body.seed, 42, 0, 999999)),
        mask_type: safeMaskType(body.mask_type),
        sparsity: safeNumber(body.sparsity, 0.45, 0.1, 1.0),
        read_noise_std: safeNumber(body.read_noise_std, 0.015, 0, 0.25),
        dark_current: safeNumber(body.dark_current, 0.005, 0, 0.1),
        quantum_efficiency: safeNumber(body.quantum_efficiency, 0.6, 0.05, 1.0),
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

  // Encode a single synthetic digit through the optical encoder
  app.post("/api/encode", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const label = Math.trunc(safeNumber(body.label, 0, 0, 9));
      const seed = Math.trunc(safeNumber(body.seed, 42, 0, 999999));
      const maskType = safeMaskType(body.mask_type);
      const sparsity = safeNumber(body.sparsity, 0.45, 0.1, 1.0);
      const readNoiseStd = safeNumber(body.read_noise_std, 0.015, 0, 0.25);
      const darkCurrent = safeNumber(body.dark_current, 0.005, 0, 0.1);
      const quantumEfficiency = safeNumber(body.quantum_efficiency, 0.6, 0.05, 1.0);

      const image = generateSingleDigit(label, seed);
      const encoder = new OpticalEncoder(
        {
          height: 28,
          width: 28,
          read_noise_std: readNoiseStd,
          dark_current: darkCurrent,
          quantum_efficiency: quantumEfficiency,
        },
        {
          height: 28,
          width: 28,
          type: maskType,
          sparsity,
          seed,
        }
      );

      const clean = encoder.encodeSingle(image, false);
      const noisy = encoder.encodeSingle(image, true, seed + label + 31);

      let energy = 0;
      for (let i = 0; i < noisy.length; i++) energy += noisy[i];

      res.json({
        label,
        mask_sparsity: encoder.getMaskSparsity(),
        measurement_energy: energy,
        original: Array.from(image),
        mask: Array.from(encoder.mask),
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

  // Run robustness noise sweep
  app.post("/api/noise-sweep", (req: Request, res: Response) => {
    try {
      const body = (req.body ?? {}) as Record<string, unknown>;
      const nSamples = Math.trunc(safeNumber(body.n_samples, 400, 100, 800));
      const epochs = Math.trunc(safeNumber(body.epochs, 40, 10, 80));
      const results = runNoiseSweep(nSamples, epochs);
      res.json({ results });
    } catch (err) {
      res.status(500).json({
        error: "Noise sweep failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  // Run unit and integration tests ported from tests/test_optical_encoder.py
  app.post("/api/tests", (_req: Request, res: Response) => {
    try {
      const report = runOpticalEncoderTests();
      res.json(report);
    } catch (err) {
      res.status(500).json({
        error: "Test runner failed",
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  });

  const isProd = process.env.NODE_ENV === "production";
  if (isProd) {
    const distPath = path.join(__dirname, "dist");
    app.use(express.static(distPath));
    app.get("*", (_req: Request, res: Response) => {
      res.sendFile(path.join(distPath, "index.html"));
    });
  } else {
    const { createServer: createViteServer } = await import("vite");
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: "spa",
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, HOST, () => {
    console.log(`Aperture Optical AI Simulator listening on http://${HOST}:${PORT}`);
  });
}

createServer().catch((err) => {
  console.error("Failed to start server:", err);
  process.exit(1);
});
