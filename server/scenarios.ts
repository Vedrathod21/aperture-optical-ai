/**
 * Executable What-If Scenario & Stress-Test Engine (Engine 10)
 * Runs real simulations across Best-Case, Expected-Case, and Worst-Case
 * physical sensor operating conditions — zero fabricated numbers.
 */

import { OpticalEncoder, DatasetId, PropagationMode, MaskType, generateSyntheticDataset, generateSingleDigit } from "./opticalEncoder.ts";
import { trainOpticalModel, ModelType } from "./models.ts";
import { reconstructConjugateGradient, computeImageMetrics } from "./generativeEncoder.ts";

export interface ScenarioResult {
  id: "best_case" | "expected_case" | "worst_case";
  label: string;
  description: string;
  conditions: {
    read_noise_std: number;
    temperature_c: number;
    prnu_std: number;
    bit_depth: number;
    enable_quantization: boolean;
    exposure: number;
  };
  train_accuracy: number;
  test_accuracy: number;
  f1_macro: number;
  psnr_db: number;
  ssim: number;
  duration_ms: number;
  mitigation: string;
}

export function runScenarioStressSuite(params: {
  dataset?: DatasetId;
  propagation_mode?: PropagationMode;
  model_type?: ModelType;
  mask_type?: MaskType;
  sparsity?: number;
  seed?: number;
} = {}): {
  scenarios: ScenarioResult[];
  delta_best_to_worst_pp: number;
  executed_at: string;
} {
  const dataset: DatasetId = params.dataset ?? "synthetic_digits";
  const propMode: PropagationMode = params.propagation_mode ?? "dense";
  const modelType: ModelType = params.model_type ?? "logistic_regression";
  const maskType: MaskType = params.mask_type ?? "random_binary";
  const sparsity = Math.max(0.2, Math.min(1.0, params.sparsity ?? 0.45));
  const seed = Math.trunc(params.seed ?? 42);

  const { images, labels } = generateSyntheticDataset(dataset, 260, seed);
  const probe = generateSingleDigit(0, seed, dataset);

  const configs: {
    id: ScenarioResult["id"];
    label: string;
    description: string;
    conditions: ScenarioResult["conditions"];
    mitigation: string;
  }[] = [
    {
      id: "best_case",
      label: "Best Case (Controlled Lab)",
      description: "Low read noise, cooled 20°C sensor, zero PRNU, full floating-point dynamic range.",
      conditions: {
        read_noise_std: 0.005,
        temperature_c: 20,
        prnu_std: 0.0,
        bit_depth: 12,
        enable_quantization: false,
        exposure: 1.0,
      },
      mitigation: "Baseline reference for physical prototype calibration.",
    },
    {
      id: "expected_case",
      label: "Expected Case (Mobile CMOS)",
      description: "Typical smartphone sensor at 32°C, σ=0.020 read noise, 1.5% PRNU, 10-bit ADC.",
      conditions: {
        read_noise_std: 0.02,
        temperature_c: 32,
        prnu_std: 0.015,
        bit_depth: 10,
        enable_quantization: true,
        exposure: 1.0,
      },
      mitigation: "Apply flat-field PRNU calibration and dark-frame subtraction before inference.",
    },
    {
      id: "worst_case",
      label: "Worst Case (Hot Low-Light Stress)",
      description: "Degraded 55°C sensor, high read noise σ=0.080, 5% PRNU, low exposure, 6-bit ADC.",
      conditions: {
        read_noise_std: 0.08,
        temperature_c: 55,
        prnu_std: 0.05,
        bit_depth: 6,
        enable_quantization: true,
        exposure: 0.55,
      },
      mitigation: "Increase exposure/frame averaging, raise ridge λ, and prefer higher mask open ratio.",
    },
  ];

  const scenarios: ScenarioResult[] = configs.map((cfg) => {
    const start = Date.now();
    const enc = new OpticalEncoder(
      {
        read_noise_std: cfg.conditions.read_noise_std,
        temperature_c: cfg.conditions.temperature_c,
        prnu_std: cfg.conditions.prnu_std,
        bit_depth: cfg.conditions.bit_depth,
        enable_quantization: cfg.conditions.enable_quantization,
        exposure: cfg.conditions.exposure,
      },
      { type: maskType, sparsity, seed },
      propMode
    );
    const out = trainOpticalModel(enc, images, labels, modelType, 28, 0.2, seed);
    const meas = enc.encodeSingle(probe, true, seed + 133);
    const recon = reconstructConjugateGradient(enc, meas, { lambda: 0.08, iterations: 22 });
    const recMetrics = computeImageMetrics(probe, recon);

    return {
      id: cfg.id,
      label: cfg.label,
      description: cfg.description,
      conditions: cfg.conditions,
      train_accuracy: out.trainMetrics.accuracy,
      test_accuracy: out.testMetrics.accuracy,
      f1_macro: out.testMetrics.f1_macro,
      psnr_db: recMetrics.psnr_db,
      ssim: recMetrics.ssim,
      duration_ms: Date.now() - start,
      mitigation: cfg.mitigation,
    };
  });

  const best = scenarios[0].test_accuracy;
  const worst = scenarios[2].test_accuracy;

  return {
    scenarios,
    delta_best_to_worst_pp: (best - worst) * 100,
    executed_at: new Date().toISOString(),
  };
}
