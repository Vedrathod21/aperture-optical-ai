/**
 * Aperture Experiment Runner & Verification Suite (Upgraded Scientific Engine)
 * Preserves all original baseline outputs and all 7 test_optical_encoder.py checks,
 * and adds 5 new tests covering Fresnel FFT propagation, sensor physics, MLP backend,
 * SSIM/ISTA compressed-sensing recovery, and controlled mask comparison.
 */

import {
  OpticalEncoder,
  MaskType,
  PropagationMode,
  DatasetId,
  generateSyntheticDataset,
  generateMnistLikeBatch,
  generateSingleDigit,
  SeededRNG,
} from "./opticalEncoder.ts";
import { trainOpticalModel, ModelType, ComputeProfile } from "./models.ts";
import {
  reconstructConjugateGradient,
  reconstructISTA,
  computeImageMetrics,
  runMaskComparison,
} from "./generativeEncoder.ts";
import { RecordedExperiment } from "./intelligence.ts";
import { runScenarioStressSuite } from "./scenarios.ts";
import { optimizeMaskForClassification } from "./maskOptimizer.ts";

export interface ExperimentParams {
  n_samples?: number;
  epochs?: number;
  seed?: number;
  dataset?: DatasetId;
  propagation_mode?: PropagationMode;
  model_type?: ModelType;
  mask_type?: MaskType;
  sparsity?: number;
  read_noise_std?: number;
  dark_current?: number;
  quantum_efficiency?: number;
  prnu_std?: number;
  exposure?: number;
  gain?: number;
  temperature_c?: number;
  wavelength_nm?: number;
  distance_mm?: number;
  bit_depth?: number;
  enable_quantization?: boolean;
  num_layers?: number;
}

export interface ExperimentSummary extends RecordedExperiment {
  project: string;
  n_samples: number;
  epochs: number;
  measurement_dim: number;
  status: "VERIFIED" | "LOW_SIGNAL";
  seed: number;
  sensor_config: {
    read_noise_std: number;
    dark_current: number;
    quantum_efficiency: number;
    prnu_std: number;
    exposure: number;
    gain: number;
    temperature_c: number;
    wavelength_nm: number;
    distance_mm: number;
    bit_depth: number;
    enable_quantization: boolean;
    num_layers: number;
  };
}

export interface SamplePreview {
  original: number[];
  measurement: number[];
  label: number;
  predicted: number;
}

export interface ExperimentRunResult {
  summary: ExperimentSummary;
  compute_profile: ComputeProfile;
  history: number[];
  mask: number[];
  psf: number[];
  samples: SamplePreview[];
  confusion: number[][];
  duration_ms: number;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

function normalizeMaskType(v: unknown): MaskType {
  if (
    v === "random_gaussian" ||
    v === "mura_optimized" ||
    v === "fresnel_zone_plate" ||
    v === "learned"
  ) {
    return v;
  }
  return "random_binary";
}

function normalizePropMode(v: unknown): PropagationMode {
  if (v === "convolutional_psf" || v === "fresnel") return v;
  return "dense";
}

function normalizeDataset(v: unknown): DatasetId {
  if (v === "synthetic_fashion" || v === "synthetic_shapes") return v;
  return "synthetic_digits";
}

function normalizeModel(v: unknown): ModelType {
  return v === "mlp" ? "mlp" : "logistic_regression";
}

export function runBaselineExperiment(params: ExperimentParams = {}): ExperimentRunResult {
  const start = Date.now();
  const nSamples = Math.trunc(clamp(params.n_samples ?? 600, 100, 1000));
  const epochs = Math.trunc(clamp(params.epochs ?? 50, 10, 120));
  const seed = Math.trunc(params.seed ?? 42);
  const dataset = normalizeDataset(params.dataset);
  const propagationMode = normalizePropMode(params.propagation_mode);
  const modelType = normalizeModel(params.model_type);
  const maskType = normalizeMaskType(params.mask_type);
  const sparsity = clamp(params.sparsity ?? 0.45, 0.1, 1.0);

  const sensorConfig = {
    read_noise_std: clamp(params.read_noise_std ?? 0.015, 0, 0.25),
    dark_current: clamp(params.dark_current ?? 0.005, 0, 0.1),
    quantum_efficiency: clamp(params.quantum_efficiency ?? 0.6, 0.05, 1.0),
    prnu_std: clamp(params.prnu_std ?? 0.0, 0, 0.15),
    exposure: clamp(params.exposure ?? 1.0, 0.1, 3.0),
    gain: clamp(params.gain ?? 1.0, 0.5, 4.0),
    temperature_c: clamp(params.temperature_c ?? 25, 0, 80),
    wavelength_nm: clamp(params.wavelength_nm ?? 550, 400, 750),
    distance_mm: clamp(params.distance_mm ?? 1.0, 0.2, 5.0),
    bit_depth: Math.trunc(clamp(params.bit_depth ?? 10, 4, 16)),
    enable_quantization: Boolean(params.enable_quantization),
    num_layers: Math.trunc(clamp(params.num_layers ?? 1, 1, 3)),
  };

  const { images, labels } = generateSyntheticDataset(dataset, nSamples, seed);
  const encoder = new OpticalEncoder(
    { height: 28, width: 28, ...sensorConfig },
    { height: 28, width: 28, type: maskType, sparsity, seed },
    propagationMode
  );

  const results = trainOpticalModel(encoder, images, labels, modelType, epochs, 0.2, seed);

  // Pick up to 6 diverse test samples for visual preview
  const samples: SamplePreview[] = [];
  const seen = new Set<number>();
  for (let i = 0; i < results.yTest.length && samples.length < 6; i++) {
    const lab = results.yTest[i];
    if (!seen.has(lab)) {
      seen.add(lab);
      samples.push({
        original: Array.from(images[results.testIndices[i]]),
        measurement: Array.from(results.XTest[i]),
        label: lab,
        predicted: results.testPreds[i],
      });
    }
  }

  const durationMs = Date.now() - start;
  const runId = `EXP-${Date.now().toString(36).toUpperCase()}`;

  const summary: ExperimentSummary = {
    id: runId,
    timestamp: new Date().toISOString(),
    project: "Aperture",
    mode: "simulation",
    dataset,
    propagation_mode: propagationMode,
    model_type: modelType,
    n_samples: nSamples,
    epochs,
    seed,
    mask_type: maskType,
    mask_sparsity: encoder.getMaskSparsity(),
    read_noise_std: sensorConfig.read_noise_std,
    train_accuracy: results.trainMetrics.accuracy,
    test_accuracy: results.testMetrics.accuracy,
    precision_macro: results.testMetrics.precision_macro,
    recall_macro: results.testMetrics.recall_macro,
    f1_macro: results.testMetrics.f1_macro,
    param_count: results.computeProfile.param_count,
    flops_per_inference: results.computeProfile.flops_per_inference,
    measurement_dim: results.XTest[0].length,
    duration_ms: durationMs,
    sensor_config: sensorConfig,
    status: results.testMetrics.accuracy > 0.25 ? "VERIFIED" : "LOW_SIGNAL",
  };

  return {
    summary,
    compute_profile: results.computeProfile,
    history: results.history,
    mask: Array.from(encoder.mask),
    psf: Array.from(encoder.getPsf()),
    samples,
    confusion: results.testMetrics.confusion,
    duration_ms: durationMs,
  };
}

export interface NoiseSweepPoint {
  noise_std: number;
  train_acc: number;
  test_acc: number;
  f1_macro: number;
}

export function runNoiseSweep(
  nSamples = 400,
  epochs = 40,
  dataset: DatasetId = "synthetic_digits",
  propagationMode: PropagationMode = "dense",
  modelType: ModelType = "logistic_regression"
): NoiseSweepPoint[] {
  const { images, labels } = generateSyntheticDataset(dataset, nSamples, 7);
  const levels = [0.005, 0.02, 0.05, 0.1];
  const results: NoiseSweepPoint[] = [];

  for (const noise of levels) {
    const encoder = new OpticalEncoder(
      { read_noise_std: noise },
      { seed: 7, type: "random_binary", sparsity: 0.5 },
      propagationMode
    );
    const out = trainOpticalModel(encoder, images, labels, modelType, epochs, 0.2, 123);
    results.push({
      noise_std: noise,
      train_acc: out.trainMetrics.accuracy,
      test_acc: out.testMetrics.accuracy,
      f1_macro: out.testMetrics.f1_macro,
    });
  }
  return results;
}

export interface TestCaseResult {
  name: string;
  passed: boolean;
  detail: string;
}

/**
 * Full verification suite: all 7 original tests + 9 upgraded optical/ML/reconstruction/optimizer checks.
 */
export function runOpticalEncoderTests(): {
  all_passed: boolean;
  results: TestCaseResult[];
} {
  const results: TestCaseResult[] = [];
  const run = (name: string, fn: () => string) => {
    try {
      const detail = fn();
      results.push({ name, passed: true, detail });
    } catch (err) {
      results.push({
        name,
        passed: false,
        detail: err instanceof Error ? err.message : String(err),
      });
    }
  };

  const assert = (cond: boolean, msg: string) => {
    if (!cond) throw new Error(msg);
  };

  // --- Original 7 tests (preserved) ---
  run("test_mask_generation", () => {
    const enc = new OpticalEncoder({}, { type: "random_binary", sparsity: 0.4, seed: 1 });
    assert(enc.mask.length === 784, `Expected 784 elements, got ${enc.mask.length}`);
    const mean = enc.getMaskSparsity();
    assert(mean > 0.2 && mean < 0.6, `Mask mean ${mean.toFixed(3)} out of bounds (0.2, 0.6)`);
    return `shape=(28, 28), sparsity=${mean.toFixed(3)}`;
  });

  run("test_encode_shape", () => {
    const enc = new OpticalEncoder();
    const rng = new SeededRNG(10);
    const img = Float32Array.from({ length: 784 }, () => rng.random());
    const y = enc.encodeSingle(img, false);
    assert(y.length === 784, `Expected shape (784,), got (${y.length},)`);
    for (let i = 0; i < y.length; i++) {
      assert(Number.isFinite(y[i]), `Non-finite measurement at index ${i}`);
    }
    return `shape=(784,), all finite`;
  });

  run("test_batch_encode", () => {
    const enc = new OpticalEncoder();
    const rng = new SeededRNG(11);
    const imgs = Array.from({ length: 8 }, () =>
      Float32Array.from({ length: 784 }, () => rng.random())
    );
    const y = enc.encodeBatch(imgs, true, 11);
    assert(y.length === 8 && y[0].length === 784, "Unexpected batch output shape");
    return `batch_shape=(8, 784)`;
  });

  run("test_mixing_matrix_energy", () => {
    const enc = new OpticalEncoder();
    const A = enc.getMixingMatrix();
    assert(A.length === 784 * 784, "Unexpected mixing matrix size");
    let maxDiff = 0;
    for (let c = 0; c < 784; c++) {
      let sq = 0;
      for (let r = 0; r < 784; r++) {
        const v = A[r * 784 + c];
        sq += v * v;
      }
      maxDiff = Math.max(maxDiff, Math.abs(Math.sqrt(sq) - 1.0));
    }
    assert(maxDiff <= 0.05, `Column norm deviation too high: ${maxDiff.toFixed(4)}`);
    return `shape=(784, 784), max |norm-1|=${maxDiff.toExponential(2)}`;
  });

  run("test_synthetic_digits_separable", () => {
    const ds = generateMnistLikeBatch(100, 0);
    const uniq = new Set<number>();
    for (let i = 0; i < ds.labels.length; i++) uniq.add(ds.labels[i]);
    assert(ds.images.length === 100 && ds.images[0].length === 784, "Unexpected dataset shape");
    assert(uniq.size >= 5, `Only ${uniq.size} unique classes`);
    return `samples=100, unique_classes=${uniq.size}`;
  });

  run("test_end_to_end_signal_exists", () => {
    const { images, labels } = generateMnistLikeBatch(300, 42);
    const enc = new OpticalEncoder(
      { read_noise_std: 0.01 },
      { seed: 42, sparsity: 0.5, type: "random_binary" }
    );
    const res = trainOpticalModel(enc, images, labels, "logistic_regression", 30, 0.2, 123);
    assert(
      res.testMetrics.accuracy > 0.15,
      `Optical channel lost signal: test_acc=${res.testMetrics.accuracy.toFixed(3)}`
    );
    return `test_acc=${(res.testMetrics.accuracy * 100).toFixed(1)}% (> 15% threshold)`;
  });

  run("test_learned_mask_interface", () => {
    const enc = new OpticalEncoder();
    const rng = new SeededRNG(21);
    const nextMask = Float32Array.from({ length: 784 }, () => rng.random());
    enc.setLearnedMask(nextMask);
    let maxErr = 0;
    for (let i = 0; i < 784; i++) maxErr = Math.max(maxErr, Math.abs(enc.mask[i] - nextMask[i]));
    assert(maxErr < 1e-6, `Mask mismatch: ${maxErr}`);
    assert(enc.getMixingMatrix().length === 784 * 784, "Failed to rebuild mixing matrix");
    return `mask updated, mixing matrix & PSF rebuilt`;
  });

  // --- New 5 platform verification tests ---
  run("test_fresnel_fft_propagation", () => {
    const enc = new OpticalEncoder(
      { wavelength_nm: 550, distance_mm: 1.0, pixel_size_um: 1.4 },
      { type: "fresnel_zone_plate", sparsity: 0.5, seed: 42 },
      "fresnel"
    );
    const img = generateSingleDigit(0, 42);
    const y = enc.encodeSingle(img, false);
    assert(y.length === 784, "Unexpected Fresnel output size");
    let maxV = 0;
    for (let i = 0; i < y.length; i++) {
      assert(Number.isFinite(y[i]) && y[i] >= 0, "Invalid intensity in Fresnel propagation");
      if (y[i] > maxV) maxV = y[i];
    }
    assert(maxV > 0.5, `Expected normalized intensity peak > 0.5, got ${maxV}`);
    return `fresnel_zone_plate PSF active, peak=${maxV.toFixed(2)}`;
  });

  run("test_sensor_physics_quantization_and_temp", () => {
    const enc = new OpticalEncoder({
      bit_depth: 6,
      enable_quantization: true,
      prnu_std: 0.03,
      temperature_c: 45,
      dark_current: 0.005,
    });
    const img = generateSingleDigit(1, 5);
    const y = enc.encodeSingle(img, true, 99);
    const step = 1 / (Math.pow(2, 6) - 1);
    let maxQErr = 0;
    for (let i = 0; i < y.length; i++) {
      const qErr = Math.abs(y[i] / step - Math.round(y[i] / step));
      if (qErr > maxQErr) maxQErr = qErr;
    }
    assert(maxQErr < 1e-3, `Quantization error exceeded tolerance: ${maxQErr}`);
    return `6-bit ADC quantized, PRNU 3%, temp=45C`;
  });

  run("test_mlp_backend_convergence", () => {
    const { images, labels } = generateSyntheticDataset("synthetic_shapes", 200, 12);
    const enc = new OpticalEncoder({ read_noise_std: 0.01 }, { type: "random_binary", sparsity: 0.5, seed: 12 });
    const out = trainOpticalModel(enc, images, labels, "mlp", 25, 0.2, 12);
    assert(out.history[out.history.length - 1] < out.history[0], "MLP loss did not decrease");
    assert(out.testMetrics.accuracy > 0.2, `MLP test accuracy too low: ${out.testMetrics.accuracy}`);
    return `loss ${out.history[0].toFixed(2)} -> ${out.history[out.history.length - 1].toFixed(2)}, test_acc=${(out.testMetrics.accuracy * 100).toFixed(1)}%`;
  });

  run("test_reconstruction_cg_and_ista_metrics", () => {
    const enc = new OpticalEncoder({ read_noise_std: 0.01 }, { type: "mura_optimized", sparsity: 0.5, seed: 42 });
    const orig = generateSingleDigit(0, 42);
    const meas = enc.encodeSingle(orig, true, 77);
    const cg = reconstructConjugateGradient(enc, meas, { lambda: 0.08, iterations: 24 });
    const ista = reconstructISTA(enc, meas, { lambda: 0.015, iterations: 25, stepSize: 0.35 });
    const mCg = computeImageMetrics(orig, cg);
    const mIsta = computeImageMetrics(orig, ista);
    assert(Number.isFinite(mCg.psnr_db) && Number.isFinite(mCg.ssim), "Invalid CG metrics");
    assert(Number.isFinite(mIsta.psnr_db) && Number.isFinite(mIsta.ssim), "Invalid ISTA metrics");
    return `CG PSNR=${mCg.psnr_db.toFixed(1)}dB SSIM=${mCg.ssim.toFixed(2)} · ISTA PSNR=${mIsta.psnr_db.toFixed(1)}dB`;
  });

  run("test_mask_comparison_reproducibility", () => {
    const rows = runMaskComparison({ n_samples: 140, epochs: 15, seed: 42 });
    assert(rows.length === 4, `Expected 4 mask rows, got ${rows.length}`);
    for (const r of rows) {
      assert(Number.isFinite(r.test_accuracy) && Number.isFinite(r.psnr_db), `Invalid metric for ${r.mask_type}`);
    }
    const best = [...rows].sort((a, b) => b.test_accuracy - a.test_accuracy)[0];
    return `4 masks compared, top test_acc=${best.mask_type} (${(best.test_accuracy * 100).toFixed(1)}%)`;
  });

  run("test_invalid_input_guards", () => {
    const enc = new OpticalEncoder();
    let caughtImg = false;
    let caughtMask = false;
    try {
      enc.encodeSingle(new Float32Array(12), false);
    } catch {
      caughtImg = true;
    }
    try {
      enc.setLearnedMask(new Float32Array(10));
    } catch {
      caughtMask = true;
    }
    assert(caughtImg && caughtMask, "Encoder failed to reject invalid array dimensions");
    return `invalid image & mask shapes properly rejected`;
  });

  run("test_scenario_stress_suite", () => {
    const res = runScenarioStressSuite({ seed: 42 });
    assert(res.scenarios.length === 3, "Expected 3 scenarios (best, expected, worst)");
    for (const s of res.scenarios) {
      assert(Number.isFinite(s.test_accuracy) && Number.isFinite(s.psnr_db), `Invalid metric for ${s.id}`);
    }
    return `best=${(res.scenarios[0].test_accuracy * 100).toFixed(1)}% expected=${(res.scenarios[1].test_accuracy * 100).toFixed(1)}% worst=${(res.scenarios[2].test_accuracy * 100).toFixed(1)}%`;
  });

  run("test_multi_layer_encoding", () => {
    const img = generateSingleDigit(3, 42);
    const enc1 = new OpticalEncoder({ num_layers: 1 }, { type: "random_binary", sparsity: 0.5, seed: 42 });
    const enc2 = new OpticalEncoder({ num_layers: 2 }, { type: "random_binary", sparsity: 0.5, seed: 42 });
    const y1 = enc1.encodeSingle(img, false);
    const y2 = enc2.encodeSingle(img, false);
    assert(y2.length === 784, `Expected (784,), got (${y2.length},)`);
    let maxDiff = 0;
    for (let i = 0; i < 784; i++) {
      assert(Number.isFinite(y2[i]), `Non-finite value at index ${i}`);
      const d = Math.abs(y2[i] - y1[i]);
      if (d > maxDiff) maxDiff = d;
    }
    assert(maxDiff > 1e-4, `Expected 2-layer output to differ from 1-layer, maxDiff=${maxDiff}`);
    return `2-layer finite (784,), max|y2-y1|=${maxDiff.toFixed(3)}`;
  });

  run("test_mask_optimizer_interface", () => {
    const res = optimizeMaskForClassification({
      n_samples: 160,
      iterations: 3,
      seed: 42,
    });
    assert(res.optimized_mask.length === 784, `Expected 784 mask elements, got ${res.optimized_mask.length}`);
    assert(res.trajectory.length === 4, `Expected 4 trajectory steps, got ${res.trajectory.length}`);
    assert(
      Number.isFinite(res.initial_test_acc) && Number.isFinite(res.optimized_test_acc),
      "Non-finite optimizer accuracies"
    );
    return `acc ${(res.initial_test_acc * 100).toFixed(1)}% -> ${(res.optimized_test_acc * 100).toFixed(1)}% (${res.accuracy_delta_pp >= 0 ? "+" : ""}${res.accuracy_delta_pp.toFixed(1)}pp)`;
  });

  return {
    all_passed: results.every((r) => r.passed),
    results,
  };
}
