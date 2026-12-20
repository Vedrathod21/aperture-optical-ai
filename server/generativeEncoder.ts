/**
 * Optical Image Reconstruction, Sparse Recovery (ISTA), Mask Optimization & Benchmark
 * Supports:
 *  - L2 Tikhonov/Ridge reconstruction via Conjugate Gradient (CG)
 *  - L1 Sparse Recovery via ISTA (Iterative Shrinkage-Thresholding Algorithm)
 *  - Full image quality metrics: MSE, PSNR (dB), and SSIM
 *  - Side-by-side Mask Comparison under identical experimental conditions
 */

import {
  OpticalEncoder,
  MaskType,
  PropagationMode,
  DatasetId,
  generateSyntheticDataset,
  generateSingleDigit,
  SeededRNG,
} from "./opticalEncoder.ts";
import { trainOpticalModel, ModelType } from "./models.ts";

export interface ReconstructionMetrics {
  mse: number;
  psnr_db: number;
  ssim: number;
}

/**
 * Compute MSE, PSNR (dB), and global SSIM between two normalized [0, 1] images.
 */
export function computeImageMetrics(
  target: Float32Array,
  recon: Float32Array
): ReconstructionMetrics {
  const n = target.length;
  let sumSq = 0;
  let meanX = 0;
  let meanY = 0;
  for (let i = 0; i < n; i++) {
    const d = target[i] - recon[i];
    sumSq += d * d;
    meanX += target[i];
    meanY += recon[i];
  }
  meanX /= n;
  meanY /= n;

  let varX = 0;
  let varY = 0;
  let cov = 0;
  for (let i = 0; i < n; i++) {
    const dx = target[i] - meanX;
    const dy = recon[i] - meanY;
    varX += dx * dx;
    varY += dy * dy;
    cov += dx * dy;
  }
  varX /= Math.max(1, n - 1);
  varY /= Math.max(1, n - 1);
  cov /= Math.max(1, n - 1);

  const C1 = (0.01 * 1.0) ** 2;
  const C2 = (0.03 * 1.0) ** 2;
  const ssim =
    ((2 * meanX * meanY + C1) * (2 * cov + C2)) /
    ((meanX * meanX + meanY * meanY + C1) * (varX + varY + C2));

  const mse = sumSq / n;
  const psnr_db = mse > 1e-10 ? 10 * Math.log10(1.0 / mse) : 50;
  return { mse, psnr_db, ssim: Math.max(-1, Math.min(1, ssim)) };
}

export function computeMseAndPsnr(
  target: Float32Array,
  recon: Float32Array
): { mse: number; psnr_db: number } {
  const m = computeImageMetrics(target, recon);
  return { mse: m.mse, psnr_db: m.psnr_db };
}

/**
 * L2 Tikhonov/Ridge reconstruction via Conjugate Gradient (CG).
 * Solves min_x ||A_sub x - y_sub||_2^2 + lambda ||x||_2^2
 */
export function reconstructConjugateGradient(
  encoder: OpticalEncoder,
  measurement: Float32Array,
  options: {
    lambda?: number;
    iterations?: number;
    sampleIndices?: Int32Array;
  } = {}
): Float32Array {
  const lambda = options.lambda ?? 0.08;
  const maxIter = options.iterations ?? 28;
  const A = encoder.getMixingMatrix();
  const n = encoder.sensor.height * encoder.sensor.width;

  let rows: Int32Array;
  if (options.sampleIndices) {
    rows = options.sampleIndices;
  } else {
    const active: number[] = [];
    for (let r = 0; r < n; r++) {
      if (encoder.mask[r] > 0) active.push(r);
    }
    rows = Int32Array.from(active);
  }

  const m = rows.length;
  const b = new Float32Array(n);
  const tempM = new Float32Array(m);

  for (let i = 0; i < m; i++) {
    const r = rows[i];
    const yr = measurement[r];
    if (yr === 0) continue;
    const rowOff = r * n;
    for (let c = 0; c < n; c++) b[c] += A[rowOff + c] * yr;
  }

  const x = new Float32Array(n);
  const res = new Float32Array(b);
  const p = new Float32Array(res);
  const Ap = new Float32Array(n);

  let rsOld = 0;
  for (let i = 0; i < n; i++) rsOld += res[i] * res[i];
  if (rsOld < 1e-10) return x;

  for (let iter = 0; iter < maxIter; iter++) {
    for (let i = 0; i < m; i++) {
      const r = rows[i];
      const rowOff = r * n;
      let acc = 0;
      for (let c = 0; c < n; c++) acc += A[rowOff + c] * p[c];
      tempM[i] = acc;
    }

    for (let c = 0; c < n; c++) Ap[c] = lambda * p[c];
    for (let i = 0; i < m; i++) {
      const r = rows[i];
      const tv = tempM[i];
      if (tv === 0) continue;
      const rowOff = r * n;
      for (let c = 0; c < n; c++) Ap[c] += A[rowOff + c] * tv;
    }

    let pAp = 0;
    for (let i = 0; i < n; i++) pAp += p[i] * Ap[i];
    if (pAp < 1e-12) break;

    const alpha = rsOld / pAp;
    let rsNew = 0;
    for (let i = 0; i < n; i++) {
      x[i] += alpha * p[i];
      res[i] -= alpha * Ap[i];
      rsNew += res[i] * res[i];
    }

    if (Math.sqrt(rsNew) < 1e-5) break;
    const beta = rsNew / rsOld;
    for (let i = 0; i < n; i++) p[i] = res[i] + beta * p[i];
    rsOld = rsNew;
  }

  for (let i = 0; i < n; i++) {
    const v = x[i];
    x[i] = v < 0 ? 0 : v > 1 ? 1 : v;
  }
  return x;
}

/**
 * L1 Compressed-Sensing recovery via ISTA (Iterative Shrinkage-Thresholding Algorithm).
 * Solves min_x 0.5 ||A_sub x - y_sub||_2^2 + lambda ||x||_1 subject to x >= 0.
 */
export function reconstructISTA(
  encoder: OpticalEncoder,
  measurement: Float32Array,
  options: {
    lambda?: number;
    iterations?: number;
    stepSize?: number;
    sampleIndices?: Int32Array;
  } = {}
): Float32Array {
  const lambda = options.lambda ?? 0.015;
  const maxIter = options.iterations ?? 35;
  const step = options.stepSize ?? 0.35;
  const A = encoder.getMixingMatrix();
  const n = encoder.sensor.height * encoder.sensor.width;

  let rows: Int32Array;
  if (options.sampleIndices) {
    rows = options.sampleIndices;
  } else {
    const active: number[] = [];
    for (let r = 0; r < n; r++) {
      if (encoder.mask[r] > 0) active.push(r);
    }
    rows = Int32Array.from(active);
  }

  const m = rows.length;
  const x = new Float32Array(n);
  const residual = new Float32Array(m);
  const grad = new Float32Array(n);
  const thresh = lambda * step;

  for (let iter = 0; iter < maxIter; iter++) {
    // residual = A_sub x - y_sub
    for (let i = 0; i < m; i++) {
      const r = rows[i];
      const rowOff = r * n;
      let acc = 0;
      for (let c = 0; c < n; c++) acc += A[rowOff + c] * x[c];
      residual[i] = acc - measurement[r];
    }

    // grad = A_sub^T residual
    grad.fill(0);
    for (let i = 0; i < m; i++) {
      const r = rows[i];
      const resVal = residual[i];
      if (resVal === 0) continue;
      const rowOff = r * n;
      for (let c = 0; c < n; c++) grad[c] += A[rowOff + c] * resVal;
    }

    // Non-negative soft thresholding
    for (let c = 0; c < n; c++) {
      const z = x[c] - step * grad[c];
      const shrunk = z > thresh ? z - thresh : 0;
      x[c] = shrunk > 1 ? 1 : shrunk;
    }
  }
  return x;
}

export function buildOptimizedMask(
  seed: number,
  targetSparsity: number,
  height = 28,
  width = 28
): Float32Array {
  const n = height * width;
  const mask = new Float32Array(n);
  const rng = new SeededRNG(seed + 503);
  const activeCount = Math.max(16, Math.round(n * targetSparsity));
  const scores: { idx: number; score: number }[] = [];

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const muraParity = ((x * x + y * y) % 7) / 7;
      const radial =
        1.0 - Math.hypot(x - (width - 1) / 2, y - (height - 1) / 2) / (width * 0.72);
      scores.push({
        idx,
        score: 0.45 * muraParity + 0.25 * Math.max(0, radial) + 0.3 * rng.random(),
      });
    }
  }

  scores.sort((a, b) => b.score - a.score);
  for (let i = 0; i < activeCount; i++) mask[scores[i].idx] = 1.0;
  return mask;
}

function subsampleActiveRows(mask: Float32Array, ratio: number, seed: number): Int32Array {
  const active: number[] = [];
  for (let r = 0; r < mask.length; r++) {
    if (mask[r] > 0) active.push(r);
  }
  const keep = Math.max(12, Math.round(active.length * ratio));
  if (keep >= active.length) return Int32Array.from(active);

  const rng = new SeededRNG(seed + 777);
  const perm = rng.permutation(active.length);
  const selected = new Int32Array(keep);
  for (let i = 0; i < keep; i++) selected[i] = active[perm[i]];
  return selected;
}

export interface GenerativeLabParams {
  target_digit?: number;
  dataset?: DatasetId;
  mask_type?: MaskType;
  sparsity?: number;
  read_noise_std?: number;
  dark_current?: number;
  quantum_efficiency?: number;
  compression_ratio?: number;
  regularization?: number;
  latent_spread?: number;
  seed?: number;
}

export interface GenerativeLabResult {
  target_digit: number;
  dataset: DatasetId;
  compression_ratio: number;
  observed_pixels: number;
  total_pixels: number;
  regularization: number;
  original: number[];
  random_mask: number[];
  random_measurement: number[];
  random_recon: number[];
  random_error: number[];
  random_metrics: ReconstructionMetrics;
  optimized_mask: number[];
  optimized_measurement: number[];
  optimized_recon: number[];
  optimized_error: number[];
  optimized_metrics: ReconstructionMetrics;
  ista_recon: number[];
  ista_metrics: ReconstructionMetrics;
  synthesized_samples: {
    index: number;
    latent_measurement: number[];
    generated_image: number[];
    seed_offset: number;
  }[];
  duration_ms: number;
}

export function runGenerativeEncoderLab(
  params: GenerativeLabParams = {}
): GenerativeLabResult {
  const start = Date.now();
  const digit = Math.max(0, Math.min(9, Math.trunc(params.target_digit ?? 0)));
  const dataset: DatasetId =
    params.dataset === "synthetic_fashion" || params.dataset === "synthetic_shapes"
      ? params.dataset
      : "synthetic_digits";
  const maskType: MaskType =
    params.mask_type === "random_gaussian" ||
    params.mask_type === "mura_optimized" ||
    params.mask_type === "fresnel_zone_plate" ||
    params.mask_type === "learned"
      ? params.mask_type
      : "random_binary";
  const sparsity = Math.max(0.15, Math.min(1.0, params.sparsity ?? 0.45));
  const readNoiseStd = Math.max(0, Math.min(0.2, params.read_noise_std ?? 0.015));
  const darkCurrent = Math.max(0, Math.min(0.1, params.dark_current ?? 0.005));
  const qe = Math.max(0.1, Math.min(1.0, params.quantum_efficiency ?? 0.6));
  const compressionRatio = Math.max(0.2, Math.min(1.0, params.compression_ratio ?? 0.75));
  const lambda = Math.max(0.005, Math.min(1.0, params.regularization ?? 0.08));
  const latentSpread = Math.max(0, Math.min(1.5, params.latent_spread ?? 0.35));
  const seed = Math.trunc(params.seed ?? 42);

  const sensorCfg = {
    height: 28,
    width: 28,
    read_noise_std: readNoiseStd,
    dark_current: darkCurrent,
    quantum_efficiency: qe,
  };

  const original = generateSingleDigit(digit, seed, dataset);

  // Baseline random mask encoder + L2 CG reconstruction
  const randomEnc = new OpticalEncoder(sensorCfg, {
    height: 28,
    width: 28,
    type: maskType,
    sparsity,
    seed,
  });
  const randRows = subsampleActiveRows(randomEnc.mask, compressionRatio, seed);
  const randMeas = randomEnc.encodeSingle(original, true, seed + 101);
  const randRecon = reconstructConjugateGradient(randomEnc, randMeas, {
    lambda,
    iterations: 28,
    sampleIndices: randRows,
  });
  const randMetrics = computeImageMetrics(original, randRecon);
  const randErr = Array.from({ length: 784 }, (_, i) => Math.abs(original[i] - randRecon[i]));

  // Co-designed MURA-inspired mask + L2 CG reconstruction
  const optEnc = new OpticalEncoder(sensorCfg, {
    height: 28,
    width: 28,
    type: "learned",
    sparsity,
    seed: seed + 13,
  });
  const optMask = buildOptimizedMask(seed, sparsity, 28, 28);
  optEnc.setLearnedMask(optMask);
  const optRows = subsampleActiveRows(optEnc.mask, compressionRatio, seed + 13);
  const optMeas = optEnc.encodeSingle(original, true, seed + 202);
  const optRecon = reconstructConjugateGradient(optEnc, optMeas, {
    lambda,
    iterations: 28,
    sampleIndices: optRows,
  });
  const optMetrics = computeImageMetrics(original, optRecon);
  const optErr = Array.from({ length: 784 }, (_, i) => Math.abs(original[i] - optRecon[i]));

  // L1 Sparse Recovery (ISTA) on co-designed mask
  const istaRecon = reconstructISTA(optEnc, optMeas, {
    lambda: Math.max(0.005, lambda * 0.25),
    iterations: 35,
    stepSize: 0.35,
    sampleIndices: optRows,
  });
  const istaMetrics = computeImageMetrics(original, istaRecon);

  // Class-conditional optical synthesis from sensor-space prototypes
  const ds = generateSyntheticDataset(dataset, 160, seed + 91);
  const classMeas: Float32Array[] = [];
  for (let i = 0; i < ds.images.length; i++) {
    if (ds.labels[i] === digit) {
      classMeas.push(optEnc.encodeSingle(ds.images[i], true, seed + 1000 + i));
    }
  }
  const n = 784;
  const meanY = new Float32Array(n);
  const stdY = new Float32Array(n);
  const count = Math.max(1, classMeas.length);
  for (const m of classMeas) {
    for (let p = 0; p < n; p++) meanY[p] += m[p] / count;
  }
  for (const m of classMeas) {
    for (let p = 0; p < n; p++) {
      const d = m[p] - meanY[p];
      stdY[p] += (d * d) / count;
    }
  }
  for (let p = 0; p < n; p++) stdY[p] = Math.sqrt(stdY[p]);
  if (classMeas.length < 2) {
    meanY.set(optMeas);
    for (let p = 0; p < n; p++) stdY[p] = optEnc.mask[p] > 0 ? 0.04 : 0;
  }

  const synthesizedSamples = [0, 1, 2, 3].map((idx) => {
    const rng = new SeededRNG(seed + digit * 37 + idx * 149);
    const latentY = new Float32Array(n);
    for (let p = 0; p < n; p++) {
      if (optEnc.mask[p] === 0) continue;
      const val = meanY[p] + rng.normal(0, 1) * stdY[p] * latentSpread;
      latentY[p] = val < 0 ? 0 : val > 1 ? 1 : val;
    }
    const genImg = reconstructConjugateGradient(optEnc, latentY, {
      lambda: Math.max(0.03, lambda * 0.85),
      iterations: 26,
      sampleIndices: optRows,
    });
    return {
      index: idx + 1,
      latent_measurement: Array.from(latentY),
      generated_image: Array.from(genImg),
      seed_offset: idx * 149,
    };
  });

  return {
    target_digit: digit,
    dataset,
    compression_ratio: compressionRatio,
    observed_pixels: optRows.length,
    total_pixels: n,
    regularization: lambda,
    original: Array.from(original),
    random_mask: Array.from(randomEnc.mask),
    random_measurement: Array.from(randMeas),
    random_recon: Array.from(randRecon),
    random_error: randErr,
    random_metrics: randMetrics,
    optimized_mask: Array.from(optEnc.mask),
    optimized_measurement: Array.from(optMeas),
    optimized_recon: Array.from(optRecon),
    optimized_error: optErr,
    optimized_metrics: optMetrics,
    ista_recon: Array.from(istaRecon),
    ista_metrics: istaMetrics,
    synthesized_samples: synthesizedSamples,
    duration_ms: Date.now() - start,
  };
}

export interface MaskComparisonRow {
  mask_type: MaskType;
  actual_sparsity: number;
  train_accuracy: number;
  test_accuracy: number;
  f1_macro: number;
  psnr_db: number;
  ssim: number;
  mse: number;
  duration_ms: number;
}

/**
 * Controlled mask comparison under identical dataset, seed, noise, and AI backend.
 * Reports actual empirical numbers without assuming any mask wins.
 */
export function runMaskComparison(params: {
  dataset?: DatasetId;
  model_type?: ModelType;
  propagation_mode?: PropagationMode;
  sparsity?: number;
  read_noise_std?: number;
  n_samples?: number;
  epochs?: number;
  seed?: number;
}): MaskComparisonRow[] {
  const dataset: DatasetId = params.dataset ?? "synthetic_digits";
  const modelType: ModelType = params.model_type ?? "logistic_regression";
  const propMode: PropagationMode = params.propagation_mode ?? "dense";
  const sparsity = Math.max(0.15, Math.min(1.0, params.sparsity ?? 0.45));
  const noise = Math.max(0, Math.min(0.2, params.read_noise_std ?? 0.015));
  const nSamples = Math.max(120, Math.min(500, params.n_samples ?? 320));
  const epochs = Math.max(15, Math.min(60, params.epochs ?? 35));
  const seed = params.seed ?? 42;

  const { images, labels } = generateSyntheticDataset(dataset, nSamples, seed);
  const probeImg = generateSingleDigit(0, seed, dataset);

  const maskTypes: MaskType[] = [
    "random_binary",
    "random_gaussian",
    "mura_optimized",
    "fresnel_zone_plate",
  ];

  return maskTypes.map((mt) => {
    const start = Date.now();
    const enc = new OpticalEncoder(
      { read_noise_std: noise },
      { type: mt, sparsity, seed },
      propMode
    );
    const out = trainOpticalModel(enc, images, labels, modelType, epochs, 0.2, seed);
    const meas = enc.encodeSingle(probeImg, true, seed + 55);
    const recon = reconstructConjugateGradient(enc, meas, { lambda: 0.08, iterations: 22 });
    const recMetrics = computeImageMetrics(probeImg, recon);

    return {
      mask_type: mt,
      actual_sparsity: enc.getMaskSparsity(),
      train_accuracy: out.trainMetrics.accuracy,
      test_accuracy: out.testMetrics.accuracy,
      f1_macro: out.testMetrics.f1_macro,
      psnr_db: recMetrics.psnr_db,
      ssim: recMetrics.ssim,
      mse: recMetrics.mse,
      duration_ms: Date.now() - start,
    };
  });
}
