/**
 * Aperture Experiment Runner & Verification Tests
 * TypeScript port of src/experiment.py and tests/test_optical_encoder.py.
 */

import {
  OpticalEncoder,
  MaskType,
  generateMnistLikeBatch,
  SeededRNG,
} from "./opticalEncoder.ts";
import { trainOpticalClassifier } from "./classifier.ts";

export interface ExperimentParams {
  n_samples?: number;
  epochs?: number;
  seed?: number;
  mask_type?: MaskType;
  sparsity?: number;
  read_noise_std?: number;
  dark_current?: number;
  quantum_efficiency?: number;
}

export interface ExperimentSummary {
  project: string;
  mode: string;
  n_samples: number;
  epochs: number;
  mask_type: string;
  mask_sparsity: number;
  train_accuracy: number;
  test_accuracy: number;
  measurement_dim: number;
  status: "VERIFIED" | "LOW_SIGNAL";
}

export interface SamplePreview {
  original: number[];
  measurement: number[];
  label: number;
  predicted: number;
}

export interface ExperimentRunResult {
  summary: ExperimentSummary;
  history: number[];
  mask: number[];
  samples: SamplePreview[];
  confusion: number[][];
  duration_ms: number;
}

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

export function runBaselineExperiment(params: ExperimentParams = {}): ExperimentRunResult {
  const start = Date.now();
  const nSamples = Math.trunc(clamp(params.n_samples ?? 600, 100, 1000));
  const epochs = Math.trunc(clamp(params.epochs ?? 50, 10, 120));
  const seed = Math.trunc(params.seed ?? 42);
  const maskType: MaskType =
    params.mask_type === "random_gaussian" || params.mask_type === "learned"
      ? params.mask_type
      : "random_binary";
  const sparsity = clamp(params.sparsity ?? 0.45, 0.1, 1.0);
  const readNoiseStd = clamp(params.read_noise_std ?? 0.015, 0, 0.25);
  const darkCurrent = clamp(params.dark_current ?? 0.005, 0, 0.1);
  const quantumEfficiency = clamp(params.quantum_efficiency ?? 0.6, 0.05, 1.0);

  const { images, labels } = generateMnistLikeBatch(nSamples, seed);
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

  const results = trainOpticalClassifier(encoder, images, labels, epochs, 0.2, seed);

  // Build 10x10 confusion matrix on test set
  const confusion: number[][] = Array.from({ length: 10 }, () => Array(10).fill(0));
  for (let i = 0; i < results.yTest.length; i++) {
    confusion[results.yTest[i]][results.testPreds[i]] += 1;
  }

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

  const summary: ExperimentSummary = {
    project: "Aperture",
    mode: "simulation",
    n_samples: nSamples,
    epochs,
    mask_type: maskType,
    mask_sparsity: encoder.getMaskSparsity(),
    train_accuracy: results.trainAcc,
    test_accuracy: results.testAcc,
    measurement_dim: results.XTest[0].length,
    status: results.testAcc > 0.25 ? "VERIFIED" : "LOW_SIGNAL",
  };

  return {
    summary,
    history: results.history,
    mask: Array.from(encoder.mask),
    samples,
    confusion,
    duration_ms: Date.now() - start,
  };
}

export interface NoiseSweepPoint {
  noise_std: number;
  train_acc: number;
  test_acc: number;
}

export function runNoiseSweep(nSamples = 400, epochs = 40): NoiseSweepPoint[] {
  const { images, labels } = generateMnistLikeBatch(nSamples, 7);
  const levels = [0.005, 0.02, 0.05, 0.1];
  const results: NoiseSweepPoint[] = [];

  for (const noise of levels) {
    const encoder = new OpticalEncoder(
      { read_noise_std: noise },
      { seed: 7, type: "random_binary", sparsity: 0.5 }
    );
    const out = trainOpticalClassifier(encoder, images, labels, epochs, 0.2, 123);
    results.push({
      noise_std: noise,
      train_acc: out.trainAcc,
      test_acc: out.testAcc,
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
 * Port of tests/test_optical_encoder.py (7 verification checks).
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
      const norm = Math.sqrt(sq);
      maxDiff = Math.max(maxDiff, Math.abs(norm - 1.0));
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
    const res = trainOpticalClassifier(enc, images, labels, 30, 0.2, 123);
    assert(
      res.testAcc > 0.15,
      `Optical channel lost signal: test_acc=${res.testAcc.toFixed(3)} (chance=0.10)`
    );
    return `test_acc=${(res.testAcc * 100).toFixed(1)}% (> 15% threshold, chance=10%)`;
  });

  run("test_learned_mask_interface", () => {
    const enc = new OpticalEncoder();
    const rng = new SeededRNG(21);
    const nextMask = Float32Array.from({ length: 784 }, () => rng.random());
    enc.setLearnedMask(nextMask);
    let maxErr = 0;
    for (let i = 0; i < 784; i++) {
      maxErr = Math.max(maxErr, Math.abs(enc.mask[i] - nextMask[i]));
    }
    assert(maxErr < 1e-6, `Mask mismatch: ${maxErr}`);
    const A = enc.getMixingMatrix();
    assert(A.length === 784 * 784, "Failed to rebuild mixing matrix");
    return `mask updated, mixing matrix rebuilt`;
  });

  return {
    all_passed: results.every((r) => r.passed),
    results,
  };
}
