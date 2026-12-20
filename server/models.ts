/**
 * Modular AI Backend for Aperture Optical Measurements
 * Supports model selection without modifying the optical encoder:
 *  - logistic_regression: Single-layer linear softmax backend (baseline)
 *  - mlp: 2-layer Multi-Layer Perceptron (Input -> Hidden ReLU -> Softmax) with exact backprop
 */

import { OpticalEncoder, SeededRNG } from "./opticalEncoder.ts";
import { LinearClassifier } from "./classifier.ts";

export type ModelType = "logistic_regression" | "mlp";

export interface ClassificationMetrics {
  accuracy: number;
  precision_macro: number;
  recall_macro: number;
  f1_macro: number;
  confusion: number[][];
}

export interface ComputeProfile {
  model_type: ModelType;
  param_count: number;
  flops_per_inference: number;
  memory_bytes_f32: number;
  inference_latency_ms: number;
  digital_baseline_params: number;
  digital_baseline_flops: number;
}

export interface OpticalBackendModel {
  readonly modelType: ModelType;
  readonly paramCount: number;
  readonly flopsPerInference: number;
  predictProbsOne(x: Float32Array): Float32Array;
  predictOne(x: Float32Array): number;
  predict(X: Float32Array[]): Int32Array;
  fit(X: Float32Array[], y: Int32Array, epochs: number, batchSize?: number): number[];
}

export class LogisticRegressionBackend implements OpticalBackendModel {
  readonly modelType: ModelType = "logistic_regression";
  readonly paramCount: number;
  readonly flopsPerInference: number;
  readonly inner: LinearClassifier;

  constructor(nFeatures: number, nClasses = 10, lr = 0.08, seed = 0) {
    this.inner = new LinearClassifier(nFeatures, nClasses, lr, seed);
    this.paramCount = nFeatures * nClasses + nClasses;
    this.flopsPerInference = 2 * nFeatures * nClasses + nClasses;
  }

  predictProbsOne(x: Float32Array): Float32Array {
    const C = this.inner.nClasses;
    const F = this.inner.nFeatures;
    const probs = new Float32Array(C);
    let maxLogit = -Infinity;
    for (let c = 0; c < C; c++) {
      let acc = this.inner.b[c];
      for (let f = 0; f < F; f++) acc += x[f] * this.inner.W[f * C + c];
      probs[c] = acc;
      if (acc > maxLogit) maxLogit = acc;
    }
    let sum = 0;
    for (let c = 0; c < C; c++) {
      probs[c] = Math.exp(probs[c] - maxLogit);
      sum += probs[c];
    }
    const inv = 1 / (sum + 1e-8);
    for (let c = 0; c < C; c++) probs[c] *= inv;
    return probs;
  }

  predictOne(x: Float32Array): number {
    return this.inner.predictOne(x);
  }

  predict(X: Float32Array[]): Int32Array {
    return this.inner.predict(X);
  }

  fit(X: Float32Array[], y: Int32Array, epochs: number, batchSize = 64): number[] {
    return this.inner.fit(X, y, epochs, batchSize);
  }
}

/**
 * 2-layer MLP (Input -> Hidden ReLU -> Output Softmax) trained via mini-batch SGD with momentum.
 */
export class MLPBackend implements OpticalBackendModel {
  readonly modelType: ModelType = "mlp";
  readonly nFeatures: number;
  readonly hiddenDim: number;
  readonly nClasses: number;
  readonly paramCount: number;
  readonly flopsPerInference: number;
  lr: number;
  W1: Float32Array;
  b1: Float32Array;
  W2: Float32Array;
  b2: Float32Array;
  private rng: SeededRNG;

  constructor(
    nFeatures: number,
    hiddenDim = 48,
    nClasses = 10,
    lr = 0.08,
    seed = 0
  ) {
    this.nFeatures = nFeatures;
    this.hiddenDim = hiddenDim;
    this.nClasses = nClasses;
    this.lr = lr;
    this.rng = new SeededRNG(seed);

    // He initialization for ReLU hidden layer, Xavier-like for output
    const scale1 = Math.sqrt(2.0 / nFeatures);
    const scale2 = Math.sqrt(1.0 / hiddenDim);
    this.W1 = new Float32Array(nFeatures * hiddenDim);
    this.b1 = new Float32Array(hiddenDim);
    this.W2 = new Float32Array(hiddenDim * nClasses);
    this.b2 = new Float32Array(nClasses);
    for (let i = 0; i < this.W1.length; i++) this.W1[i] = this.rng.normal(0, scale1);
    for (let i = 0; i < this.W2.length; i++) this.W2[i] = this.rng.normal(0, scale2);

    this.paramCount = nFeatures * hiddenDim + hiddenDim + hiddenDim * nClasses + nClasses;
    this.flopsPerInference =
      2 * nFeatures * hiddenDim + hiddenDim + 2 * hiddenDim * nClasses + nClasses;
  }

  private forwardOne(
    x: Float32Array,
    hOut: Float32Array,
    pOut: Float32Array
  ): void {
    const F = this.nFeatures;
    const H = this.hiddenDim;
    const C = this.nClasses;

    for (let h = 0; h < H; h++) {
      let acc = this.b1[h];
      for (let f = 0; f < F; f++) {
        const xf = x[f];
        if (xf !== 0) acc += xf * this.W1[f * H + h];
      }
      hOut[h] = acc > 0 ? acc : 0; // ReLU
    }

    let maxLogit = -Infinity;
    for (let c = 0; c < C; c++) {
      let acc = this.b2[c];
      for (let h = 0; h < H; h++) acc += hOut[h] * this.W2[h * C + c];
      pOut[c] = acc;
      if (acc > maxLogit) maxLogit = acc;
    }

    let sum = 0;
    for (let c = 0; c < C; c++) {
      const e = Math.exp(pOut[c] - maxLogit);
      pOut[c] = e;
      sum += e;
    }
    const inv = 1 / (sum + 1e-8);
    for (let c = 0; c < C; c++) pOut[c] *= inv;
  }

  predictProbsOne(x: Float32Array): Float32Array {
    const h = new Float32Array(this.hiddenDim);
    const p = new Float32Array(this.nClasses);
    this.forwardOne(x, h, p);
    return p;
  }

  predictOne(x: Float32Array): number {
    const p = this.predictProbsOne(x);
    let best = 0;
    for (let c = 1; c < p.length; c++) {
      if (p[c] > p[best]) best = c;
    }
    return best;
  }

  predict(X: Float32Array[]): Int32Array {
    const preds = new Int32Array(X.length);
    for (let i = 0; i < X.length; i++) preds[i] = this.predictOne(X[i]);
    return preds;
  }

  fit(X: Float32Array[], y: Int32Array, epochs: number, batchSize = 64): number[] {
    const history: number[] = [];
    const n = X.length;
    const F = this.nFeatures;
    const H = this.hiddenDim;
    const C = this.nClasses;

    const dW1 = new Float32Array(F * H);
    const db1 = new Float32Array(H);
    const dW2 = new Float32Array(H * C);
    const db2 = new Float32Array(C);
    const vW1 = new Float32Array(F * H);
    const vb1 = new Float32Array(H);
    const vW2 = new Float32Array(H * C);
    const vb2 = new Float32Array(C);

    const hAct = new Float32Array(H);
    const probs = new Float32Array(C);
    const dLogits = new Float32Array(C);
    const dHidden = new Float32Array(H);

    const momentum = 0.85;
    const weightDecay = 1e-4;

    for (let ep = 0; ep < epochs; ep++) {
      const idx = this.rng.permutation(n);
      let totalLoss = 0;

      for (let start = 0; start < n; start += batchSize) {
        const end = Math.min(n, start + batchSize);
        const bs = end - start;
        dW1.fill(0);
        db1.fill(0);
        dW2.fill(0);
        db2.fill(0);
        let batchLoss = 0;

        for (let b = start; b < end; b++) {
          const si = idx[b];
          const x = X[si];
          const label = y[si];

          this.forwardOne(x, hAct, probs);
          batchLoss += -Math.log(probs[label] + 1e-8);

          for (let c = 0; c < C; c++) {
            const dl = (probs[c] - (c === label ? 1 : 0)) / bs;
            dLogits[c] = dl;
            db2[c] += dl;
          }

          for (let h = 0; h < H; h++) {
            const ah = hAct[h];
            if (ah <= 0) {
              dHidden[h] = 0;
              continue;
            }
            const w2Off = h * C;
            let dh = 0;
            for (let c = 0; c < C; c++) {
              dW2[w2Off + c] += ah * dLogits[c];
              dh += this.W2[w2Off + c] * dLogits[c];
            }
            dHidden[h] = dh;
            db1[h] += dh;
          }

          for (let f = 0; f < F; f++) {
            const xf = x[f];
            if (xf === 0) continue;
            const w1Off = f * H;
            for (let h = 0; h < H; h++) {
              const dh = dHidden[h];
              if (dh !== 0) dW1[w1Off + h] += xf * dh;
            }
          }
        }

        const lr = this.lr;
        for (let i = 0; i < this.W1.length; i++) {
          vW1[i] = momentum * vW1[i] - lr * (dW1[i] + weightDecay * this.W1[i]);
          this.W1[i] += vW1[i];
        }
        for (let i = 0; i < this.b1.length; i++) {
          vb1[i] = momentum * vb1[i] - lr * db1[i];
          this.b1[i] += vb1[i];
        }
        for (let i = 0; i < this.W2.length; i++) {
          vW2[i] = momentum * vW2[i] - lr * (dW2[i] + weightDecay * this.W2[i]);
          this.W2[i] += vW2[i];
        }
        for (let i = 0; i < this.b2.length; i++) {
          vb2[i] = momentum * vb2[i] - lr * db2[i];
          this.b2[i] += vb2[i];
        }
        totalLoss += batchLoss;
      }

      history.push(totalLoss / n);
    }

    return history;
  }
}

export function createModelBackend(
  modelType: ModelType,
  nFeatures: number,
  nClasses = 10,
  seed = 0
): OpticalBackendModel {
  if (modelType === "mlp") {
    return new MLPBackend(nFeatures, 48, nClasses, 0.08, seed);
  }
  return new LogisticRegressionBackend(nFeatures, nClasses, 0.08, seed);
}

export function computeClassificationMetrics(
  yTrue: Int32Array,
  yPred: Int32Array,
  nClasses = 10
): ClassificationMetrics {
  const confusion: number[][] = Array.from({ length: nClasses }, () => Array(nClasses).fill(0));
  let correct = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const t = yTrue[i];
    const p = yPred[i];
    confusion[t][p] += 1;
    if (t === p) correct++;
  }
  const accuracy = yTrue.length > 0 ? correct / yTrue.length : 0;

  let precisionSum = 0;
  let recallSum = 0;
  let f1Sum = 0;
  let activeClasses = 0;

  for (let c = 0; c < nClasses; c++) {
    let tp = confusion[c][c];
    let rowSum = 0;
    let colSum = 0;
    for (let k = 0; k < nClasses; k++) {
      rowSum += confusion[c][k];
      colSum += confusion[k][c];
    }
    if (rowSum === 0 && colSum === 0) continue;
    activeClasses++;
    const prec = colSum > 0 ? tp / colSum : 0;
    const rec = rowSum > 0 ? tp / rowSum : 0;
    const f1 = prec + rec > 0 ? (2 * prec * rec) / (prec + rec) : 0;
    precisionSum += prec;
    recallSum += rec;
    f1Sum += f1;
  }

  const denom = Math.max(1, activeClasses);
  return {
    accuracy,
    precision_macro: precisionSum / denom,
    recall_macro: recallSum / denom,
    f1_macro: f1Sum / denom,
    confusion,
  };
}

export interface OpticalTrainOutput {
  model: OpticalBackendModel;
  history: number[];
  trainMetrics: ClassificationMetrics;
  testMetrics: ClassificationMetrics;
  computeProfile: ComputeProfile;
  XTest: Float32Array[];
  yTest: Int32Array;
  testPreds: Int32Array;
  testIndices: number[];
}

export function trainOpticalModel(
  encoder: OpticalEncoder,
  images: Float32Array[],
  labels: Int32Array,
  modelType: ModelType = "logistic_regression",
  epochs = 50,
  testSplit = 0.2,
  seed = 123
): OpticalTrainOutput {
  const rng = new SeededRNG(seed);
  const n = images.length;
  const idx = rng.permutation(n);
  const nTest = Math.floor(n * testSplit);

  const testIndices: number[] = [];
  const trainImages: Float32Array[] = [];
  const trainLabels = new Int32Array(n - nTest);
  const testImages: Float32Array[] = [];
  const testLabels = new Int32Array(nTest);

  for (let i = 0; i < nTest; i++) {
    testIndices.push(idx[i]);
    testImages.push(images[idx[i]]);
    testLabels[i] = labels[idx[i]];
  }
  for (let i = nTest; i < n; i++) {
    trainImages.push(images[idx[i]]);
    trainLabels[i - nTest] = labels[idx[i]];
  }

  const XTrain = encoder.encodeBatch(trainImages, true, seed + 17);
  const XTest = encoder.encodeBatch(testImages, true, seed + 9999);

  const nFeatures = XTrain[0].length;
  const model = createModelBackend(modelType, nFeatures, 10, seed);
  const history = model.fit(XTrain, trainLabels, epochs, 64);

  const trainPreds = model.predict(XTrain);
  const inferStart = performance.now();
  const testPreds = model.predict(XTest);
  const inferElapsed = performance.now() - inferStart;

  const trainMetrics = computeClassificationMetrics(trainLabels, trainPreds, 10);
  const testMetrics = computeClassificationMetrics(testLabels, testPreds, 10);

  // Reference: conventional digital 2-layer MLP operating on full raw 28x28 pixels (for honest comparison)
  const digitalBaselineParams = 784 * 128 + 128 + 128 * 10 + 10;
  const digitalBaselineFlops = 2 * 784 * 128 + 128 + 2 * 128 * 10 + 10;

  const computeProfile: ComputeProfile = {
    model_type: modelType,
    param_count: model.paramCount,
    flops_per_inference: model.flopsPerInference,
    memory_bytes_f32: model.paramCount * 4,
    inference_latency_ms: XTest.length > 0 ? inferElapsed / XTest.length : 0,
    digital_baseline_params: digitalBaselineParams,
    digital_baseline_flops: digitalBaselineFlops,
  };

  return {
    model,
    history,
    trainMetrics,
    testMetrics,
    computeProfile,
    XTest,
    yTest: testLabels,
    testPreds,
    testIndices,
  };
}
