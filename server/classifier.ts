/**
 * Simple digital backend classifier for Aperture optical measurements.
 * TypeScript port of src/classifier.py.
 */

import { OpticalEncoder, SeededRNG } from "./opticalEncoder.ts";

export class LinearClassifier {
  readonly nFeatures: number;
  readonly nClasses: number;
  readonly lr: number;
  W: Float32Array;
  b: Float32Array;
  private rng: SeededRNG;

  constructor(nFeatures: number, nClasses = 10, lr = 0.05, seed = 0) {
    this.nFeatures = nFeatures;
    this.nClasses = nClasses;
    this.lr = lr;
    this.rng = new SeededRNG(seed);
    this.W = new Float32Array(nFeatures * nClasses);
    this.b = new Float32Array(nClasses);
    for (let i = 0; i < this.W.length; i++) {
      this.W[i] = this.rng.normal(0, 0.01);
    }
  }

  private forwardOne(x: Float32Array, outProbs: Float32Array): void {
    const F = this.nFeatures;
    const C = this.nClasses;
    let maxLogit = -Infinity;

    for (let c = 0; c < C; c++) {
      let acc = this.b[c];
      for (let f = 0; f < F; f++) {
        acc += x[f] * this.W[f * C + c];
      }
      outProbs[c] = acc;
      if (acc > maxLogit) maxLogit = acc;
    }

    let sumExp = 0;
    for (let c = 0; c < C; c++) {
      const e = Math.exp(outProbs[c] - maxLogit);
      outProbs[c] = e;
      sumExp += e;
    }
    const invSum = 1.0 / (sumExp + 1e-8);
    for (let c = 0; c < C; c++) {
      outProbs[c] *= invSum;
    }
  }

  predictOne(x: Float32Array): number {
    const probs = new Float32Array(this.nClasses);
    this.forwardOne(x, probs);
    let bestC = 0;
    let bestP = probs[0];
    for (let c = 1; c < this.nClasses; c++) {
      if (probs[c] > bestP) {
        bestP = probs[c];
        bestC = c;
      }
    }
    return bestC;
  }

  predict(X: Float32Array[]): Int32Array {
    const preds = new Int32Array(X.length);
    for (let i = 0; i < X.length; i++) {
      preds[i] = this.predictOne(X[i]);
    }
    return preds;
  }

  accuracy(X: Float32Array[], y: Int32Array): number {
    let correct = 0;
    for (let i = 0; i < X.length; i++) {
      if (this.predictOne(X[i]) === y[i]) correct++;
    }
    return X.length > 0 ? correct / X.length : 0;
  }

  fit(
    X: Float32Array[],
    y: Int32Array,
    epochs = 40,
    batchSize = 64
  ): number[] {
    const history: number[] = [];
    const n = X.length;
    const F = this.nFeatures;
    const C = this.nClasses;
    const dW = new Float32Array(F * C);
    const db = new Float32Array(C);
    const probs = new Float32Array(C);
    const dlogits = new Float32Array(C);

    for (let ep = 0; ep < epochs; ep++) {
      const idx = this.rng.permutation(n);
      let totalLoss = 0;

      for (let start = 0; start < n; start += batchSize) {
        const end = Math.min(n, start + batchSize);
        const bs = end - start;
        dW.fill(0);
        db.fill(0);
        let batchLoss = 0;

        for (let bIdx = start; bIdx < end; bIdx++) {
          const sampleIdx = idx[bIdx];
          const x = X[sampleIdx];
          const label = y[sampleIdx];

          this.forwardOne(x, probs);
          batchLoss += -Math.log(probs[label] + 1e-8);

          for (let c = 0; c < C; c++) {
            const dl = (probs[c] - (c === label ? 1.0 : 0.0)) / bs;
            dlogits[c] = dl;
            db[c] += dl;
          }

          for (let f = 0; f < F; f++) {
            const xf = x[f];
            if (xf === 0) continue;
            const wOff = f * C;
            for (let c = 0; c < C; c++) {
              dW[wOff + c] += xf * dlogits[c];
            }
          }
        }

        const lr = this.lr;
        for (let i = 0; i < dW.length; i++) {
          this.W[i] -= lr * dW[i];
        }
        for (let c = 0; c < C; c++) {
          this.b[c] -= lr * db[c];
        }
        totalLoss += batchLoss;
      }

      history.push(totalLoss / n);
    }

    return history;
  }
}

export interface TrainingResult {
  classifier: LinearClassifier;
  history: number[];
  trainAcc: number;
  testAcc: number;
  XTest: Float32Array[];
  yTest: Int32Array;
  testIndices: number[];
  testPreds: Int32Array;
}

/**
 * End-to-end training pipeline:
 * 1. Encode all images through the optical front-end
 * 2. Train a linear classifier on the sensor measurements
 * 3. Report train / test accuracy
 */
export function trainOpticalClassifier(
  encoder: OpticalEncoder,
  images: Float32Array[],
  labels: Int32Array,
  epochs = 50,
  testSplit = 0.2,
  seed = 123
): TrainingResult {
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

  const clf = new LinearClassifier(XTrain[0].length, 10, 0.08, seed);
  const history = clf.fit(XTrain, trainLabels, epochs, 64);

  const trainAcc = clf.accuracy(XTrain, trainLabels);
  const testPreds = clf.predict(XTest);
  let testCorrect = 0;
  for (let i = 0; i < testLabels.length; i++) {
    if (testPreds[i] === testLabels[i]) testCorrect++;
  }
  const testAcc = testLabels.length > 0 ? testCorrect / testLabels.length : 0;

  return {
    classifier: clf,
    history,
    trainAcc,
    testAcc,
    XTest,
    yTest: testLabels,
    testIndices,
    testPreds,
  };
}
