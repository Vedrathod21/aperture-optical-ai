/**
 * Aperture — Optical Encoder Simulation (TypeScript port of src/optical_encoder.py)
 * Camera Sensor as AI Compute Substrate
 * Cloud Dynasty / Infinity Dynasty Research Prototype
 *
 * Simulates a lensless coded-aperture system where a thin mask + image sensor
 * acts as an analog optical preprocessor (optical neural network front-end).
 */

export interface SensorConfig {
  height: number;
  width: number;
  pixel_size_um: number;
  bit_depth: number;
  read_noise_std: number;
  dark_current: number;
  quantum_efficiency: number;
}

export type MaskType = "random_binary" | "random_gaussian" | "learned";

export interface MaskConfig {
  height: number;
  width: number;
  type: MaskType;
  sparsity: number;
  seed: number;
}

export const DEFAULT_SENSOR_CONFIG: SensorConfig = {
  height: 28,
  width: 28,
  pixel_size_um: 1.4,
  bit_depth: 10,
  read_noise_std: 0.02,
  dark_current: 0.005,
  quantum_efficiency: 0.6,
};

export const DEFAULT_MASK_CONFIG: MaskConfig = {
  height: 28,
  width: 28,
  type: "random_binary",
  sparsity: 0.5,
  seed: 42,
};

/**
 * Deterministic seeded PRNG (Mulberry32) with Gaussian (Box-Muller) and Poisson sampling.
 */
export class SeededRNG {
  private state: number;
  private spareNormal: number | null = null;

  constructor(seed: number) {
    this.state = (seed >>> 0) || 1;
  }

  /** Uniform float in [0, 1) */
  random(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  /** Uniform integer in [low, high) */
  integers(low: number, high: number): number {
    return low + Math.floor(this.random() * (high - low));
  }

  /** Standard normal N(mean, std) using Box-Muller transform */
  normal(mean = 0, std = 1): number {
    if (this.spareNormal !== null) {
      const z = this.spareNormal;
      this.spareNormal = null;
      return mean + std * z;
    }
    let u = 0;
    let v = 0;
    while (u === 0) u = this.random();
    while (v === 0) v = this.random();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    this.spareNormal = mag * Math.sin(2.0 * Math.PI * v);
    return mean + std * (mag * Math.cos(2.0 * Math.PI * v));
  }

  /** Poisson(lambda) sampling (Knuth algorithm for small lambda, normal approx for large) */
  poisson(lambda: number): number {
    if (lambda <= 0) return 0;
    if (lambda > 30) {
      return Math.max(0, Math.round(this.normal(lambda, Math.sqrt(lambda))));
    }
    const L = Math.exp(-lambda);
    let k = 0;
    let p = 1;
    do {
      k++;
      p *= this.random();
    } while (p > L);
    return k - 1;
  }

  /** Fisher-Yates permutation of [0, n) */
  permutation(n: number): Int32Array {
    const arr = new Int32Array(n);
    for (let i = 0; i < n; i++) arr[i] = i;
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(this.random() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
    return arr;
  }
}

/**
 * Separable 2D Gaussian filter with reflect boundary condition,
 * approximating scipy.ndimage.gaussian_filter(sigma=0.7).
 */
export function gaussianFilter2D(
  src: Float32Array,
  height: number,
  width: number,
  sigma: number
): Float32Array {
  const radius = Math.max(1, Math.ceil(4 * sigma));
  const size = 2 * radius + 1;
  const kernel = new Float32Array(size);
  let sum = 0;
  for (let i = -radius; i <= radius; i++) {
    const val = Math.exp(-(i * i) / (2 * sigma * sigma));
    kernel[i + radius] = val;
    sum += val;
  }
  for (let i = 0; i < size; i++) kernel[i] /= sum;

  const reflect = (idx: number, max: number): number => {
    let i = idx;
    while (i < 0 || i >= max) {
      if (i < 0) i = -i - 1;
      if (i >= max) i = 2 * max - i - 1;
    }
    return i;
  };

  const temp = new Float32Array(height * width);
  // Horizontal pass
  for (let y = 0; y < height; y++) {
    const rowOff = y * width;
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        acc += src[rowOff + reflect(x + k, width)] * kernel[k + radius];
      }
      temp[rowOff + x] = acc;
    }
  }

  const out = new Float32Array(height * width);
  // Vertical pass
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      let acc = 0;
      for (let k = -radius; k <= radius; k++) {
        acc += temp[reflect(y + k, height) * width + x] * kernel[k + radius];
      }
      out[y * width + x] = acc;
    }
  }
  return out;
}

/**
 * Forward model of a mask-based lensless imager.
 *
 * Measurement model:
 *     y = A x + n
 * where A is the optical mixing matrix induced by the mask + free-space
 * propagation (approximated by a dense random projection modulated by the mask).
 */
export class OpticalEncoder {
  readonly sensor: SensorConfig;
  readonly maskCfg: MaskConfig;
  readonly propagationMode: string;
  mask: Float32Array;
  private mixingMatrix: Float32Array | null = null;
  private activeRows: Int32Array | null = null;

  constructor(
    sensor: Partial<SensorConfig> = {},
    mask: Partial<MaskConfig> = {},
    propagationMode = "dense"
  ) {
    this.sensor = { ...DEFAULT_SENSOR_CONFIG, ...sensor };
    this.maskCfg = { ...DEFAULT_MASK_CONFIG, ...mask };
    this.propagationMode = propagationMode;
    this.mask = this.generateMask();
  }

  private generateMask(): Float32Array {
    const rng = new SeededRNG(this.maskCfg.seed);
    const n = this.maskCfg.height * this.maskCfg.width;
    const m = new Float32Array(n);

    if (this.maskCfg.type === "random_binary") {
      for (let i = 0; i < n; i++) {
        m[i] = rng.random() < this.maskCfg.sparsity ? 1.0 : 0.0;
      }
    } else if (this.maskCfg.type === "random_gaussian") {
      let min = Infinity;
      let max = -Infinity;
      for (let i = 0; i < n; i++) {
        const val = rng.normal(0.0, 1.0);
        m[i] = val;
        if (val < min) min = val;
        if (val > max) max = val;
      }
      const denom = max - min + 1e-8;
      for (let i = 0; i < n; i++) {
        m[i] = (m[i] - min) / denom;
      }
    } else {
      // Placeholder for a learned mask; start from random binary
      for (let i = 0; i < n; i++) {
        m[i] = rng.random() < 0.5 ? 1.0 : 0.0;
      }
    }
    return m;
  }

  getMaskSparsity(): number {
    let sum = 0;
    for (let i = 0; i < this.mask.length; i++) sum += this.mask[i];
    return sum / this.mask.length;
  }

  /**
   * Build the linear mixing matrix A (shape: sensor_pixels x object_pixels, row-major).
   * Columns are normalized for energy preservation.
   */
  getMixingMatrix(): Float32Array {
    if (this.mixingMatrix !== null) {
      return this.mixingMatrix;
    }

    const n = this.sensor.height * this.sensor.width;
    const rng = new SeededRNG(this.maskCfg.seed + 7);
    const scale = 1.0 / Math.sqrt(n);
    const A = new Float32Array(n * n);
    const activeList: number[] = [];

    // Base random projection modulated by flattened mask rows
    for (let r = 0; r < n; r++) {
      const mVal = this.mask[r];
      const rowOff = r * n;
      if (mVal === 0) continue;
      activeList.push(r);
      for (let c = 0; c < n; c++) {
        A[rowOff + c] = rng.normal(0.0, scale) * mVal;
      }
    }

    // Normalize columns for energy preservation
    for (let c = 0; c < n; c++) {
      let normSq = 0;
      for (let k = 0; k < activeList.length; k++) {
        const r = activeList[k];
        const v = A[r * n + c];
        normSq += v * v;
      }
      const denom = Math.sqrt(normSq) + 1e-8;
      for (let k = 0; k < activeList.length; k++) {
        const r = activeList[k];
        A[r * n + c] /= denom;
      }
    }

    this.activeRows = Int32Array.from(activeList);
    this.mixingMatrix = A;
    return A;
  }

  /**
   * Optical forward pass for a single (H*W) image.
   */
  encodeSingle(image: Float32Array, addNoise = true, noiseSeed?: number): Float32Array {
    const n = this.sensor.height * this.sensor.width;
    if (image.length !== n) {
      throw new Error(`Expected image length ${n}, got ${image.length}`);
    }

    const A = this.getMixingMatrix();
    const activeRows = this.activeRows!;
    const y = new Float32Array(n);

    // Optical mixing: y = A x (skip zero mask rows for speed)
    for (let k = 0; k < activeRows.length; k++) {
      const r = activeRows[k];
      const rowOff = r * n;
      let acc = 0;
      for (let c = 0; c < n; c++) {
        acc += image[c] * A[rowOff + c];
      }
      y[r] = acc;
    }

    // Photon / sensor noise model
    if (addNoise) {
      const rng = new SeededRNG(
        noiseSeed !== undefined ? noiseSeed : Math.floor(Math.random() * 0xffffffff)
      );
      const qe = this.sensor.quantum_efficiency;
      const readStd = this.sensor.read_noise_std;
      const dark = this.sensor.dark_current;
      for (let i = 0; i < n; i++) {
        const signal = Math.max(0, y[i]) * qe;
        const shot = rng.poisson(signal * 255.0) / 255.0;
        const read = rng.normal(0.0, readStd);
        const val = shot + read + dark;
        y[i] = val < 0 ? 0 : val > 1 ? 1 : val;
      }
    }

    return y;
  }

  /**
   * Optical forward pass for a batch of flattened images.
   */
  encodeBatch(images: Float32Array[], addNoise = true, seed?: number): Float32Array[] {
    const out: Float32Array[] = new Array(images.length);
    for (let i = 0; i < images.length; i++) {
      const itemSeed = seed !== undefined ? seed + i * 101 : undefined;
      out[i] = this.encodeSingle(images[i], addNoise, itemSeed);
    }
    return out;
  }

  /**
   * Replace the optical mask with a learned pattern (values in [0, 1]).
   */
  setLearnedMask(mask: Float32Array): void {
    const expected = this.maskCfg.height * this.maskCfg.width;
    if (mask.length !== expected) {
      throw new Error(`Expected mask length ${expected}, got ${mask.length}`);
    }
    const next = new Float32Array(expected);
    for (let i = 0; i < expected; i++) {
      const v = mask[i];
      next[i] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
    this.mask = next;
    this.mixingMatrix = null;
    this.activeRows = null;
  }
}

export interface SyntheticDataset {
  images: Float32Array[];
  labels: Int32Array;
  height: number;
  width: number;
}

/**
 * Lightweight synthetic digit generator (port of generate_mnist_like_batch).
 * Produces class-separable 28x28 digits matching the Python implementation.
 */
export function generateMnistLikeBatch(nSamples = 64, seed = 0): SyntheticDataset {
  const height = 28;
  const width = 28;
  const rng = new SeededRNG(seed);
  const images: Float32Array[] = new Array(nSamples);
  const labels = new Int32Array(nSamples);

  for (let i = 0; i < nSamples; i++) {
    const lab = rng.integers(0, 10);
    labels[i] = lab;
    const raw = new Float32Array(height * width);
    const cx = 14;
    const cy = 14;

    if (lab === 0) {
      // circle-ish
      for (let s = 0; s < 40; s++) {
        const t = (s / 39) * 2 * Math.PI;
        const x = Math.trunc(cx + 8 * Math.cos(t));
        const y = Math.trunc(cy + 10 * Math.sin(t));
        if (x >= 0 && x < width && y >= 0 && y < height) {
          raw[y * width + x] = 1.0;
        }
      }
    } else if (lab === 1) {
      // vertical bar
      for (let y = 4; y < 24; y++) {
        for (let x = 13; x < 15; x++) {
          raw[y * width + x] = 1.0;
        }
      }
    } else if (lab === 2) {
      // digit 2 stroke pattern
      for (let x = 8; x < 20; x++) {
        raw[5 * width + x] = 1.0;
        raw[14 * width + x] = 1.0;
        raw[22 * width + x] = 1.0;
      }
      for (let y = 5; y < 14; y++) raw[y * width + 19] = 1.0;
      for (let y = 14; y < 23; y++) raw[y * width + 8] = 1.0;
    } else {
      // random blob + class-dependent vertical roll offset
      const shift = lab % 5;
      for (let y = 8; y < 20; y++) {
        const sy = (y + shift) % height;
        for (let x = 8; x < 20; x++) {
          raw[sy * width + x] = rng.random() > 0.6 ? 1.0 : 0.0;
        }
      }
    }

    // Soft Gaussian blur + min-max normalization
    const blurred = gaussianFilter2D(raw, height, width, 0.7);
    let min = Infinity;
    let max = -Infinity;
    for (let p = 0; p < blurred.length; p++) {
      if (blurred[p] < min) min = blurred[p];
      if (blurred[p] > max) max = blurred[p];
    }
    const denom = max + 1e-8;
    for (let p = 0; p < blurred.length; p++) {
      blurred[p] = (blurred[p] - min) / denom;
    }
    images[i] = blurred;
  }

  return { images, labels, height, width };
}

/**
 * Generate a single deterministic sample image for a specific digit class (0..9).
 */
export function generateSingleDigit(label: number, seed = 42): Float32Array {
  const height = 28;
  const width = 28;
  const rng = new SeededRNG(seed + label * 13);
  const raw = new Float32Array(height * width);
  const cx = 14;
  const cy = 14;
  const lab = Math.max(0, Math.min(9, Math.trunc(label)));

  if (lab === 0) {
    for (let s = 0; s < 40; s++) {
      const t = (s / 39) * 2 * Math.PI;
      const x = Math.trunc(cx + 8 * Math.cos(t));
      const y = Math.trunc(cy + 10 * Math.sin(t));
      if (x >= 0 && x < width && y >= 0 && y < height) {
        raw[y * width + x] = 1.0;
      }
    }
  } else if (lab === 1) {
    for (let y = 4; y < 24; y++) {
      for (let x = 13; x < 15; x++) {
        raw[y * width + x] = 1.0;
      }
    }
  } else if (lab === 2) {
    for (let x = 8; x < 20; x++) {
      raw[5 * width + x] = 1.0;
      raw[14 * width + x] = 1.0;
      raw[22 * width + x] = 1.0;
    }
    for (let y = 5; y < 14; y++) raw[y * width + 19] = 1.0;
    for (let y = 14; y < 23; y++) raw[y * width + 8] = 1.0;
  } else {
    const shift = lab % 5;
    for (let y = 8; y < 20; y++) {
      const sy = (y + shift) % height;
      for (let x = 8; x < 20; x++) {
        raw[sy * width + x] = rng.random() > 0.6 ? 1.0 : 0.0;
      }
    }
  }

  const blurred = gaussianFilter2D(raw, height, width, 0.7);
  let min = Infinity;
  let max = -Infinity;
  for (let p = 0; p < blurred.length; p++) {
    if (blurred[p] < min) min = blurred[p];
    if (blurred[p] > max) max = blurred[p];
  }
  const denom = max + 1e-8;
  for (let p = 0; p < blurred.length; p++) {
    blurred[p] = (blurred[p] - min) / denom;
  }
  return blurred;
}
