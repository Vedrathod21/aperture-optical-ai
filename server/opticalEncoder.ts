/**
 * Aperture — Optical Encoder Simulation (Upgraded Modular Engine)
 * Camera Sensor as AI Compute Substrate
 * Cloud Dynasty Research Prototype — Beyond Boundaries. Beyond Time.
 *
 * Supports three clearly distinguished propagation models:
 *  - "dense": Simplified dense random linear projection modulated by mask (approximation)
 *  - "convolutional_psf": Spatial convolution with mask-derived Point Spread Function (PSF)
 *  - "fresnel": 2D FFT Fresnel angular-spectrum wave propagation (physical diffraction model)
 */

import { fresnelPropagateIntensity } from "./fft2d.ts";

export interface SensorConfig {
  height: number;
  width: number;
  pixel_size_um: number;
  bit_depth: number;
  read_noise_std: number;
  dark_current: number;
  quantum_efficiency: number;
  // Extended physical sensor parameters (backward-compatible optional defaults)
  prnu_std?: number; // pixel response non-uniformity (e.g. 0.02 = 2%)
  exposure?: number; // exposure multiplier (default 1.0)
  gain?: number; // analog gain multiplier (default 1.0)
  temperature_c?: number; // sensor temperature; dark current doubles every ~7C above 25C
  wavelength_nm?: number; // center optical wavelength (default 550nm)
  distance_mm?: number; // mask-to-sensor propagation distance (default 1.0mm)
  enable_quantization?: boolean; // apply ADC bit-depth quantization
  num_layers?: number; // multi-layer cascaded optical encoding passes (1..3)
}

export type MaskType =
  | "random_binary"
  | "random_gaussian"
  | "mura_optimized"
  | "fresnel_zone_plate"
  | "learned";

export type PropagationMode = "dense" | "convolutional_psf" | "fresnel";

export type DatasetId = "synthetic_digits" | "synthetic_fashion" | "synthetic_shapes";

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
  prnu_std: 0.0,
  exposure: 1.0,
  gain: 1.0,
  temperature_c: 25,
  wavelength_nm: 550,
  distance_mm: 1.0,
  enable_quantization: false,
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

  random(): number {
    let t = (this.state += 0x6d2b79f5);
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  integers(low: number, high: number): number {
    return low + Math.floor(this.random() * (high - low));
  }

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
 * Forward model of a coded-aperture lensless optical encoder.
 */
export class OpticalEncoder {
  readonly sensor: SensorConfig;
  readonly maskCfg: MaskConfig;
  readonly propagationMode: PropagationMode;
  mask: Float32Array;
  private mixingMatrix: Float32Array | null = null;
  private activeRows: Int32Array | null = null;
  private prnuMap: Float32Array;
  private cachedPsf: Float32Array | null = null;

  constructor(
    sensor: Partial<SensorConfig> = {},
    mask: Partial<MaskConfig> = {},
    propagationMode: PropagationMode | string = "dense"
  ) {
    this.sensor = { ...DEFAULT_SENSOR_CONFIG, ...sensor };
    this.maskCfg = { ...DEFAULT_MASK_CONFIG, ...mask };
    this.propagationMode =
      propagationMode === "convolutional_psf" || propagationMode === "fresnel"
        ? propagationMode
        : "dense";
    this.mask = this.generateMask();
    this.prnuMap = this.buildPrnuMap();
  }

  private buildPrnuMap(): Float32Array {
    const n = this.sensor.height * this.sensor.width;
    const map = new Float32Array(n);
    const std = this.sensor.prnu_std ?? 0;
    const rng = new SeededRNG(this.maskCfg.seed + 911);
    for (let i = 0; i < n; i++) {
      const gain = std > 0 ? 1.0 + rng.normal(0, std) : 1.0;
      map[i] = Math.max(0.5, Math.min(1.5, gain));
    }
    return map;
  }

  private generateMask(): Float32Array {
    const rng = new SeededRNG(this.maskCfg.seed);
    const h = this.maskCfg.height;
    const w = this.maskCfg.width;
    const n = h * w;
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
      for (let i = 0; i < n; i++) m[i] = (m[i] - min) / denom;
    } else if (this.maskCfg.type === "mura_optimized") {
      // MURA-inspired uniform k-space binary mask matching target sparsity
      const targetActive = Math.max(16, Math.round(n * this.maskCfg.sparsity));
      const scored: { idx: number; score: number }[] = [];
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const idx = y * w + x;
          const mura = ((x * x + y * y) % 7) / 7;
          const radial = 1.0 - Math.hypot(x - (w - 1) / 2, y - (h - 1) / 2) / (w * 0.72);
          scored.push({
            idx,
            score: 0.45 * mura + 0.25 * Math.max(0, radial) + 0.3 * rng.random(),
          });
        }
      }
      scored.sort((a, b) => b.score - a.score);
      for (let i = 0; i < targetActive; i++) m[scored[i].idx] = 1.0;
    } else if (this.maskCfg.type === "fresnel_zone_plate") {
      // Binary Fresnel zone plate (concentric diffraction rings for lensless focusing)
      const cx = (w - 1) / 2;
      const cy = (h - 1) / 2;
      const maxR2 = cx * cx + cy * cy;
      for (let y = 0; y < h; y++) {
        for (let x = 0; x < w; x++) {
          const r2 = (x - cx) * (x - cx) + (y - cy) * (y - cy);
          const phase = (6.0 * Math.PI * r2) / maxR2;
          m[y * w + x] = Math.cos(phase) >= 1 - 2 * this.maskCfg.sparsity ? 1.0 : 0.0;
        }
      }
    } else {
      // Placeholder for learned mask; starts from random binary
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
   * Compute the Point Spread Function (PSF) of the coded aperture by propagating
   * a centered impulse delta through the current optical model.
   */
  getPsf(): Float32Array {
    if (this.cachedPsf) return this.cachedPsf;
    const h = this.sensor.height;
    const w = this.sensor.width;
    if (this.propagationMode === "fresnel") {
      this.cachedPsf = fresnelPropagateIntensity(
        this.mask,
        h,
        w,
        this.sensor.wavelength_nm ?? 550,
        this.sensor.distance_mm ?? 1.0,
        this.sensor.pixel_size_um
      );
    } else {
      // Spatial mask PSF normalized to unit sum for convolution
      const psf = new Float32Array(this.mask.length);
      let sum = 0;
      for (let i = 0; i < this.mask.length; i++) sum += this.mask[i];
      const norm = sum > 1e-8 ? sum : 1;
      for (let i = 0; i < this.mask.length; i++) psf[i] = this.mask[i] / norm;
      this.cachedPsf = psf;
    }
    return this.cachedPsf;
  }

  /**
   * Build the linear mixing matrix A (shape: sensor_pixels x object_pixels).
   * In "dense" mode: mask-modulated random projection with unit-norm columns.
   */
  getMixingMatrix(): Float32Array {
    if (this.mixingMatrix !== null) return this.mixingMatrix;

    const n = this.sensor.height * this.sensor.width;
    const rng = new SeededRNG(this.maskCfg.seed + 7);
    const scale = 1.0 / Math.sqrt(n);
    const A = new Float32Array(n * n);
    const activeList: number[] = [];

    for (let r = 0; r < n; r++) {
      const mVal = this.mask[r];
      const rowOff = r * n;
      if (mVal === 0) continue;
      activeList.push(r);
      for (let c = 0; c < n; c++) {
        A[rowOff + c] = rng.normal(0.0, scale) * mVal;
      }
    }

    for (let c = 0; c < n; c++) {
      let normSq = 0;
      for (let k = 0; k < activeList.length; k++) {
        const v = A[activeList[k] * n + c];
        normSq += v * v;
      }
      const denom = Math.sqrt(normSq) + 1e-8;
      for (let k = 0; k < activeList.length; k++) {
        A[activeList[k] * n + c] /= denom;
      }
    }

    this.activeRows = Int32Array.from(activeList);
    this.mixingMatrix = A;
    return A;
  }

  /**
   * Circular 2D convolution of image with PSF (fast approximation for lensless camera).
   */
  private convolveWithPsf(image: Float32Array, psf: Float32Array): Float32Array {
    const h = this.sensor.height;
    const w = this.sensor.width;
    const out = new Float32Array(h * w);
    const halfY = Math.floor(h / 2);
    const halfX = Math.floor(w / 2);

    // Subsample active PSF taps for speed on CPU
    let maxTap = 0;
    for (let i = 0; i < psf.length; i++) if (psf[i] > maxTap) maxTap = psf[i];
    const threshold = maxTap * 0.1;

    const taps: { dy: number; dx: number; val: number }[] = [];
    let tapSum = 0;
    for (let ky = 0; ky < h; ky++) {
      for (let kx = 0; kx < w; kx++) {
        const v = psf[ky * w + kx];
        if (v >= threshold) {
          taps.push({ dy: ky - halfY, dx: kx - halfX, val: v });
          tapSum += v;
        }
      }
    }
    const norm = tapSum > 1e-8 ? 1 / tapSum : 1;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        let acc = 0;
        for (let t = 0; t < taps.length; t++) {
          const sy = (y - taps[t].dy + h) % h;
          const sx = (x - taps[t].dx + w) % w;
          acc += image[sy * w + sx] * taps[t].val;
        }
        out[y * w + x] = acc * norm;
      }
    }
    return out;
  }

  /**
   * Apply realistic physical sensor noise pipeline:
   * exposure, quantum efficiency, PRNU, shot noise, temperature-scaled dark current,
   * read noise, analog gain, saturation clamp, and optional ADC bit quantization.
   */
  private applySensorPhysics(y: Float32Array, noiseSeed?: number): Float32Array {
    const n = y.length;
    const rng = new SeededRNG(
      noiseSeed !== undefined ? noiseSeed : Math.floor(Math.random() * 0xffffffff)
    );
    const qe = this.sensor.quantum_efficiency;
    const exposure = this.sensor.exposure ?? 1.0;
    const gain = this.sensor.gain ?? 1.0;
    const readStd = this.sensor.read_noise_std;
    const tempC = this.sensor.temperature_c ?? 25;
    // Standard silicon CMOS dark current roughly doubles every 7°C above 25°C
    const darkScale = Math.pow(2, (tempC - 25) / 7);
    const dark = this.sensor.dark_current * darkScale;
    const quantize = Boolean(this.sensor.enable_quantization);
    const levels = Math.pow(2, Math.max(2, Math.min(16, this.sensor.bit_depth))) - 1;

    const out = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const optical = Math.max(0, y[i]) * exposure * qe * this.prnuMap[i];
      const shot = rng.poisson(optical * 255.0) / 255.0;
      const read = rng.normal(0.0, readStd);
      let v = (shot + dark + read) * gain;
      v = v < 0 ? 0 : v > 1 ? 1 : v;
      if (quantize) {
        v = Math.round(v * levels) / levels;
      }
      out[i] = v;
    }
    return out;
  }

  encodeSingle(image: Float32Array, addNoise = true, noiseSeed?: number): Float32Array {
    const n = this.sensor.height * this.sensor.width;
    if (image.length !== n) {
      throw new Error(`Expected image length ${n}, got ${image.length}`);
    }

    const layers = Math.max(1, Math.min(3, Math.trunc(this.sensor.num_layers ?? 1)));
    let current = image;
    let y: Float32Array = new Float32Array(n);

    for (let layer = 0; layer < layers; layer++) {
      if (this.propagationMode === "fresnel") {
        const modulated = new Float32Array(n);
        for (let i = 0; i < n; i++) modulated[i] = current[i] * this.mask[i];
        y = fresnelPropagateIntensity(
          modulated,
          this.sensor.height,
          this.sensor.width,
          this.sensor.wavelength_nm ?? 550,
          this.sensor.distance_mm ?? 1.0,
          this.sensor.pixel_size_um
        );
      } else if (this.propagationMode === "convolutional_psf") {
        y = this.convolveWithPsf(current, this.getPsf());
      } else {
        const A = this.getMixingMatrix();
        const activeRows = this.activeRows!;
        y = new Float32Array(n);
        for (let k = 0; k < activeRows.length; k++) {
          const r = activeRows[k];
          const rowOff = r * n;
          let acc = 0;
          for (let c = 0; c < n; c++) acc += current[c] * A[rowOff + c];
          y[r] = acc;
        }
      }

      if (layer < layers - 1) {
        // Intermediate optical intensity activation (non-negative clamp & normalize)
        let maxAbs = 0;
        const next = new Float32Array(n);
        for (let i = 0; i < n; i++) {
          const v = Math.max(0, y[i]);
          next[i] = v;
          if (v > maxAbs) maxAbs = v;
        }
        if (maxAbs > 1e-8) {
          for (let i = 0; i < n; i++) next[i] /= maxAbs;
        }
        current = next;
      }
    }

    return addNoise ? this.applySensorPhysics(y, noiseSeed) : y;
  }

  encodeBatch(images: Float32Array[], addNoise = true, seed?: number): Float32Array[] {
    const out: Float32Array[] = new Array(images.length);
    for (let i = 0; i < images.length; i++) {
      const itemSeed = seed !== undefined ? seed + i * 101 : undefined;
      out[i] = this.encodeSingle(images[i], addNoise, itemSeed);
    }
    return out;
  }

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
    this.cachedPsf = null;
  }
}

export interface SyntheticDataset {
  images: Float32Array[];
  labels: Int32Array;
  height: number;
  width: number;
  dataset_id: DatasetId;
  is_synthetic: true;
}

function drawNormalizedSample(raw: Float32Array, h = 28, w = 28): Float32Array {
  const blurred = gaussianFilter2D(raw, h, w, 0.7);
  let min = Infinity;
  let max = -Infinity;
  for (let p = 0; p < blurred.length; p++) {
    if (blurred[p] < min) min = blurred[p];
    if (blurred[p] > max) max = blurred[p];
  }
  const denom = max + 1e-8;
  for (let p = 0; p < blurred.length; p++) blurred[p] = (blurred[p] - min) / denom;
  return blurred;
}

function renderDigitPattern(lab: number, rng: SeededRNG): Float32Array {
  const raw = new Float32Array(28 * 28);
  const cx = 14;
  const cy = 14;
  if (lab === 0) {
    for (let s = 0; s < 40; s++) {
      const t = (s / 39) * 2 * Math.PI;
      const x = Math.trunc(cx + 8 * Math.cos(t));
      const y = Math.trunc(cy + 10 * Math.sin(t));
      if (x >= 0 && x < 28 && y >= 0 && y < 28) raw[y * 28 + x] = 1.0;
    }
  } else if (lab === 1) {
    for (let y = 4; y < 24; y++) {
      for (let x = 13; x < 15; x++) raw[y * 28 + x] = 1.0;
    }
  } else if (lab === 2) {
    for (let x = 8; x < 20; x++) {
      raw[5 * 28 + x] = 1.0;
      raw[14 * 28 + x] = 1.0;
      raw[22 * 28 + x] = 1.0;
    }
    for (let y = 5; y < 14; y++) raw[y * 28 + 19] = 1.0;
    for (let y = 14; y < 23; y++) raw[y * 28 + 8] = 1.0;
  } else {
    const shift = lab % 5;
    for (let y = 8; y < 20; y++) {
      const sy = (y + shift) % 28;
      for (let x = 8; x < 20; x++) raw[sy * 28 + x] = rng.random() > 0.6 ? 1.0 : 0.0;
    }
  }
  return drawNormalizedSample(raw);
}

function renderFashionPattern(lab: number, rng: SeededRNG): Float32Array {
  const raw = new Float32Array(28 * 28);
  const jitter = () => (rng.random() > 0.12 ? 1.0 : 0.0);
  const rect = (y0: number, y1: number, x0: number, x1: number) => {
    for (let y = Math.max(0, y0); y < Math.min(28, y1); y++) {
      for (let x = Math.max(0, x0); x < Math.min(28, x1); x++) {
        raw[y * 28 + x] = jitter();
      }
    }
  };
  switch (lab) {
    case 0: // T-shirt
      rect(6, 23, 8, 20);
      rect(6, 12, 3, 25);
      break;
    case 1: // Trouser
      rect(4, 24, 9, 13);
      rect(4, 24, 15, 19);
      rect(4, 9, 9, 19);
      break;
    case 2: // Pullover
      rect(6, 22, 8, 20);
      rect(7, 22, 4, 8);
      rect(7, 22, 20, 24);
      break;
    case 3: // Dress
      rect(4, 10, 10, 18);
      rect(10, 24, 7, 21);
      break;
    case 4: // Coat
      rect(4, 25, 7, 21);
      rect(6, 22, 4, 7);
      rect(6, 22, 21, 24);
      break;
    case 5: // Sandal
      rect(18, 22, 4, 24);
      rect(14, 18, 7, 10);
      rect(14, 18, 16, 19);
      break;
    case 6: // Shirt (collar gap)
      rect(6, 22, 8, 20);
      rect(6, 16, 4, 24);
      raw[6 * 28 + 13] = 0;
      raw[6 * 28 + 14] = 0;
      break;
    case 7: // Sneaker
      rect(16, 23, 4, 24);
      rect(11, 16, 5, 13);
      break;
    case 8: // Bag
      rect(10, 23, 6, 22);
      rect(5, 10, 10, 12);
      rect(5, 10, 16, 18);
      break;
    default: // Ankle boot
      rect(6, 23, 6, 14);
      rect(16, 23, 6, 23);
      break;
  }
  return drawNormalizedSample(raw);
}

function renderShapePattern(lab: number, rng: SeededRNG): Float32Array {
  const raw = new Float32Array(28 * 28);
  const dx = rng.integers(-1, 2);
  const dy = rng.integers(-1, 2);
  const cx = 14 + dx;
  const cy = 14 + dy;
  for (let y = 0; y < 28; y++) {
    for (let x = 0; x < 28; x++) {
      const rx = x - cx;
      const ry = y - cy;
      let on = false;
      switch (lab % 10) {
        case 0: on = Math.abs(Math.hypot(rx, ry) - 8) < 1.6; break; // ring
        case 1: on = Math.abs(rx) <= 2 && Math.abs(ry) <= 9; break; // v-bar
        case 2: on = Math.abs(ry) <= 2 && Math.abs(rx) <= 9; break; // h-bar
        case 3: on = Math.abs(rx) <= 2 || Math.abs(ry) <= 2; break; // cross
        case 4: on = Math.abs(rx - ry) <= 1.5 || Math.abs(rx + ry) <= 1.5; break; // X
        case 5: on = Math.abs(rx) + Math.abs(ry) <= 8 && Math.abs(rx) + Math.abs(ry) >= 5; break; // diamond
        case 6: on = Math.max(Math.abs(rx), Math.abs(ry)) === 7; break; // square frame
        case 7: on = ry > -7 && ry < 8 && Math.abs(rx) <= (ry + 8) * 0.5; break; // triangle
        case 8: on = rx * rx + ry * ry <= 36; break; // filled disk
        default: on = (Math.floor(x / 5) + Math.floor(y / 5)) % 2 === 0 && Math.abs(rx) < 9 && Math.abs(ry) < 9; break; // checker
      }
      if (on) raw[y * 28 + x] = 1.0;
    }
  }
  return drawNormalizedSample(raw);
}

export function generateSyntheticDataset(
  datasetId: DatasetId = "synthetic_digits",
  nSamples = 64,
  seed = 0
): SyntheticDataset {
  const rng = new SeededRNG(seed);
  const images: Float32Array[] = new Array(nSamples);
  const labels = new Int32Array(nSamples);

  for (let i = 0; i < nSamples; i++) {
    const lab = rng.integers(0, 10);
    labels[i] = lab;
    if (datasetId === "synthetic_fashion") {
      images[i] = renderFashionPattern(lab, rng);
    } else if (datasetId === "synthetic_shapes") {
      images[i] = renderShapePattern(lab, rng);
    } else {
      images[i] = renderDigitPattern(lab, rng);
    }
  }
  return { images, labels, height: 28, width: 28, dataset_id: datasetId, is_synthetic: true };
}

/** Backward-compatible helper matching original Python function signature */
export function generateMnistLikeBatch(nSamples = 64, seed = 0): SyntheticDataset {
  return generateSyntheticDataset("synthetic_digits", nSamples, seed);
}

export function generateSingleDigit(
  label: number,
  seed = 42,
  datasetId: DatasetId = "synthetic_digits"
): Float32Array {
  const rng = new SeededRNG(seed + label * 13);
  const lab = Math.max(0, Math.min(9, Math.trunc(label)));
  if (datasetId === "synthetic_fashion") return renderFashionPattern(lab, rng);
  if (datasetId === "synthetic_shapes") return renderShapePattern(lab, rng);
  return renderDigitPattern(lab, rng);
}
