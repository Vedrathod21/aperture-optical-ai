/**
 * Exact Radix-2 Cooley-Tukey 1D & 2D FFT on power-of-two arrays.
 * Used for physically grounded Fresnel / angular-spectrum wave-optics propagation
 * with zero external dependencies.
 */

export function fft1d(
  re: Float64Array,
  im: Float64Array,
  inverse = false
): void {
  const n = re.length;
  if (n <= 1) return;

  // Bit-reversal permutation
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    while (j & bit) {
      j ^= bit;
      bit >>= 1;
    }
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }

  // Butterfly passes
  const dir = inverse ? 1 : -1;
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (dir * 2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    const half = len >> 1;
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < half; j++) {
        const uIdx = i + j;
        const vIdx = uIdx + half;
        const vr = re[vIdx] * wRe - im[vIdx] * wIm;
        const vi = re[vIdx] * wIm + im[vIdx] * wRe;
        re[vIdx] = re[uIdx] - vr;
        im[vIdx] = im[uIdx] - vi;
        re[uIdx] += vr;
        im[uIdx] += vi;
        const nextWRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextWRe;
      }
    }
  }

  if (inverse) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

export function fft2d(
  re: Float64Array,
  im: Float64Array,
  size: number,
  inverse = false
): void {
  const rowRe = new Float64Array(size);
  const rowIm = new Float64Array(size);

  // Transform rows
  for (let y = 0; y < size; y++) {
    const off = y * size;
    for (let x = 0; x < size; x++) {
      rowRe[x] = re[off + x];
      rowIm[x] = im[off + x];
    }
    fft1d(rowRe, rowIm, inverse);
    for (let x = 0; x < size; x++) {
      re[off + x] = rowRe[x];
      im[off + x] = rowIm[x];
    }
  }

  // Transform columns
  for (let x = 0; x < size; x++) {
    for (let y = 0; y < size; y++) {
      rowRe[y] = re[y * size + x];
      rowIm[y] = im[y * size + x];
    }
    fft1d(rowRe, rowIm, inverse);
    for (let y = 0; y < size; y++) {
      re[y * size + x] = rowRe[y];
      im[y * size + x] = rowIm[y];
    }
  }
}

/**
 * Propagate a 2D optical amplitude field using the Fresnel angular-spectrum
 * transfer function H(fx, fy) = exp(-i * pi * lambda * z * (fx^2 + fy^2)).
 * Pads 28x28 to 32x32 for radix-2 FFT and crops back to 28x28 sensor intensity |U|^2.
 */
export function fresnelPropagateIntensity(
  field: Float32Array,
  height: number,
  width: number,
  wavelengthNm: number,
  distanceMm: number,
  pixelSizeUm: number
): Float32Array {
  const N = 32; // next power of two >= 28
  const re = new Float64Array(N * N);
  const im = new Float64Array(N * N);

  const offY = Math.floor((N - height) / 2);
  const offX = Math.floor((N - width) / 2);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      re[(y + offY) * N + (x + offX)] = field[y * width + x];
    }
  }

  fft2d(re, im, N, false);

  const lambda = wavelengthNm * 1e-9;
  const z = distanceMm * 1e-3;
  const dx = Math.max(0.5, pixelSizeUm) * 1e-6;
  const df = 1.0 / (N * dx);
  const phaseScale = -Math.PI * lambda * z;

  for (let ky = 0; ky < N; ky++) {
    const fy = (ky < N / 2 ? ky : ky - N) * df;
    for (let kx = 0; kx < N; kx++) {
      const fx = (kx < N / 2 ? kx : kx - N) * df;
      const phase = phaseScale * (fx * fx + fy * fy);
      const hr = Math.cos(phase);
      const hi = Math.sin(phase);
      const idx = ky * N + kx;
      const rr = re[idx];
      const ri = im[idx];
      re[idx] = rr * hr - ri * hi;
      im[idx] = rr * hi + ri * hr;
    }
  }

  fft2d(re, im, N, true);

  const out = new Float32Array(height * width);
  let maxVal = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = (y + offY) * N + (x + offX);
      const intensity = re[idx] * re[idx] + im[idx] * im[idx];
      out[y * width + x] = intensity;
      if (intensity > maxVal) maxVal = intensity;
    }
  }
  if (maxVal > 1e-12) {
    for (let i = 0; i < out.length; i++) out[i] /= maxVal;
  }
  return out;
}
