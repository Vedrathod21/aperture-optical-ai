import { useEffect, useRef } from "react";

interface MatrixCanvasProps {
  data: number[];
  size?: number;
  width?: number;
  height?: number;
  colormap?: "grayscale" | "cyan" | "amber" | "signed";
  label?: string;
}

export function MatrixCanvas({
  data,
  size = 28,
  width = 140,
  height = 140,
  colormap = "grayscale",
  label,
}: MatrixCanvasProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || !data.length) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const imgData = ctx.createImageData(size, size);
    let min = Infinity;
    let max = -Infinity;
    for (let i = 0; i < data.length; i++) {
      if (data[i] < min) min = data[i];
      if (data[i] > max) max = data[i];
    }
    const range = max - min > 1e-8 ? max - min : 1;
    const maxAbs = Math.max(Math.abs(min), Math.abs(max), 1e-8);

    for (let i = 0; i < size * size; i++) {
      const raw = data[i] ?? 0;
      const off = i * 4;
      let r = 0;
      let g = 0;
      let b = 0;

      if (colormap === "signed") {
        const v = raw / maxAbs;
        if (v >= 0) {
          r = Math.round(10 + v * 6);
          g = Math.round(16 + v * 166);
          b = Math.round(28 + v * 184);
        } else {
          const nv = -v;
          r = Math.round(10 + nv * 235);
          g = Math.round(16 + nv * 142);
          b = Math.round(28 - nv * 17);
        }
      } else {
        const v = Math.max(0, Math.min(1, (raw - min) / range));
        if (colormap === "cyan") {
          r = Math.round(7 + v * 10);
          g = Math.round(14 + v * 182);
          b = Math.round(24 + v * 198);
        } else if (colormap === "amber") {
          r = Math.round(11 + v * 234);
          g = Math.round(14 + v * 144);
          b = Math.round(22 - v * 11);
        } else {
          const c = Math.round(v * 255);
          r = c;
          g = c;
          b = c;
        }
      }

      imgData.data[off] = r;
      imgData.data[off + 1] = g;
      imgData.data[off + 2] = b;
      imgData.data[off + 3] = 255;
    }

    ctx.putImageData(imgData, 0, 0);
  }, [data, size, colormap]);

  return (
    <canvas
      ref={canvasRef}
      width={size}
      height={size}
      aria-label={label ?? "28x28 optical matrix"}
      style={{ width, height, imageRendering: "pixelated" }}
      className="border border-slate-700 bg-[#07090E] block shrink-0"
    />
  );
}
