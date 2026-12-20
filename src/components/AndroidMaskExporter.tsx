import { useEffect, useState } from "react";
import { MatrixCanvas } from "./MatrixCanvas";

interface AndroidMaskExporterProps {
  mask: number[];
  sparsity: number;
  maskType: string;
  buildGuide: string;
}

const CHECKLIST_KEY = "aperture_android_checklist_v1";

const DEFAULT_STEPS = [
  { id: "sensor", label: "Remove or expose rear/secondary camera lens assembly (ESD-safe)." },
  { id: "raw", label: "Confirm Camera2 RAW (DNG / 8–12 bit) capture bypassing ISP JPEG compression." },
  { id: "mask", label: "Print binary coded aperture mask on chrome-on-glass or high-contrast film." },
  { id: "spacer", label: "Mount mask parallel to sensor at 0.5–2.0 mm gap with light-tight baffle." },
  { id: "psf", label: "Capture point-spread function (PSF) using a distant pinhole or small LED." },
  { id: "classify", label: "Capture displayed 0–9 digits and confirm test accuracy >= 40% (chance 10%)." },
];

export function AndroidMaskExporter({
  mask,
  sparsity,
  maskType,
  buildGuide,
}: AndroidMaskExporterProps) {
  const [apertureMm, setApertureMm] = useState(3.2);
  const [gapMm, setGapMm] = useState(1.0);
  const [wavelengthNm, setWavelengthNm] = useState(550);
  const [checked, setChecked] = useState<Record<string, boolean>>({});

  useEffect(() => {
    try {
      const saved = localStorage.getItem(CHECKLIST_KEY);
      if (saved) setChecked(JSON.parse(saved));
    } catch {
      // ignore storage errors
    }
  }, []);

  function toggleStep(id: string) {
    setChecked((prev) => {
      const next = { ...prev, [id]: !prev[id] };
      try {
        localStorage.setItem(CHECKLIST_KEY, JSON.stringify(next));
      } catch {
        // ignore storage errors
      }
      return next;
    });
  }

  // Physical optics estimates for a 28x28 mask placed z mm in front of the sensor
  const pitchUm = (apertureMm * 1000) / 28;
  const lambdaM = wavelengthNm * 1e-9;
  const gapM = gapMm * 1e-3;
  const pitchM = pitchUm * 1e-6;
  const fresnelNumber = (pitchM * pitchM) / (lambdaM * gapM);
  const diffractionSpotUm = ((2.44 * lambdaM * gapM) / pitchM) * 1e6;
  const regime =
    fresnelNumber > 1.5
      ? "Geometric shadow (pinhole/mask regime)"
      : fresnelNumber >= 0.4
      ? "Near-field Fresnel diffraction (ideal multiplexing)"
      : "Far-field Fraunhofer diffraction (strong blur)";

  function buildMaskSvg(): string {
    const size = 28;
    const marginMm = 1.0;
    const totalMm = apertureMm + marginMm * 2;
    const cellMm = apertureMm / size;
    const rects: string[] = [];

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const val = mask[y * size + x] ?? 0;
        const open = val >= 0.5;
        rects.push(
          `<rect x="${(marginMm + x * cellMm).toFixed(4)}" y="${(marginMm + y * cellMm).toFixed(4)}" width="${cellMm.toFixed(4)}" height="${cellMm.toFixed(4)}" fill="${open ? "#FFFFFF" : "#000000"}" />`
        );
      }
    }

    return `<?xml version="1.0" encoding="UTF-8"?>
<svg xmlns="http://www.w3.org/2000/svg" width="${totalMm}mm" height="${totalMm}mm" viewBox="0 0 ${totalMm} ${totalMm}">
  <rect width="${totalMm}" height="${totalMm}" fill="#000000" />
  <rect x="${marginMm - 0.15}" y="${marginMm - 0.15}" width="${apertureMm + 0.3}" height="${apertureMm + 0.3}" fill="none" stroke="#FFFFFF" stroke-width="0.06" />
  ${rects.join("\n  ")}
  <!-- Fiducial alignment ticks -->
  <line x1="${totalMm / 2}" y1="0.2" x2="${totalMm / 2}" y2="0.7" stroke="#FFFFFF" stroke-width="0.06" />
  <line x1="${totalMm / 2}" y1="${totalMm - 0.7}" x2="${totalMm / 2}" y2="${totalMm - 0.2}" stroke="#FFFFFF" stroke-width="0.06" />
  <line x1="0.2" y1="${totalMm / 2}" x2="0.7" y2="${totalMm / 2}" stroke="#FFFFFF" stroke-width="0.06" />
  <line x1="${totalMm - 0.7}" y1="${totalMm / 2}" x2="${totalMm - 0.2}" y2="${totalMm / 2}" stroke="#FFFFFF" stroke-width="0.06" />
</svg>`;
  }

  function downloadSvg() {
    const svg = buildMaskSvg();
    const blob = new Blob([svg], { type: "image/svg+xml;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `aperture_mask_${maskType}_${apertureMm.toFixed(1)}mm.svg`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const completedCount = DEFAULT_STEPS.filter((s) => checked[s.id]).length;

  return (
    <div className="space-y-6">
      <section className="grid lg:grid-cols-12 gap-6">
        <div className="lg:col-span-5 p-5 border border-[#252F3D] cd-glass space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-semibold text-[#F4F3EF]">Printable Coded-Aperture Mask</h2>
            <span className="text-xs font-mono text-[#929CAB] tabular-nums">
              {maskType} · {sparsity.toFixed(2)} open
            </span>
          </div>

          <div className="flex items-center gap-5">
            <MatrixCanvas
              data={mask}
              width={140}
              height={140}
              colormap="grayscale"
              label="Printable binary coded aperture mask"
            />
            <div className="space-y-3 text-xs text-[#D9E0E8] flex-1">
              <p>
                Scaled 1:1 with millimeter dimensions and four fiducial alignment ticks for chrome-on-glass or high-contrast laser film.
              </p>
              <button
                type="button"
                onClick={downloadSvg}
                className="px-4 py-2 text-xs font-medium cd-btn-metallic whitespace-nowrap"
              >
                Download SVG Photomask
              </button>
            </div>
          </div>

          <div className="pt-3 border-t border-[#252F3D] space-y-3 text-xs">
            <label className="block space-y-1">
              <div className="flex justify-between text-[#929CAB]">
                <span>Mask active width (sensor region)</span>
                <span className="font-mono text-[#F4F3EF] tabular-nums">{apertureMm.toFixed(1)} mm</span>
              </div>
              <input
                type="range"
                min={1.0}
                max={6.0}
                step={0.2}
                value={apertureMm}
                onChange={(e) => setApertureMm(Number(e.target.value))}
                className="w-full"
              />
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between text-[#929CAB]">
                <span>Mask-to-sensor spacer gap (z)</span>
                <span className="font-mono text-[#F4F3EF] tabular-nums">{gapMm.toFixed(2)} mm</span>
              </div>
              <input
                type="range"
                min={0.3}
                max={3.0}
                step={0.1}
                value={gapMm}
                onChange={(e) => setGapMm(Number(e.target.value))}
                className="w-full"
              />
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between text-[#929CAB]">
                <span>Center illumination wavelength (λ)</span>
                <span className="font-mono text-[#F4F3EF] tabular-nums">{wavelengthNm} nm</span>
              </div>
              <input
                type="range"
                min={450}
                max={680}
                step={10}
                value={wavelengthNm}
                onChange={(e) => setWavelengthNm(Number(e.target.value))}
                className="w-full"
              />
            </label>
          </div>
        </div>

        <div className="lg:col-span-7 space-y-6">
          <div className="p-5 border border-[#252F3D] cd-glass space-y-4">
            <h2 className="text-base font-semibold text-[#F4F3EF]">Physical Optics Check</h2>
            <div className="grid grid-cols-3 gap-4 border-b border-[#252F3D] pb-4">
              <div>
                <div className="text-xs text-[#929CAB]">Feature Pitch</div>
                <div className="text-2xl font-mono font-semibold text-[#F4F3EF] tabular-nums mt-1">
                  {pitchUm.toFixed(1)}
                  <span className="text-xs text-[#929CAB] ml-1">μm</span>
                </div>
              </div>
              <div>
                <div className="text-xs text-[#929CAB]">Fresnel Number</div>
                <div className="text-2xl font-mono font-semibold text-[#C8A96B] tabular-nums mt-1">
                  {fresnelNumber.toFixed(2)}
                </div>
              </div>
              <div>
                <div className="text-xs text-[#929CAB]">Airy Spot Est.</div>
                <div className="text-2xl font-mono font-semibold text-amber-400 tabular-nums mt-1">
                  {diffractionSpotUm.toFixed(1)}
                  <span className="text-xs text-[#929CAB] ml-1">μm</span>
                </div>
              </div>
            </div>
            <p className="text-sm text-[#D9E0E8]">
              Operating regime: <span className="text-[#F4F3EF] font-medium">{regime}</span>
            </p>
          </div>

          <div className="p-5 border border-[#252F3D] cd-glass space-y-3">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-[#F4F3EF]">Android Prototype Checklist</h2>
              <span className="text-xs font-mono text-[#929CAB] tabular-nums">
                {completedCount}/{DEFAULT_STEPS.length} complete
              </span>
            </div>
            <div className="divide-y divide-[#252F3D]/80">
              {DEFAULT_STEPS.map((step) => (
                <label
                  key={step.id}
                  className="flex items-start gap-3 py-2.5 text-sm text-[#D9E0E8] cursor-pointer hover:text-[#F4F3EF]"
                >
                  <input
                    type="checkbox"
                    checked={Boolean(checked[step.id])}
                    onChange={() => toggleStep(step.id)}
                    className="mt-1 accent-[#C8A96B]"
                  />
                  <span className={checked[step.id] ? "line-through text-[#7A8698]" : ""}>
                    {step.label}
                  </span>
                </label>
              ))}
            </div>
          </div>
        </div>
      </section>

      <section className="p-5 border border-[#252F3D] cd-glass space-y-3">
        <h2 className="text-base font-semibold text-[#F4F3EF]">Hardware Build Reference</h2>
        <pre className="whitespace-pre-wrap text-sm font-sans leading-relaxed text-[#D9E0E8] bg-[#030509] p-4 border border-[#252F3D]">
          {buildGuide || "Loading build guide..."}
        </pre>
      </section>
    </div>
  );
}
