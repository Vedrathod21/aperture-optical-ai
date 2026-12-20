import { useEffect, useState } from "react";
import { MatrixCanvas } from "./MatrixCanvas";

interface TrajectoryStep {
  iteration: number;
  fisher_score: number;
  sparsity: number;
}

interface OptimizationResult {
  dataset: string;
  propagation_mode: string;
  model_type: string;
  target_sparsity: number;
  initial_mask: number[];
  optimized_mask: number[];
  initial_test_acc: number;
  optimized_test_acc: number;
  initial_f1: number;
  optimized_f1: number;
  accuracy_delta_pp: number;
  improved: boolean;
  trajectory: TrajectoryStep[];
  duration_ms: number;
}

export interface SavedMaskEntry {
  id: string;
  name: string;
  created_at: string;
  dataset: string;
  propagation_mode: string;
  sparsity: number;
  test_acc: number;
  mask: number[];
}

interface MaskOptimizerPanelProps {
  sharedConfig: {
    dataset: string;
    propagation_mode: string;
    model_type: string;
    sparsity: number;
    read_noise_std: number;
    seed: number;
  };
  onUseForHardware: (entry: { mask: number[]; sparsity: number; label: string }) => void;
}

const SAVED_MASKS_KEY = "aperture_saved_masks_v1";

export function MaskOptimizerPanel({
  sharedConfig,
  onUseForHardware,
}: MaskOptimizerPanelProps) {
  const [iterations, setIterations] = useState(6);
  const [nSamples, setNSamples] = useState(260);
  const [running, setRunning] = useState(false);
  const [result, setResult] = useState<OptimizationResult | null>(null);
  const [savedMasks, setSavedMasks] = useState<SavedMaskEntry[]>([]);
  const [maskName, setMaskName] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    try {
      const raw = localStorage.getItem(SAVED_MASKS_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as SavedMaskEntry[];
        if (Array.isArray(parsed)) setSavedMasks(parsed);
      }
    } catch {
      // ignore storage errors
    }
  }, []);

  function persistSaved(next: SavedMaskEntry[]) {
    setSavedMasks(next);
    try {
      localStorage.setItem(SAVED_MASKS_KEY, JSON.stringify(next.slice(0, 12)));
    } catch {
      // ignore storage errors
    }
  }

  async function handleOptimize() {
    setError(null);
    setRunning(true);
    try {
      const res = await fetch("/api/optimize-mask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset: sharedConfig.dataset,
          propagation_mode: sharedConfig.propagation_mode,
          model_type: sharedConfig.model_type,
          target_sparsity: sharedConfig.sparsity,
          read_noise_std: sharedConfig.read_noise_std,
          iterations,
          n_samples: nSamples,
          seed: sharedConfig.seed,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Mask optimization failed");
      setResult(data);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setRunning(false);
    }
  }

  function handleSaveCurrent() {
    if (!result) return;
    const meanSparsity =
      result.optimized_mask.reduce((a, b) => a + b, 0) / Math.max(1, result.optimized_mask.length);
    const label =
      maskName.trim() ||
      `${result.dataset.replace("synthetic_", "")}-${result.propagation_mode}-s${meanSparsity.toFixed(2)}`;
    const entry: SavedMaskEntry = {
      id: `MSK-${Date.now().toString(36).toUpperCase()}`,
      name: label,
      created_at: new Date().toISOString(),
      dataset: result.dataset,
      propagation_mode: result.propagation_mode,
      sparsity: meanSparsity,
      test_acc: result.optimized_test_acc,
      mask: result.optimized_mask,
    };
    persistSaved([entry, ...savedMasks]);
    setMaskName("");
  }

  function handleDeleteSaved(id: string) {
    persistSaved(savedMasks.filter((m) => m.id !== id));
  }

  function renderTrajectory(steps: TrajectoryStep[]) {
    if (!steps.length) return null;
    const w = 320;
    const h = 112;
    const padL = 36;
    const padR = 12;
    const padT = 12;
    const padB = 22;
    const vals = steps.map((s) => s.fisher_score);
    const minV = Math.min(...vals);
    const maxV = Math.max(...vals);
    const span = maxV - minV > 1e-6 ? maxV - minV : Math.max(0.01, maxV * 0.1);
    const pts = steps
      .map((s, idx) => {
        const x = padL + (idx / Math.max(1, steps.length - 1)) * (w - padL - padR);
        const y = h - padB - ((s.fisher_score - minV) / span) * (h - padT - padB);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

    return (
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-28 bg-[#030509] border border-[#252F3D]">
        <line x1={padL} y1={padT} x2={padL} y2={h - padB} stroke="#1E293B" />
        <line x1={padL} y1={h - padB} x2={w - padR} y2={h - padB} stroke="#1E293B" />
        <polyline fill="none" stroke="#C8A96B" strokeWidth="2" points={pts} />
        <text x={padL - 5} y={padT + 5} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono">
          {maxV.toFixed(3)}
        </text>
        <text x={padL - 5} y={h - padB} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono">
          {minV.toFixed(3)}
        </text>
        <text x={padL} y={h - 6} fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono">
          Iter 0
        </text>
        <text x={w - padR} y={h - 6} textAnchor="end" fill="#64748B" fontSize="9" fontFamily="IBM Plex Mono">
          Iter {steps.length - 1}
        </text>
      </svg>
    );
  }

  return (
    <section className="p-5 border border-[#252F3D] cd-glass space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h3 className="text-sm font-semibold text-[#F4F3EF]">
            Task-Aware Mask Optimizer & Saved Masks
          </h3>
          <p className="text-xs text-[#929CAB] mt-0.5">
            Runs coordinate-wise Fisher-ratio ascent under your sparsity budget and compares real held-out accuracy before vs after.
          </p>
        </div>
        <button
          type="button"
          disabled={running}
          onClick={() => void handleOptimize()}
          className="px-4 py-2 text-xs font-medium cd-btn-metallic disabled:opacity-50 whitespace-nowrap"
        >
          {running ? "Optimizing..." : "Optimize Mask"}
        </button>
      </div>

      <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs pt-2 border-t border-[#252F3D]">
        <label className="block space-y-1">
          <div className="flex justify-between text-[#929CAB]">
            <span>Iterations</span>
            <span className="font-mono text-[#F4F3EF] tabular-nums">{iterations}</span>
          </div>
          <input
            type="range"
            min={2}
            max={10}
            step={1}
            value={iterations}
            onChange={(e) => setIterations(Number(e.target.value))}
            className="w-full"
          />
        </label>
        <label className="block space-y-1">
          <div className="flex justify-between text-[#929CAB]">
            <span>Eval Samples</span>
            <span className="font-mono text-[#F4F3EF] tabular-nums">{nSamples}</span>
          </div>
          <input
            type="range"
            min={160}
            max={400}
            step={20}
            value={nSamples}
            onChange={(e) => setNSamples(Number(e.target.value))}
            className="w-full"
          />
        </label>
        <div className="space-y-1">
          <span className="text-[#929CAB] block">Target Sparsity</span>
          <div className="font-mono text-[#F4F3EF] tabular-nums py-1">
            {sharedConfig.sparsity.toFixed(2)} ({sharedConfig.propagation_mode})
          </div>
        </div>
        <div className="space-y-1">
          <span className="text-[#929CAB] block">Dataset / Model</span>
          <div className="font-mono text-[#F4F3EF] truncate py-1">
            {sharedConfig.dataset} · {sharedConfig.model_type}
          </div>
        </div>
      </div>

      {error && (
        <div className="p-3 border border-amber-500/50 bg-amber-950/30 text-amber-200 text-xs">
          {error}
        </div>
      )}

      {result && (
        <div className="grid lg:grid-cols-12 gap-5 pt-2 border-t border-[#252F3D]">
          <div className="lg:col-span-5 flex items-center justify-around gap-3 p-4 border border-[#252F3D] bg-[#030509]">
            <div className="flex flex-col items-center gap-1.5">
              <MatrixCanvas data={result.initial_mask} width={104} height={104} colormap="amber" />
              <span className="text-[11px] text-[#929CAB]">Initial Mask</span>
              <span className="text-xs font-mono text-[#F4F3EF] tabular-nums">
                {(result.initial_test_acc * 100).toFixed(1)}% acc
              </span>
            </div>
            <div className="flex flex-col items-center gap-1.5">
              <MatrixCanvas data={result.optimized_mask} width={104} height={104} colormap="cyan" />
              <span className="text-[11px] text-[#929CAB]">Optimized Mask</span>
              <span className="text-xs font-mono text-[#C8A96B] font-medium tabular-nums">
                {(result.optimized_test_acc * 100).toFixed(1)}% acc
              </span>
            </div>
          </div>

          <div className="lg:col-span-7 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs font-mono tabular-nums">
              <span className="text-[#D9E0E8]">
                Held-out delta:{" "}
                <span className={result.improved ? "text-emerald-400 font-semibold" : "text-amber-400 font-semibold"}>
                  {result.accuracy_delta_pp >= 0 ? "+" : ""}
                  {result.accuracy_delta_pp.toFixed(1)} pp
                </span>
                <span className="text-[#7A8698] ml-2">
                  ({result.improved ? "improved" : "no gain over baseline"} · {result.duration_ms} ms)
                </span>
              </span>
              <span className="text-[#929CAB]">
                F1 {(result.initial_f1 * 100).toFixed(1)}% → {(result.optimized_f1 * 100).toFixed(1)}%
              </span>
            </div>

            {renderTrajectory(result.trajectory)}

            <div className="flex flex-wrap items-center gap-2">
              <input
                type="text"
                placeholder="Mask label (optional)"
                value={maskName}
                onChange={(e) => setMaskName(e.target.value)}
                className="flex-1 min-w-[160px] border border-[#2E3A4D] bg-[#030509] px-2.5 py-1.5 text-xs text-[#F4F3EF]"
              />
              <button
                type="button"
                onClick={handleSaveCurrent}
                className="px-3 py-1.5 text-xs border border-[#2E3A4D] bg-[#030509] text-[#F4F3EF] hover:border-[#AAB7C8] whitespace-nowrap"
              >
                Save Mask
              </button>
              <button
                type="button"
                onClick={() =>
                  onUseForHardware({
                    mask: result.optimized_mask,
                    sparsity:
                      result.optimized_mask.reduce((a, b) => a + b, 0) /
                      Math.max(1, result.optimized_mask.length),
                    label: "optimized",
                  })
                }
                className="px-3 py-1.5 text-xs border border-[#C8A96B]/60 bg-[#030509] text-[#D9E0E8] hover:bg-[#C8A96B]/20 whitespace-nowrap"
              >
                Send to Photomask
              </button>
            </div>
          </div>
        </div>
      )}

      {savedMasks.length > 0 && (
        <div className="pt-3 border-t border-[#252F3D] space-y-2">
          <div className="text-xs font-medium text-[#D9E0E8]">
            Saved Masks ({savedMasks.length})
          </div>
          <div className="grid sm:grid-cols-2 lg:grid-cols-3 gap-3">
            {savedMasks.map((entry) => (
              <div
                key={entry.id}
                className="p-3 border border-[#252F3D] bg-[#030509] flex items-center gap-3"
              >
                <MatrixCanvas data={entry.mask} width={52} height={52} colormap="cyan" />
                <div className="flex-1 min-w-0 space-y-1 text-xs">
                  <div className="text-[#F4F3EF] truncate font-medium">{entry.name}</div>
                  <div className="text-[11px] font-mono text-[#929CAB] tabular-nums">
                    {(entry.test_acc * 100).toFixed(1)}% · s={entry.sparsity.toFixed(2)}
                  </div>
                  <div className="flex gap-2">
                    <button
                      type="button"
                      onClick={() =>
                        onUseForHardware({
                          mask: entry.mask,
                          sparsity: entry.sparsity,
                          label: entry.name,
                        })
                      }
                      className="text-[11px] text-[#C8A96B] hover:text-[#D9E0E8]"
                    >
                      Load in Hardware
                    </button>
                    <button
                      type="button"
                      onClick={() => handleDeleteSaved(entry.id)}
                      className="text-[11px] text-[#7A8698] hover:text-amber-400"
                    >
                      Delete
                    </button>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </section>
  );
}
