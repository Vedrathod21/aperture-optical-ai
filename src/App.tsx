import { useEffect, useState } from "react";
import { MatrixCanvas } from "./components/MatrixCanvas";
import { DrawPad } from "./components/DrawPad";
import { AndroidMaskExporter } from "./components/AndroidMaskExporter";
import { ReportsPanel } from "./components/ReportsPanel";
import { MaskOptimizerPanel } from "./components/MaskOptimizerPanel";
import { CloudDynastyShowcase } from "./components/CloudDynastyShowcase";

interface ComputeProfile {
  model_type: string;
  param_count: number;
  flops_per_inference: number;
  memory_bytes_f32: number;
  inference_latency_ms: number;
  digital_baseline_params: number;
  digital_baseline_flops: number;
}

interface ExperimentSummary {
  id?: string;
  timestamp?: string;
  project: string;
  mode: string;
  dataset?: string;
  propagation_mode?: string;
  model_type?: string;
  n_samples: number;
  epochs: number;
  seed?: number;
  mask_type: string;
  mask_sparsity: number;
  read_noise_std?: number;
  train_accuracy: number;
  test_accuracy: number;
  precision_macro?: number;
  recall_macro?: number;
  f1_macro?: number;
  param_count?: number;
  flops_per_inference?: number;
  measurement_dim: number;
  duration_ms?: number;
  status: string;
}

interface ExperimentRunResult {
  summary: ExperimentSummary;
  compute_profile: ComputeProfile;
  history: number[];
  mask: number[];
  psf: number[];
  samples: { original: number[]; measurement: number[]; label: number; predicted: number }[];
  confusion: number[][];
  duration_ms: number;
}

interface EncodeResult {
  label: number;
  dataset: string;
  propagation_mode: string;
  mask_sparsity: number;
  measurement_energy: number;
  original: number[];
  mask: number[];
  psf: number[];
  clean_measurement: number[];
  noisy_measurement: number[];
}

interface PredictResult {
  predicted: number;
  confidence: number;
  probabilities: number[];
  model_type: string;
  propagation_mode: string;
  mask: number[];
  noisy_measurement: number[];
  reconstruction: number[];
}

interface ReconMetrics {
  mse: number;
  psnr_db: number;
  ssim: number;
}

interface GenerativeLabResult {
  target_digit: number;
  dataset: string;
  compression_ratio: number;
  observed_pixels: number;
  total_pixels: number;
  regularization: number;
  original: number[];
  random_mask: number[];
  random_measurement: number[];
  random_recon: number[];
  random_error: number[];
  random_metrics: ReconMetrics;
  optimized_mask: number[];
  optimized_measurement: number[];
  optimized_recon: number[];
  optimized_error: number[];
  optimized_metrics: ReconMetrics;
  ista_recon: number[];
  ista_metrics: ReconMetrics;
  synthesized_samples: {
    index: number;
    latent_measurement: number[];
    generated_image: number[];
    seed_offset: number;
  }[];
  duration_ms: number;
}

interface MaskComparisonRow {
  mask_type: string;
  actual_sparsity: number;
  train_accuracy: number;
  test_accuracy: number;
  f1_macro: number;
  psnr_db: number;
  ssim: number;
  mse: number;
  duration_ms: number;
}

interface IntelligenceReport {
  total_runs: number;
  best_run: ExperimentSummary | null;
  mean_test_accuracy: number;
  std_test_accuracy: number;
  insights: { severity: "info" | "warning" | "positive"; title: string; detail: string }[];
}

interface NoiseSweepPoint {
  noise_std: number;
  train_acc: number;
  test_acc: number;
  f1_macro?: number;
}

interface TestCaseResult {
  name: string;
  passed: boolean;
  detail: string;
}

type Tab = "dynasty" | "overview" | "optical" | "generative" | "experiments" | "hardware";
type MaskTypeOpt = "random_binary" | "random_gaussian" | "mura_optimized" | "fresnel_zone_plate";
type PropModeOpt = "dense" | "convolutional_psf" | "fresnel";
type DatasetOpt = "synthetic_digits" | "synthetic_fashion" | "synthetic_shapes";
type ModelOpt = "logistic_regression" | "mlp";

const HISTORY_KEY = "aperture_experiment_history_v1";

export function App() {
  const [tab, setTab] = useState<Tab>("dynasty");
  const [scrollProgress, setScrollProgress] = useState(0);

  // Core simulation parameters
  const [dataset, setDataset] = useState<DatasetOpt>("synthetic_digits");
  const [propagationMode, setPropagationMode] = useState<PropModeOpt>("dense");
  const [modelType, setModelType] = useState<ModelOpt>("logistic_regression");
  const [maskType, setMaskType] = useState<MaskTypeOpt>("random_binary");
  const [sparsity, setSparsity] = useState(0.45);
  const [nSamples, setNSamples] = useState(500);
  const [epochs, setEpochs] = useState(40);
  const [seed, setSeed] = useState(42);

  // Extended physical sensor parameters
  const [showAdvancedSensor, setShowAdvancedSensor] = useState(false);
  const [readNoiseStd, setReadNoiseStd] = useState(0.015);
  const [darkCurrent, setDarkCurrent] = useState(0.005);
  const [quantumEfficiency, setQuantumEfficiency] = useState(0.6);
  const [prnuStd, setPrnuStd] = useState(0.0);
  const [temperatureC, setTemperatureC] = useState(25);
  const [exposure, setExposure] = useState(1.0);
  const [gain, setGain] = useState(1.0);
  const [wavelengthNm, setWavelengthNm] = useState(550);
  const [distanceMm, setDistanceMm] = useState(1.0);
  const [bitDepth, setBitDepth] = useState(10);
  const [enableQuantization, setEnableQuantization] = useState(false);
  const [numLayers, setNumLayers] = useState(1);
  const [hardwareMaskOverride, setHardwareMaskOverride] = useState<{
    mask: number[];
    sparsity: number;
    label: string;
  } | null>(null);

  // Generative lab parameters
  const [genDigit, setGenDigit] = useState(0);
  const [compressionRatio, setCompressionRatio] = useState(0.75);
  const [regularization, setRegularization] = useState(0.08);
  const [latentSpread, setLatentSpread] = useState(0.35);

  // Data states
  const [baselineSummary, setBaselineSummary] = useState<ExperimentSummary | null>(null);
  const [runResult, setRunResult] = useState<ExperimentRunResult | null>(null);
  const [runningExp, setRunningExp] = useState(false);
  const [lossHover, setLossHover] = useState<{ epoch: number; loss: number } | null>(null);

  const [history, setHistory] = useState<ExperimentSummary[]>([]);
  const [intelligence, setIntelligence] = useState<IntelligenceReport | null>(null);
  const [maskRows, setMaskRows] = useState<MaskComparisonRow[] | null>(null);
  const [comparingMasks, setComparingMasks] = useState(false);

  const [noiseSweep, setNoiseSweep] = useState<NoiseSweepPoint[] | null>(null);
  const [runningSweep, setRunningSweep] = useState(false);

  const [selectedDigit, setSelectedDigit] = useState(0);
  const [encodeResult, setEncodeResult] = useState<EncodeResult | null>(null);
  const [encoding, setEncoding] = useState(false);

  const [predictResult, setPredictResult] = useState<PredictResult | null>(null);
  const [predicting, setPredicting] = useState(false);

  const [genResult, setGenResult] = useState<GenerativeLabResult | null>(null);
  const [runningGen, setRunningGen] = useState(false);

  const [testReport, setTestReport] = useState<{
    all_passed: boolean;
    results: TestCaseResult[];
  } | null>(null);
  const [runningTests, setRunningTests] = useState(false);

  const [buildGuide, setBuildGuide] = useState("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    try {
      const raw = localStorage.getItem(HISTORY_KEY);
      if (raw) {
        const parsed = JSON.parse(raw) as ExperimentSummary[];
        if (Array.isArray(parsed)) setHistory(parsed);
      }
    } catch {
      // ignore storage errors
    }

    fetch("/api/summary")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setBaselineSummary(d);
      })
      .catch(() => {});

    fetch("/api/docs/build-guide")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.content) setBuildGuide(d.content);
      })
      .catch(() => {});

    void handleEncode(0);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    const onScroll = () => {
      const doc = document.documentElement;
      const max = doc.scrollHeight - window.innerHeight;
      setScrollProgress(max > 0 ? Math.min(1, Math.max(0, window.scrollY / max)) : 0);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "auto" });
    if (tab === "generative" && !genResult) {
      void handleRunGenerative();
    }
    if (tab === "experiments") {
      void refreshIntelligence(history);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab]);

  function persistHistory(next: ExperimentSummary[]) {
    setHistory(next);
    try {
      localStorage.setItem(HISTORY_KEY, JSON.stringify(next.slice(0, 40)));
    } catch {
      // ignore
    }
  }

  async function refreshIntelligence(runs: ExperimentSummary[]) {
    try {
      const res = await fetch("/api/intelligence", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ runs }),
      });
      if (res.ok) setIntelligence(await res.json());
    } catch {
      // ignore
    }
  }

  function sharedPayload() {
    return {
      dataset,
      propagation_mode: propagationMode,
      model_type: modelType,
      mask_type: maskType,
      sparsity,
      seed,
      read_noise_std: readNoiseStd,
      dark_current: darkCurrent,
      quantum_efficiency: quantumEfficiency,
      prnu_std: prnuStd,
      temperature_c: temperatureC,
      exposure,
      gain,
      wavelength_nm: wavelengthNm,
      distance_mm: distanceMm,
      bit_depth: bitDepth,
      enable_quantization: enableQuantization,
      num_layers: numLayers,
    };
  }

  async function handleRunExperiment() {
    setError(null);
    setRunningExp(true);
    try {
      const res = await fetch("/api/experiment", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...sharedPayload(),
          n_samples: nSamples,
          epochs,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Experiment failed");
      setRunResult(data);
      setBaselineSummary(data.summary);
      const nextHist = [data.summary, ...history].slice(0, 40);
      persistHistory(nextHist);
      void refreshIntelligence(nextHist);
      setTab("overview");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningExp(false);
    }
  }

  async function handleCompareMasks() {
    setError(null);
    setComparingMasks(true);
    try {
      const res = await fetch("/api/mask-comparison", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset,
          model_type: modelType,
          propagation_mode: propagationMode,
          sparsity,
          read_noise_std: readNoiseStd,
          n_samples: Math.min(nSamples, 360),
          epochs: Math.min(epochs, 35),
          seed,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Mask comparison failed");
      setMaskRows(data.rows);
      setTab("experiments");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setComparingMasks(false);
    }
  }

  async function handleNoiseSweep() {
    setError(null);
    setRunningSweep(true);
    try {
      const res = await fetch("/api/noise-sweep", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset,
          propagation_mode: propagationMode,
          model_type: modelType,
          n_samples: Math.min(nSamples, 360),
          epochs: Math.min(epochs, 35),
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Noise sweep failed");
      setNoiseSweep(data.results);
      setTab("experiments");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningSweep(false);
    }
  }

  async function handleEncode(digit: number) {
    setError(null);
    setEncoding(true);
    try {
      const res = await fetch("/api/encode", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...sharedPayload(), label: digit }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Encode failed");
      setEncodeResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setEncoding(false);
    }
  }

  async function handlePredictPixels(pixels: number[]) {
    setError(null);
    setPredicting(true);
    try {
      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ ...sharedPayload(), pixels }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Prediction failed");
      setPredictResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setPredicting(false);
    }
  }

  async function handleRunGenerative(digitOverride?: number) {
    setError(null);
    setRunningGen(true);
    try {
      const res = await fetch("/api/generative", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          ...sharedPayload(),
          target_digit: digitOverride ?? genDigit,
          compression_ratio: compressionRatio,
          regularization,
          latent_spread: latentSpread,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Generative lab failed");
      setGenResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningGen(false);
    }
  }

  async function handleRunTests() {
    setError(null);
    setRunningTests(true);
    try {
      const res = await fetch("/api/tests", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Test suite failed");
      setTestReport(data);
      setTab("experiments");
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningTests(false);
    }
  }

  function exportHistory(format: "json" | "csv") {
    if (!history.length) return;
    let content = "";
    let mime = "application/json";
    if (format === "json") {
      content = JSON.stringify(history, null, 2);
    } else {
      mime = "text/csv;charset=utf-8";
      const cols = [
        "id",
        "timestamp",
        "mode",
        "dataset",
        "propagation_mode",
        "model_type",
        "mask_type",
        "mask_sparsity",
        "read_noise_std",
        "train_accuracy",
        "test_accuracy",
        "f1_macro",
        "param_count",
        "duration_ms",
      ];
      const rows = history.map((h) =>
        cols.map((c) => JSON.stringify((h as unknown as Record<string, unknown>)[c] ?? "")).join(",")
      );
      content = [cols.join(","), ...rows].join("\n");
    }
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `aperture_experiments.${format}`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const activeSummary = runResult?.summary ?? baselineSummary;
  const activeMask = runResult?.mask ?? genResult?.optimized_mask ?? encodeResult?.mask ?? [];
  const activeMaskSparsity =
    activeSummary?.mask_sparsity ?? encodeResult?.mask_sparsity ?? sparsity;

  const renderLossChart = (lossData: number[]) => {
    if (!lossData.length) return null;
    const w = 560;
    const h = 176;
    const padL = 42;
    const padR = 16;
    const padT = 16;
    const padB = 26;
    const maxLoss = Math.max(...lossData, 0.1);
    const minLoss = Math.min(...lossData, 0);
    const span = maxLoss - minLoss > 1e-6 ? maxLoss - minLoss : 1;

    const coords = lossData.map((val, idx) => ({
      x: padL + (idx / Math.max(1, lossData.length - 1)) * (w - padL - padR),
      y: h - padB - ((val - minLoss) / span) * (h - padT - padB),
      epoch: idx + 1,
      loss: val,
    }));
    const points = coords.map((c) => `${c.x.toFixed(1)},${c.y.toFixed(1)}`).join(" ");
    const hoverPt = lossHover ? coords[lossHover.epoch - 1] : null;

    return (
      <div className="relative">
        <svg
          viewBox={`0 0 ${w} ${h}`}
          className="w-full h-44 bg-[#030509] border border-[#252F3D] cursor-crosshair"
          onMouseMove={(e) => {
            const rect = e.currentTarget.getBoundingClientRect();
            const relX = ((e.clientX - rect.left) / rect.width) * w;
            const t = (relX - padL) / (w - padL - padR);
            const idx = Math.max(0, Math.min(lossData.length - 1, Math.round(t * (lossData.length - 1))));
            setLossHover({ epoch: idx + 1, loss: lossData[idx] });
          }}
          onMouseLeave={() => setLossHover(null)}
        >
          <line x1={padL} y1={padT} x2={padL} y2={h - padB} stroke="#1E293B" />
          <line x1={padL} y1={h - padB} x2={w - padR} y2={h - padB} stroke="#1E293B" />
          <line
            x1={padL}
            y1={(padT + h - padB) / 2}
            x2={w - padR}
            y2={(padT + h - padB) / 2}
            stroke="#1E293B"
            strokeDasharray="3 3"
          />
          <polyline fill="none" stroke="#C8A96B" strokeWidth="2" points={points} />
          {hoverPt && (
            <>
              <line x1={hoverPt.x} y1={padT} x2={hoverPt.x} y2={h - padB} stroke="#475569" strokeDasharray="2 2" />
              <circle cx={hoverPt.x} cy={hoverPt.y} r="3.5" fill="#C8A96B" />
            </>
          )}
          <text x={padL - 6} y={padT + 4} textAnchor="end" fill="#64748B" fontSize="10" fontFamily="IBM Plex Mono">
            {maxLoss.toFixed(2)}
          </text>
          <text x={padL - 6} y={h - padB} textAnchor="end" fill="#64748B" fontSize="10" fontFamily="IBM Plex Mono">
            {minLoss.toFixed(2)}
          </text>
          <text x={padL} y={h - 8} fill="#64748B" fontSize="10" fontFamily="IBM Plex Mono">
            Ep 1
          </text>
          <text x={w - padR} y={h - 8} textAnchor="end" fill="#64748B" fontSize="10" fontFamily="IBM Plex Mono">
            Ep {lossData.length}
          </text>
        </svg>
        {lossHover && (
          <div className="absolute top-2 right-3 text-xs font-mono text-[#D9E0E8] cd-glass border border-[#2E3A4D] px-2 py-0.5 tabular-nums pointer-events-none">
            Ep {lossHover.epoch} · Loss {lossHover.loss.toFixed(4)}
          </div>
        )}
      </div>
    );
  };

  return (
    <div className="min-h-screen bg-[#030509] text-[#F4F3EF] flex flex-col">
      {/* Subtle Celestial Scroll Progress Indicator */}
      <div className="fixed top-0 left-0 right-0 h-[1.5px] z-30 pointer-events-none bg-transparent">
        <div
          className="h-full origin-left"
          style={{
            transform: `scaleX(${scrollProgress})`,
            background: "linear-gradient(90deg, #C8A96B 0%, #315D91 55%, #6550A0 100%)",
          }}
        />
      </div>

      {/* Strict 3-zone Top Bar Contract — Transparent Midnight Glass */}
      <header className="border-b border-[#AAB7C8]/15 bg-[#030509]/80 backdrop-blur-md sticky top-0 z-20">
        <div className="max-w-[1440px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          <button
            type="button"
            onClick={() => setTab("dynasty")}
            className="cd-heading text-xl font-medium tracking-[0.14em] text-[#F4F3EF] hover:text-[#C8A96B] transition-colors whitespace-nowrap shrink-0"
          >
            Cloud Dynasty
          </button>

          <nav className="cd-nav flex items-center gap-6 overflow-x-auto" aria-label="Primary">
            {(
              [
                ["overview", "Overview"],
                ["optical", "Optical Lab"],
                ["generative", "Generative"],
                ["experiments", "Experiments"],
                ["hardware", "Hardware"],
              ] as [Tab, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setTab(key)}
                className={`cd-nav-link text-[13px] tracking-[0.04em] py-1.5 transition-colors whitespace-nowrap shrink-0 ${
                  tab === key
                    ? "cd-nav-link-active text-[#F4F3EF] font-medium"
                    : "text-[#929CAB] hover:text-[#D9E0E8]"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>

          <button
            type="button"
            disabled={runningExp}
            onClick={() => void handleRunExperiment()}
            className="cd-btn-metallic px-5 py-2 text-xs font-medium tracking-[0.06em] disabled:opacity-50 whitespace-nowrap shrink-0"
          >
            {runningExp ? "Running..." : "Run Experiment"}
          </button>
        </div>
      </header>

      {tab === "dynasty" ? (
        <CloudDynastyShowcase
          onNavigate={(next) => setTab(next)}
          onRunExperiment={() => void handleRunExperiment()}
          activeTestAccuracy={activeSummary?.test_accuracy}
          activeF1={activeSummary?.f1_macro}
          testsPassedCount={testReport?.results.length ?? 16}
        />
      ) : (
      <div className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-8 flex flex-col lg:flex-row gap-6 cd-reveal">
        {/* Left Control & Parameter Console */}
        <aside className="lg:w-[300px] shrink-0 space-y-4">
          <div className="p-5 cd-glass space-y-3.5 text-xs">
            <div className="border-b border-[#252F3D] pb-2.5">
              <h2 className="cd-heading text-lg font-medium text-[#F4F3EF]">System Configuration</h2>
              <p className="text-[#929CAB] mt-0.5 cd-label text-[10px] tracking-[0.14em] uppercase">Simulation Mode · Aperture</p>
            </div>

            <label className="block space-y-1">
              <span className="text-[#929CAB]">Dataset (Synthetic Benchmarks)</span>
              <select
                value={dataset}
                onChange={(e) => setDataset(e.target.value as DatasetOpt)}
                className="w-full border border-[#2E3A4D] bg-[#030509] px-2.5 py-1.5 text-[#F4F3EF] font-mono"
              >
                <option value="synthetic_digits">synthetic_digits (0–9)</option>
                <option value="synthetic_fashion">synthetic_fashion (10 classes)</option>
                <option value="synthetic_shapes">synthetic_shapes (PSF test)</option>
              </select>
            </label>

            <label className="block space-y-1">
              <span className="text-[#929CAB]">Propagation Model</span>
              <select
                value={propagationMode}
                onChange={(e) => setPropagationMode(e.target.value as PropModeOpt)}
                className="w-full border border-[#2E3A4D] bg-[#030509] px-2.5 py-1.5 text-[#F4F3EF] font-mono"
              >
                <option value="dense">dense (linear approx.)</option>
                <option value="convolutional_psf">convolutional_psf (2D PSF)</option>
                <option value="fresnel">fresnel (2D FFT wave optics)</option>
              </select>
            </label>

            <label className="block space-y-1">
              <span className="text-[#929CAB]">AI Backend Model</span>
              <select
                value={modelType}
                onChange={(e) => setModelType(e.target.value as ModelOpt)}
                className="w-full border border-[#2E3A4D] bg-[#030509] px-2.5 py-1.5 text-[#F4F3EF] font-mono"
              >
                <option value="logistic_regression">logistic_regression (linear)</option>
                <option value="mlp">mlp (2-layer ReLU)</option>
              </select>
            </label>

            <label className="block space-y-1">
              <span className="text-[#929CAB]">Coded-Aperture Mask</span>
              <select
                value={maskType}
                onChange={(e) => setMaskType(e.target.value as MaskTypeOpt)}
                className="w-full border border-[#2E3A4D] bg-[#030509] px-2.5 py-1.5 text-[#F4F3EF] font-mono"
              >
                <option value="random_binary">random_binary</option>
                <option value="random_gaussian">random_gaussian</option>
                <option value="mura_optimized">mura_optimized</option>
                <option value="fresnel_zone_plate">fresnel_zone_plate</option>
              </select>
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between text-[#929CAB]">
                <span>Mask Sparsity</span>
                <span className="font-mono text-[#F4F3EF] tabular-nums">{sparsity.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.15}
                max={1.0}
                step={0.05}
                value={sparsity}
                onChange={(e) => setSparsity(Number(e.target.value))}
                className="w-full"
              />
            </label>

            <label className="block space-y-1">
              <div className="flex justify-between text-[#929CAB]">
                <span>Read Noise σ</span>
                <span className="font-mono text-[#F4F3EF] tabular-nums">
                  {readNoiseStd.toFixed(3)}
                </span>
              </div>
              <input
                type="range"
                min={0}
                max={0.15}
                step={0.005}
                value={readNoiseStd}
                onChange={(e) => setReadNoiseStd(Number(e.target.value))}
                className="w-full"
              />
            </label>

            <button
              type="button"
              onClick={() => setShowAdvancedSensor((v) => !v)}
              className="w-full text-left py-1 text-[#C8A96B] hover:text-[#D9E0E8] border-t border-[#252F3D] pt-2"
            >
              {showAdvancedSensor ? "− Hide Sensor Physics" : "+ Advanced Sensor Physics"}
            </button>

            {showAdvancedSensor && (
              <div className="space-y-2.5 pt-1">
                <label className="block space-y-1">
                  <div className="flex justify-between text-[#929CAB]">
                    <span>Dark Current</span>
                    <span className="font-mono text-[#F4F3EF] tabular-nums">{darkCurrent.toFixed(3)}</span>
                  </div>
                  <input type="range" min={0} max={0.05} step={0.005} value={darkCurrent} onChange={(e) => setDarkCurrent(Number(e.target.value))} className="w-full" />
                </label>

                <label className="block space-y-1">
                  <div className="flex justify-between text-[#929CAB]">
                    <span>Quantum Efficiency</span>
                    <span className="font-mono text-[#F4F3EF] tabular-nums">{quantumEfficiency.toFixed(2)}</span>
                  </div>
                  <input type="range" min={0.1} max={1.0} step={0.05} value={quantumEfficiency} onChange={(e) => setQuantumEfficiency(Number(e.target.value))} className="w-full" />
                </label>

                <label className="block space-y-1">
                  <div className="flex justify-between text-[#929CAB]">
                    <span>PRNU Non-Uniformity</span>
                    <span className="font-mono text-[#F4F3EF] tabular-nums">{(prnuStd * 100).toFixed(1)}%</span>
                  </div>
                  <input type="range" min={0} max={0.1} step={0.005} value={prnuStd} onChange={(e) => setPrnuStd(Number(e.target.value))} className="w-full" />
                </label>

                <label className="block space-y-1">
                  <div className="flex justify-between text-[#929CAB]">
                    <span>Temperature</span>
                    <span className="font-mono text-[#F4F3EF] tabular-nums">{temperatureC}°C</span>
                  </div>
                  <input type="range" min={5} max={65} step={5} value={temperatureC} onChange={(e) => setTemperatureC(Number(e.target.value))} className="w-full" />
                </label>

                <div className="grid grid-cols-2 gap-2">
                  <label className="block space-y-1">
                    <span className="text-[#929CAB]">Exposure ×</span>
                    <input type="number" step={0.1} min={0.1} max={3} value={exposure} onChange={(e) => setExposure(Number(e.target.value))} className="w-full border border-[#2E3A4D] bg-[#030509] px-2 py-1 font-mono text-[#F4F3EF]" />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[#929CAB]">Gain ×</span>
                    <input type="number" step={0.1} min={0.5} max={4} value={gain} onChange={(e) => setGain(Number(e.target.value))} className="w-full border border-[#2E3A4D] bg-[#030509] px-2 py-1 font-mono text-[#F4F3EF]" />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[#929CAB]">λ (nm)</span>
                    <input type="number" step={10} min={400} max={750} value={wavelengthNm} onChange={(e) => setWavelengthNm(Number(e.target.value))} className="w-full border border-[#2E3A4D] bg-[#030509] px-2 py-1 font-mono text-[#F4F3EF]" />
                  </label>
                  <label className="block space-y-1">
                    <span className="text-[#929CAB]">Gap z (mm)</span>
                    <input type="number" step={0.1} min={0.2} max={5} value={distanceMm} onChange={(e) => setDistanceMm(Number(e.target.value))} className="w-full border border-[#2E3A4D] bg-[#030509] px-2 py-1 font-mono text-[#F4F3EF]" />
                  </label>
                </div>

                <label className="flex items-center justify-between pt-1 text-[#D9E0E8]">
                  <span>ADC Quantization ({bitDepth}-bit)</span>
                  <input type="checkbox" checked={enableQuantization} onChange={(e) => setEnableQuantization(e.target.checked)} className="accent-[#C8A96B]" />
                </label>
                {enableQuantization && (
                  <input type="range" min={4} max={14} step={2} value={bitDepth} onChange={(e) => setBitDepth(Number(e.target.value))} className="w-full" />
                )}

                <label className="block space-y-1 pt-1">
                  <div className="flex justify-between text-[#929CAB]">
                    <span>Optical Layers</span>
                    <span className="font-mono text-[#F4F3EF] tabular-nums">{numLayers}</span>
                  </div>
                  <input type="range" min={1} max={3} step={1} value={numLayers} onChange={(e) => setNumLayers(Number(e.target.value))} className="w-full" />
                </label>
              </div>
            )}

            <div className="grid grid-cols-3 gap-2 pt-2 border-t border-[#252F3D]">
              <label className="space-y-1 block">
                <span className="text-[#929CAB]">Samples</span>
                <input type="number" min={100} max={1000} step={50} value={nSamples} onChange={(e) => setNSamples(Number(e.target.value))} className="w-full border border-[#2E3A4D] bg-[#030509] px-2 py-1 font-mono tabular-nums text-[#F4F3EF]" />
              </label>
              <label className="space-y-1 block">
                <span className="text-[#929CAB]">Epochs</span>
                <input type="number" min={10} max={120} step={10} value={epochs} onChange={(e) => setEpochs(Number(e.target.value))} className="w-full border border-[#2E3A4D] bg-[#030509] px-2 py-1 font-mono tabular-nums text-[#F4F3EF]" />
              </label>
              <label className="space-y-1 block">
                <span className="text-[#929CAB]">Seed</span>
                <input type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))} className="w-full border border-[#2E3A4D] bg-[#030509] px-2 py-1 font-mono tabular-nums text-[#F4F3EF]" />
              </label>
            </div>

            <div className="pt-3 border-t border-[#252F3D] space-y-2">
              <button type="button" disabled={comparingMasks} onClick={() => void handleCompareMasks()} className="w-full px-3 py-2 border border-[#2E3A4D] bg-[#030509] text-[#F4F3EF] hover:border-[#AAB7C8] disabled:opacity-50">
                {comparingMasks ? "Comparing 4 Masks..." : "Compare All 4 Masks"}
              </button>
              <button type="button" disabled={runningSweep} onClick={() => void handleNoiseSweep()} className="w-full px-3 py-2 border border-[#2E3A4D] bg-[#030509] text-[#F4F3EF] hover:border-[#AAB7C8] disabled:opacity-50">
                {runningSweep ? "Sweeping Noise..." : "Run Noise Sweep"}
              </button>
              <button type="button" disabled={runningTests} onClick={() => void handleRunTests()} className="w-full px-3 py-2 border border-[#2E3A4D] bg-[#030509] text-[#F4F3EF] hover:border-[#AAB7C8] disabled:opacity-50">
                {runningTests ? "Running 16 Tests..." : "Run Verification Suite"}
              </button>
            </div>
          </div>
        </aside>

        {/* Main Viewport Stage */}
        <main className="flex-1 min-w-0 space-y-6">
          {error && (
            <div className="p-3 border border-amber-500/50 bg-amber-950/30 text-amber-200 text-sm">
              {error}
            </div>
          )}

          {/* Metric Header Strip */}
          {activeSummary && (
            <section className="grid grid-cols-2 md:grid-cols-5 border border-[#252F3D] cd-glass divide-y md:divide-y-0 md:divide-x divide-[#252F3D]">
              <div className="p-4">
                <div className="text-xs text-[#929CAB]">Channel Signal</div>
                <div className={`text-lg font-semibold mt-1 ${activeSummary.status === "VERIFIED" ? "text-emerald-400" : "text-amber-400"}`}>
                  {activeSummary.status === "VERIFIED" ? "● Verified" : "▲ Low Signal"}
                </div>
                <div className="text-[11px] font-mono text-[#7A8698] mt-0.5">Simulation</div>
              </div>
              <div className="p-4">
                <div className="text-xs text-[#929CAB]">Train Accuracy</div>
                <div className="text-2xl font-mono font-semibold text-[#F4F3EF] tabular-nums mt-0.5">
                  {(activeSummary.train_accuracy * 100).toFixed(1)}
                  <span className="text-xs text-[#929CAB] ml-1">%</span>
                </div>
              </div>
              <div className="p-4">
                <div className="text-xs text-[#929CAB]">Test Accuracy</div>
                <div className="text-2xl font-mono font-semibold text-[#C8A96B] tabular-nums mt-0.5">
                  {(activeSummary.test_accuracy * 100).toFixed(1)}
                  <span className="text-xs text-[#929CAB] ml-1">%</span>
                </div>
                <div className="text-[11px] font-mono text-[#7A8698]">Chance 10.0%</div>
              </div>
              <div className="p-4">
                <div className="text-xs text-[#929CAB]">Macro F1</div>
                <div className="text-2xl font-mono font-semibold text-[#F4F3EF] tabular-nums mt-0.5">
                  {activeSummary.f1_macro !== undefined ? (activeSummary.f1_macro * 100).toFixed(1) : "—"}
                  {activeSummary.f1_macro !== undefined && <span className="text-xs text-[#929CAB] ml-1">%</span>}
                </div>
              </div>
              <div className="p-4">
                <div className="text-xs text-[#929CAB]">Mask Open Ratio</div>
                <div className="text-2xl font-mono font-semibold text-[#F4F3EF] tabular-nums mt-0.5">
                  {activeSummary.mask_sparsity.toFixed(3)}
                </div>
              </div>
            </section>
          )}

          {/* OVERVIEW TAB */}
          {tab === "overview" && (
            <div className="space-y-6">
              {runResult ? (
                <>
                  <div className="grid xl:grid-cols-12 gap-6">
                    <section className="xl:col-span-7 p-5 border border-[#252F3D] cd-glass space-y-3">
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-semibold text-[#F4F3EF]">Training Loss ({runResult.summary.model_type})</h3>
                        <span className="text-xs font-mono text-[#929CAB] tabular-nums">
                          {runResult.summary.propagation_mode} · {runResult.duration_ms} ms
                        </span>
                      </div>
                      {renderLossChart(runResult.history)}
                    </section>

                    <section className="xl:col-span-5 p-5 border border-[#252F3D] cd-glass space-y-3">
                      <div className="flex items-center justify-between">
                        <h3 className="text-sm font-semibold text-[#F4F3EF]">Mask & Computed PSF</h3>
                        <span className="text-xs font-mono text-[#929CAB]">{runResult.summary.mask_type}</span>
                      </div>
                      <div className="flex items-center justify-around gap-3 pt-2">
                        <div className="flex flex-col items-center gap-1.5">
                          <MatrixCanvas data={runResult.mask} width={126} height={126} colormap="amber" />
                          <span className="text-[11px] text-[#929CAB]">Aperture Mask</span>
                        </div>
                        <div className="flex flex-col items-center gap-1.5">
                          <MatrixCanvas data={runResult.psf} width={126} height={126} colormap="cyan" />
                          <span className="text-[11px] text-[#929CAB]">PSF Intensity</span>
                        </div>
                      </div>
                    </section>
                  </div>

                  {/* Performance & Computational Efficiency */}
                  <section className="p-5 border border-[#252F3D] cd-glass space-y-3">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <h3 className="text-sm font-semibold text-[#F4F3EF]">
                        Digital Backend Compute Profile (Measured)
                      </h3>
                      <span className="text-xs text-[#929CAB]">
                        Compared against 784→128→10 digital MLP reference (simulation only, no hardware energy claims)
                      </span>
                    </div>
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-xs">
                      <div className="p-3 border border-[#252F3D] bg-[#030509]">
                        <div className="text-[#929CAB]">Parameters</div>
                        <div className="text-lg font-mono text-[#F4F3EF] tabular-nums mt-0.5">
                          {runResult.compute_profile.param_count.toLocaleString()}
                        </div>
                        <div className="text-[#7A8698] font-mono">
                          Ref: {runResult.compute_profile.digital_baseline_params.toLocaleString()}
                        </div>
                      </div>
                      <div className="p-3 border border-[#252F3D] bg-[#030509]">
                        <div className="text-[#929CAB]">FLOPs / Inference</div>
                        <div className="text-lg font-mono text-[#C8A96B] tabular-nums mt-0.5">
                          {runResult.compute_profile.flops_per_inference.toLocaleString()}
                        </div>
                        <div className="text-[#7A8698] font-mono">
                          Ref: {runResult.compute_profile.digital_baseline_flops.toLocaleString()}
                        </div>
                      </div>
                      <div className="p-3 border border-[#252F3D] bg-[#030509]">
                        <div className="text-[#929CAB]">Weights Memory (f32)</div>
                        <div className="text-lg font-mono text-[#F4F3EF] tabular-nums mt-0.5">
                          {(runResult.compute_profile.memory_bytes_f32 / 1024).toFixed(1)} KB
                        </div>
                      </div>
                      <div className="p-3 border border-[#252F3D] bg-[#030509]">
                        <div className="text-[#929CAB]">CPU Latency / Sample</div>
                        <div className="text-lg font-mono text-[#F4F3EF] tabular-nums mt-0.5">
                          {runResult.compute_profile.inference_latency_ms.toFixed(3)} ms
                        </div>
                      </div>
                    </div>
                  </section>

                  <div className="grid xl:grid-cols-12 gap-6">
                    <section className="xl:col-span-6 p-5 border border-[#252F3D] cd-glass space-y-3">
                      <h3 className="text-sm font-semibold text-[#F4F3EF]">Confusion Matrix (Test Set)</h3>
                      <div className="overflow-x-auto">
                        <table className="border-collapse font-mono text-[11px] tabular-nums">
                          <thead>
                            <tr>
                              <th className="w-6 h-6 text-[#7A8698] font-normal">y\ŷ</th>
                              {Array.from({ length: 10 }, (_, c) => (
                                <th key={c} className="w-7 h-6 text-center text-[#929CAB] font-normal">{c}</th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {runResult.confusion.map((row, r) => {
                              const rowMax = Math.max(...row, 1);
                              return (
                                <tr key={r}>
                                  <td className="text-[#929CAB] pr-1.5 text-right">{r}</td>
                                  {row.map((val, c) => {
                                    const alpha = val / rowMax;
                                    return (
                                      <td
                                        key={c}
                                        title={`True ${r}, Pred ${c}: ${val}`}
                                        className="w-7 h-7 text-center border border-[#07090E]"
                                        style={{
                                          backgroundColor:
                                            val === 0
                                              ? "#0B0F17"
                                              : r === c
                                              ? `rgba(200, 169, 107, ${0.25 + alpha * 0.65})`
                                              : `rgba(245, 158, 11, ${0.15 + alpha * 0.55})`,
                                          color: alpha > 0.5 ? "#07090E" : "#CBD5E1",
                                        }}
                                      >
                                        {val || "·"}
                                      </td>
                                    );
                                  })}
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </section>

                    <section className="xl:col-span-6 p-5 border border-[#252F3D] cd-glass space-y-3">
                      <h3 className="text-sm font-semibold text-[#F4F3EF]">Test Samples (Input → Sensor)</h3>
                      <div className="grid grid-cols-2 sm:grid-cols-3 gap-3">
                        {runResult.samples.map((s, idx) => (
                          <div key={idx} className="p-2.5 border border-[#252F3D] bg-[#030509] space-y-2">
                            <div className="flex justify-between text-xs font-mono tabular-nums">
                              <span className="text-[#929CAB]">y={s.label}</span>
                              <span className={s.label === s.predicted ? "text-emerald-400" : "text-amber-400"}>
                                ŷ={s.predicted}
                              </span>
                            </div>
                            <div className="flex items-center justify-center gap-1.5">
                              <MatrixCanvas data={s.original} width={64} height={64} colormap="grayscale" />
                              <MatrixCanvas data={s.measurement} width={64} height={64} colormap="cyan" />
                            </div>
                          </div>
                        ))}
                      </div>
                    </section>
                  </div>
                </>
              ) : (
                <section className="p-6 border border-[#252F3D] cd-glass space-y-4">
                  <div className="space-y-1.5 max-w-3xl">
                    <h2 className="text-xl font-semibold text-[#F4F3EF]">
                      Aperture — Optical AI & Computational Imaging Platform
                    </h2>
                    <p className="text-sm text-[#929CAB] leading-relaxed">
                      Research simulation platform for lensless coded-aperture camera sensors acting as analog optical encoders. Configure propagation physics (<span className="font-mono text-[#D9E0E8]">dense</span>, <span className="font-mono text-[#D9E0E8]">convolutional_psf</span>, or <span className="font-mono text-[#D9E0E8]">fresnel</span> FFT wave optics), swap AI backends (<span className="font-mono text-[#D9E0E8]">logistic_regression</span> or <span className="font-mono text-[#D9E0E8]">mlp</span>), benchmark masks under identical conditions, and inspect real compressed-sensing reconstructions.
                    </p>
                  </div>
                  <div className="flex flex-wrap gap-2.5">
                    <button type="button" onClick={() => void handleRunExperiment()} className="px-4 py-2 text-xs font-medium cd-btn-metallic">
                      Run Experiment
                    </button>
                    <button type="button" onClick={() => void handleCompareMasks()} className="px-4 py-2 text-xs border border-[#2E3A4D] bg-[#030509] text-[#F4F3EF] hover:border-[#AAB7C8]">
                      Compare All 4 Masks
                    </button>
                    <button type="button" onClick={() => setTab("generative")} className="px-4 py-2 text-xs border border-[#2E3A4D] bg-[#030509] text-[#F4F3EF] hover:border-[#AAB7C8]">
                      Open Generative Lab
                    </button>
                  </div>
                </section>
              )}
            </div>
          )}

          {/* OPTICAL LAB TAB */}
          {tab === "optical" && (
            <div className="space-y-6">
              <section className="p-5 border border-[#252F3D] cd-glass space-y-4">
                <div>
                  <h2 className="text-base font-semibold text-[#F4F3EF]">
                    Live Draw or Camera Capture → Optical Sensor Prediction
                  </h2>
                  <p className="text-xs text-[#929CAB] mt-0.5">
                    Active pipeline: <span className="font-mono text-[#D9E0E8]">{dataset}</span> · <span className="font-mono text-[#D9E0E8]">{propagationMode}</span> · <span className="font-mono text-[#D9E0E8]">{modelType}</span>
                  </p>
                </div>

                <div className="flex flex-wrap items-start gap-6">
                  <DrawPad onPredict={(px) => void handlePredictPixels(px)} busy={predicting} />

                  {predictResult ? (
                    <div className="flex-1 min-w-[260px] space-y-4">
                      <div className="grid grid-cols-3 gap-3">
                        <div className="space-y-1.5">
                          <div className="text-xs text-[#929CAB]">Coded Mask</div>
                          <MatrixCanvas data={predictResult.mask} width={108} height={108} colormap="amber" />
                        </div>
                        <div className="space-y-1.5">
                          <div className="text-xs text-[#929CAB]">Sensor Readout</div>
                          <MatrixCanvas data={predictResult.noisy_measurement} width={108} height={108} colormap="cyan" />
                        </div>
                        <div className="space-y-1.5">
                          <div className="text-xs text-[#929CAB]">CG Reconstruction</div>
                          <MatrixCanvas data={predictResult.reconstruction} width={108} height={108} colormap="grayscale" />
                        </div>
                      </div>

                      <div className="p-3.5 border border-[#252F3D] bg-[#030509] space-y-2.5">
                        <div className="flex items-baseline justify-between">
                          <span className="text-xs text-[#929CAB]">Prediction ({predictResult.model_type})</span>
                          <span className="text-xl font-mono font-semibold text-[#C8A96B] tabular-nums">
                            Class {predictResult.predicted}
                            <span className="text-xs text-[#929CAB] font-normal ml-1.5">
                              ({(predictResult.confidence * 100).toFixed(1)}%)
                            </span>
                          </span>
                        </div>
                        <div className="grid grid-cols-5 sm:grid-cols-10 gap-1.5">
                          {predictResult.probabilities.map((p, c) => (
                            <div key={c} className="text-center space-y-1">
                              <div className="h-10 bg-[#080F1D] border border-[#252F3D] flex items-end">
                                <div className={c === predictResult.predicted ? "w-full bg-[#C8A96B]" : "w-full bg-slate-600"} style={{ height: `${Math.max(2, p * 100)}%` }} />
                              </div>
                              <div className="text-[11px] font-mono text-[#929CAB]">{c}</div>
                            </div>
                          ))}
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="flex-1 min-w-[240px] p-5 border border-[#252F3D] bg-[#030509] text-sm text-[#929CAB]">
                      Draw a pattern or capture a frame from your camera, then click <span className="text-[#F4F3EF] font-medium">Encode & Predict</span>.
                    </div>
                  )}
                </div>
              </section>

              <section className="p-5 border border-[#252F3D] cd-glass space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <h2 className="text-base font-semibold text-[#F4F3EF]">Single-Sample Propagation Inspector</h2>
                  <div className="flex flex-wrap items-center gap-1">
                    {Array.from({ length: 10 }, (_, d) => (
                      <button
                        key={d}
                        type="button"
                        onClick={() => {
                          setSelectedDigit(d);
                          void handleEncode(d);
                        }}
                        className={`w-8 h-8 text-xs font-mono border ${
                          selectedDigit === d
                            ? "bg-[#C8A96B] text-[#030509] border-[#C8A96B] font-semibold"
                            : "bg-[#030509] border-[#2E3A4D] text-[#D9E0E8]"
                        }`}
                      >
                        {d}
                      </button>
                    ))}
                    <button type="button" disabled={encoding} onClick={() => void handleEncode(selectedDigit)} className="ml-2 px-3 py-1.5 text-xs border border-[#2E3A4D] bg-[#030509] text-[#F4F3EF] disabled:opacity-50">
                      {encoding ? "Encoding..." : "Update"}
                    </button>
                  </div>
                </div>

                {encodeResult && (
                  <div className="grid grid-cols-2 md:grid-cols-5 gap-3">
                    <div className="p-3 border border-[#252F3D] bg-[#030509] flex flex-col items-center gap-2">
                      <span className="text-xs text-[#929CAB]">Object x</span>
                      <MatrixCanvas data={encodeResult.original} width={116} height={116} colormap="grayscale" />
                    </div>
                    <div className="p-3 border border-[#252F3D] bg-[#030509] flex flex-col items-center gap-2">
                      <span className="text-xs text-[#929CAB]">Mask M</span>
                      <MatrixCanvas data={encodeResult.mask} width={116} height={116} colormap="amber" />
                    </div>
                    <div className="p-3 border border-[#252F3D] bg-[#030509] flex flex-col items-center gap-2">
                      <span className="text-xs text-[#929CAB]">PSF</span>
                      <MatrixCanvas data={encodeResult.psf} width={116} height={116} colormap="cyan" />
                    </div>
                    <div className="p-3 border border-[#252F3D] bg-[#030509] flex flex-col items-center gap-2">
                      <span className="text-xs text-[#929CAB]">Clean Signal</span>
                      <MatrixCanvas data={encodeResult.clean_measurement} width={116} height={116} colormap="signed" />
                    </div>
                    <div className="p-3 border border-[#252F3D] bg-[#030509] flex flex-col items-center gap-2">
                      <span className="text-xs text-[#929CAB] font-mono tabular-nums">Noisy y (Σ={encodeResult.measurement_energy.toFixed(0)})</span>
                      <MatrixCanvas data={encodeResult.noisy_measurement} width={116} height={116} colormap="cyan" />
                    </div>
                  </div>
                )}
              </section>
            </div>
          )}

          {/* GENERATIVE & RECONSTRUCTION TAB */}
          {tab === "generative" && (
            <div className="space-y-6">
              <section className="p-5 border border-[#252F3D] cd-glass space-y-4">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-base font-semibold text-[#F4F3EF]">
                      Image Reconstruction & Generative Optical Encoder
                    </h2>
                    <p className="text-xs text-[#929CAB] mt-0.5">
                      Evaluates L2 Conjugate Gradient vs L1 ISTA sparse recovery using PSNR, SSIM, MSE, and residual error maps, then synthesizes class-conditional samples from compressed sensor space.
                    </p>
                  </div>
                  <button type="button" disabled={runningGen} onClick={() => void handleRunGenerative()} className="px-4 py-2 text-xs font-medium cd-btn-metallic disabled:opacity-50">
                    {runningGen ? "Reconstructing..." : "Run Reconstruction"}
                  </button>
                </div>

                <div className="grid sm:grid-cols-2 lg:grid-cols-4 gap-4 text-xs pt-2 border-t border-[#252F3D]">
                  <div className="space-y-1">
                    <span className="text-[#929CAB] block">Target Class</span>
                    <div className="flex gap-1">
                      {[0, 1, 2, 3, 4].map((d) => (
                        <button key={d} type="button" onClick={() => { setGenDigit(d); void handleRunGenerative(d); }} className={`flex-1 py-1 font-mono border ${genDigit === d ? "bg-[#C8A96B] text-[#030509] border-[#C8A96B] font-semibold" : "bg-[#030509] border-[#2E3A4D] text-[#D9E0E8]"}`}>
                          {d}
                        </button>
                      ))}
                    </div>
                  </div>
                  <label className="block space-y-1">
                    <div className="flex justify-between text-[#929CAB]">
                      <span>Sensor Retention</span>
                      <span className="font-mono text-[#F4F3EF] tabular-nums">{(compressionRatio * 100).toFixed(0)}%</span>
                    </div>
                    <input type="range" min={0.25} max={1.0} step={0.05} value={compressionRatio} onChange={(e) => setCompressionRatio(Number(e.target.value))} className="w-full" />
                  </label>
                  <label className="block space-y-1">
                    <div className="flex justify-between text-[#929CAB]">
                      <span>Ridge λ</span>
                      <span className="font-mono text-[#F4F3EF] tabular-nums">{regularization.toFixed(3)}</span>
                    </div>
                    <input type="range" min={0.01} max={0.4} step={0.01} value={regularization} onChange={(e) => setRegularization(Number(e.target.value))} className="w-full" />
                  </label>
                  <label className="block space-y-1">
                    <div className="flex justify-between text-[#929CAB]">
                      <span>Latent Spread α</span>
                      <span className="font-mono text-[#F4F3EF] tabular-nums">{latentSpread.toFixed(2)}</span>
                    </div>
                    <input type="range" min={0} max={1.2} step={0.05} value={latentSpread} onChange={(e) => setLatentSpread(Number(e.target.value))} className="w-full" />
                  </label>
                </div>
              </section>

              {genResult && (
                <>
                  <section className="grid xl:grid-cols-3 gap-5">
                    <div className="p-4 border border-[#252F3D] cd-glass space-y-3">
                      <div>
                        <h3 className="text-sm font-semibold text-[#F4F3EF]">Random Mask · L2 CG</h3>
                        <p className="text-xs font-mono text-[#929CAB] tabular-nums mt-0.5">
                          PSNR {genResult.random_metrics.psnr_db.toFixed(2)} dB · SSIM {genResult.random_metrics.ssim.toFixed(3)} · MSE {genResult.random_metrics.mse.toFixed(4)}
                        </p>
                      </div>
                      <div className="flex items-center justify-around">
                        <div className="flex flex-col items-center gap-1">
                          <MatrixCanvas data={genResult.random_recon} width={104} height={104} colormap="grayscale" />
                          <span className="text-[11px] text-[#929CAB]">Recon x̂</span>
                        </div>
                        <div className="flex flex-col items-center gap-1">
                          <MatrixCanvas data={genResult.random_error} width={104} height={104} colormap="amber" />
                          <span className="text-[11px] text-[#929CAB]">Error |x-x̂|</span>
                        </div>
                      </div>
                    </div>

                    <div className="p-4 border border-[#252F3D] cd-glass space-y-3">
                      <div>
                        <h3 className="text-sm font-semibold text-[#F4F3EF]">Co-Designed MURA · L2 CG</h3>
                        <p className="text-xs font-mono text-[#C8A96B] tabular-nums mt-0.5">
                          PSNR {genResult.optimized_metrics.psnr_db.toFixed(2)} dB · SSIM {genResult.optimized_metrics.ssim.toFixed(3)} · MSE {genResult.optimized_metrics.mse.toFixed(4)}
                        </p>
                      </div>
                      <div className="flex items-center justify-around">
                        <div className="flex flex-col items-center gap-1">
                          <MatrixCanvas data={genResult.optimized_recon} width={104} height={104} colormap="grayscale" />
                          <span className="text-[11px] text-[#929CAB]">Recon x̂</span>
                        </div>
                        <div className="flex flex-col items-center gap-1">
                          <MatrixCanvas data={genResult.optimized_error} width={104} height={104} colormap="amber" />
                          <span className="text-[11px] text-[#929CAB]">Error |x-x̂|</span>
                        </div>
                      </div>
                    </div>

                    <div className="p-4 border border-[#252F3D] cd-glass space-y-3">
                      <div>
                        <h3 className="text-sm font-semibold text-[#F4F3EF]">Co-Designed · L1 ISTA</h3>
                        <p className="text-xs font-mono text-[#D9E0E8] tabular-nums mt-0.5">
                          PSNR {genResult.ista_metrics.psnr_db.toFixed(2)} dB · SSIM {genResult.ista_metrics.ssim.toFixed(3)} · MSE {genResult.ista_metrics.mse.toFixed(4)}
                        </p>
                      </div>
                      <div className="flex items-center justify-around">
                        <div className="flex flex-col items-center gap-1">
                          <MatrixCanvas data={genResult.ista_recon} width={104} height={104} colormap="grayscale" />
                          <span className="text-[11px] text-[#929CAB]">Sparse x̂</span>
                        </div>
                        <div className="flex flex-col items-center gap-1">
                          <MatrixCanvas data={genResult.original} width={104} height={104} colormap="grayscale" />
                          <span className="text-[11px] text-[#929CAB]">Ground Truth</span>
                        </div>
                      </div>
                    </div>
                  </section>

                  <section className="p-5 border border-[#252F3D] cd-glass space-y-4">
                    <div className="flex flex-wrap items-center justify-between gap-2">
                      <div>
                        <h3 className="text-sm font-semibold text-[#F4F3EF]">
                          Class-Conditional Optical Synthesis ({genResult.dataset} · Class {genResult.target_digit})
                        </h3>
                        <p className="text-xs text-[#929CAB] mt-0.5">
                          {genResult.observed_pixels}/{genResult.total_pixels} sensor pixels observed · solved in {genResult.duration_ms} ms
                        </p>
                      </div>
                    </div>
                    <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                      {genResult.synthesized_samples.map((s) => (
                        <div key={s.index} className="p-3 border border-[#252F3D] bg-[#030509] space-y-2">
                          <div className="text-xs font-mono text-[#929CAB]">Sample #{s.index} · z+{s.seed_offset}</div>
                          <div className="flex items-center justify-center gap-2">
                            <MatrixCanvas data={s.latent_measurement} width={72} height={72} colormap="cyan" />
                            <MatrixCanvas data={s.generated_image} width={72} height={72} colormap="grayscale" />
                          </div>
                        </div>
                      ))}
                    </div>
                  </section>
                </>
              )}

              <MaskOptimizerPanel
                sharedConfig={{
                  dataset,
                  propagation_mode: propagationMode,
                  model_type: modelType,
                  sparsity,
                  read_noise_std: readNoiseStd,
                  seed,
                }}
                onUseForHardware={(entry) => {
                  setHardwareMaskOverride(entry);
                  setTab("hardware");
                }}
              />
            </div>
          )}

          {/* EXPERIMENTS & INTELLIGENCE TAB */}
          {tab === "experiments" && (
            <div className="space-y-6">
              {/* Experiment Intelligence */}
              <section className="p-5 border border-[#252F3D] cd-glass space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h2 className="text-base font-semibold text-[#F4F3EF]">Experiment Intelligence</h2>
                  {intelligence && intelligence.total_runs > 0 && (
                    <span className="text-xs font-mono text-[#929CAB] tabular-nums">
                      n={intelligence.total_runs} · mean {(intelligence.mean_test_accuracy * 100).toFixed(1)}% · std ±{(intelligence.std_test_accuracy * 100).toFixed(1)}%
                    </span>
                  )}
                </div>
                <div className="grid md:grid-cols-2 gap-3">
                  {(intelligence?.insights ?? []).map((ins, i) => (
                    <div key={i} className="p-3.5 border border-[#252F3D] bg-[#030509] space-y-1">
                      <div className={`text-xs font-semibold ${ins.severity === "positive" ? "text-emerald-400" : ins.severity === "warning" ? "text-amber-400" : "text-[#C8A96B]"}`}>
                        {ins.title}
                      </div>
                      <p className="text-xs text-[#929CAB] leading-relaxed">{ins.detail}</p>
                    </div>
                  ))}
                </div>
              </section>

              {/* Controlled Mask Comparison */}
              {maskRows && (
                <section className="p-5 border border-[#252F3D] cd-glass space-y-3">
                  <h3 className="text-sm font-semibold text-[#F4F3EF]">
                    Controlled Mask Comparison (Identical Seed, Dataset, Noise & Model)
                  </h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left border-collapse font-mono tabular-nums">
                      <thead>
                        <tr className="border-b border-[#252F3D] text-[#929CAB]">
                          <th className="py-2 pr-4 font-normal">Mask Type</th>
                          <th className="py-2 pr-4 font-normal">Sparsity</th>
                          <th className="py-2 pr-4 font-normal">Test Acc</th>
                          <th className="py-2 pr-4 font-normal">Macro F1</th>
                          <th className="py-2 pr-4 font-normal">PSNR (dB)</th>
                          <th className="py-2 pr-4 font-normal">SSIM</th>
                          <th className="py-2 font-normal">Time</th>
                        </tr>
                      </thead>
                      <tbody>
                        {maskRows.map((row) => (
                          <tr key={row.mask_type} className="border-b border-[#252F3D]/60">
                            <td className="py-2.5 pr-4 text-[#F4F3EF]">{row.mask_type}</td>
                            <td className="py-2.5 pr-4 text-[#929CAB]">{row.actual_sparsity.toFixed(3)}</td>
                            <td className="py-2.5 pr-4 text-[#C8A96B] font-medium">{(row.test_accuracy * 100).toFixed(1)}%</td>
                            <td className="py-2.5 pr-4 text-[#F4F3EF]">{(row.f1_macro * 100).toFixed(1)}%</td>
                            <td className="py-2.5 pr-4 text-[#F4F3EF]">{row.psnr_db.toFixed(2)}</td>
                            <td className="py-2.5 pr-4 text-[#F4F3EF]">{row.ssim.toFixed(3)}</td>
                            <td className="py-2.5 text-[#929CAB]">{row.duration_ms} ms</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </section>
              )}

              {/* Noise Sweep */}
              {noiseSweep && (
                <section className="p-5 border border-[#252F3D] cd-glass space-y-3">
                  <h3 className="text-sm font-semibold text-[#F4F3EF]">Noise Robustness Sweep</h3>
                  <table className="w-full text-xs text-left border-collapse font-mono tabular-nums">
                    <thead>
                      <tr className="border-b border-[#252F3D] text-[#929CAB]">
                        <th className="py-2 pr-4 font-normal">Read Noise σ</th>
                        <th className="py-2 pr-4 font-normal">Train Acc</th>
                        <th className="py-2 pr-4 font-normal">Test Acc</th>
                        <th className="py-2 pr-4 font-normal">Macro F1</th>
                        <th className="py-2 font-normal">Signal vs 10% Chance</th>
                      </tr>
                    </thead>
                    <tbody>
                      {noiseSweep.map((row) => (
                        <tr key={row.noise_std} className="border-b border-[#252F3D]/60">
                          <td className="py-2.5 pr-4 text-[#F4F3EF]">{row.noise_std.toFixed(3)}</td>
                          <td className="py-2.5 pr-4 text-[#929CAB]">{(row.train_acc * 100).toFixed(1)}%</td>
                          <td className="py-2.5 pr-4 text-[#C8A96B] font-medium">{(row.test_acc * 100).toFixed(1)}%</td>
                          <td className="py-2.5 pr-4 text-[#F4F3EF]">{row.f1_macro !== undefined ? `${(row.f1_macro * 100).toFixed(1)}%` : "—"}</td>
                          <td className="py-2.5">
                            <div className="w-48 h-2 bg-[#101827] relative">
                              <div className="h-full bg-[#C8A96B]" style={{ width: `${Math.min(100, row.test_acc * 100)}%` }} />
                              <div className="absolute top-0 bottom-0 w-px bg-amber-400" style={{ left: "10%" }} />
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </section>
              )}

              {/* Verification Suite */}
              {testReport && (
                <section className="p-5 border border-[#252F3D] cd-glass space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-semibold text-[#F4F3EF]">Verification Suite ({testReport.results.length} Tests)</h3>
                    <span className={`text-xs font-mono ${testReport.all_passed ? "text-emerald-400" : "text-amber-400"}`}>
                      {testReport.all_passed ? "● All passed" : "▲ Failures found"}
                    </span>
                  </div>
                  <div className="divide-y divide-[#252F3D]/70 border border-[#252F3D] bg-[#030509]">
                    {testReport.results.map((r) => (
                      <div key={r.name} className="px-3.5 py-2 flex flex-wrap items-center justify-between gap-2 text-xs font-mono">
                        <span className="text-[#F4F3EF]">{r.name}</span>
                        <div className="flex items-center gap-4">
                          <span className="text-[#929CAB]">{r.detail}</span>
                          <span className={r.passed ? "text-emerald-400" : "text-amber-400"}>{r.passed ? "PASS" : "FAIL"}</span>
                        </div>
                      </div>
                    ))}
                  </div>
                </section>
              )}

              {/* Recorded History & Export */}
              <section className="p-5 border border-[#252F3D] cd-glass space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <h3 className="text-sm font-semibold text-[#F4F3EF]">Experiment History ({history.length})</h3>
                  <div className="flex gap-2">
                    <button type="button" disabled={!history.length} onClick={() => exportHistory("json")} className="px-3 py-1.5 text-xs border border-[#2E3A4D] bg-[#030509] text-[#F4F3EF] disabled:opacity-40">
                      Export JSON
                    </button>
                    <button type="button" disabled={!history.length} onClick={() => exportHistory("csv")} className="px-3 py-1.5 text-xs border border-[#2E3A4D] bg-[#030509] text-[#F4F3EF] disabled:opacity-40">
                      Export CSV
                    </button>
                    <button type="button" disabled={!history.length} onClick={() => { persistHistory([]); void refreshIntelligence([]); }} className="px-3 py-1.5 text-xs border border-[#2E3A4D] bg-[#030509] text-[#929CAB] hover:text-amber-300 disabled:opacity-40">
                      Clear
                    </button>
                  </div>
                </div>
                {history.length === 0 ? (
                  <p className="text-xs text-[#929CAB]">No experiments recorded yet. Run an experiment to populate your reproducible log.</p>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-xs text-left border-collapse font-mono tabular-nums">
                      <thead>
                        <tr className="border-b border-[#252F3D] text-[#929CAB]">
                          <th className="py-2 pr-3 font-normal">ID</th>
                          <th className="py-2 pr-3 font-normal">Dataset</th>
                          <th className="py-2 pr-3 font-normal">Propagation</th>
                          <th className="py-2 pr-3 font-normal">Model</th>
                          <th className="py-2 pr-3 font-normal">Mask</th>
                          <th className="py-2 pr-3 font-normal">σ</th>
                          <th className="py-2 pr-3 font-normal">Test Acc</th>
                          <th className="py-2 font-normal">F1</th>
                        </tr>
                      </thead>
                      <tbody>
                        {history.map((h, i) => (
                          <tr key={h.id ?? i} className="border-b border-[#252F3D]/60">
                            <td className="py-2 pr-3 text-[#D9E0E8]">{h.id ?? `RUN-${i + 1}`}</td>
                            <td className="py-2 pr-3 text-[#929CAB]">{h.dataset ?? "synthetic_digits"}</td>
                            <td className="py-2 pr-3 text-[#929CAB]">{h.propagation_mode ?? "dense"}</td>
                            <td className="py-2 pr-3 text-[#929CAB]">{h.model_type ?? "logistic_regression"}</td>
                            <td className="py-2 pr-3 text-[#D9E0E8]">{h.mask_type}</td>
                            <td className="py-2 pr-3 text-[#929CAB]">{(h.read_noise_std ?? 0.015).toFixed(3)}</td>
                            <td className="py-2 pr-3 text-[#C8A96B]">{(h.test_accuracy * 100).toFixed(1)}%</td>
                            <td className="py-2 text-[#F4F3EF]">{h.f1_macro !== undefined ? `${(h.f1_macro * 100).toFixed(1)}%` : "—"}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </section>

              <ReportsPanel
                runs={history}
                tests={testReport?.results ?? []}
                maskRows={maskRows ?? []}
                sharedConfig={{
                  dataset,
                  propagation_mode: propagationMode,
                  model_type: modelType,
                  mask_type: maskType,
                  sparsity,
                  seed,
                }}
              />
            </div>
          )}

          {/* HARDWARE TAB */}
          {tab === "hardware" && (
            <div className="space-y-4">
              {hardwareMaskOverride && (
                <div className="px-4 py-2.5 border border-[#C8A96B]/40 bg-[#C8A96B]/10 flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="text-[#F4F3EF] font-mono">
                    Loaded saved/optimized mask: {hardwareMaskOverride.label} (s={hardwareMaskOverride.sparsity.toFixed(2)})
                  </span>
                  <button
                    type="button"
                    onClick={() => setHardwareMaskOverride(null)}
                    className="text-[#D9E0E8] hover:text-[#F4F3EF] underline"
                  >
                    Reset to simulation mask
                  </button>
                </div>
              )}
              <AndroidMaskExporter
                mask={hardwareMaskOverride ? hardwareMaskOverride.mask : activeMask}
                sparsity={hardwareMaskOverride ? hardwareMaskOverride.sparsity : activeMaskSparsity}
                maskType={hardwareMaskOverride ? hardwareMaskOverride.label : activeSummary?.mask_type ?? maskType}
                buildGuide={buildGuide}
              />
            </div>
          )}
        </main>
      </div>
      )}

      {tab !== "dynasty" && (
        <footer className="border-t border-[#252F3D]/80 mt-10">
          <div className="max-w-[1440px] mx-auto px-6 py-6 flex flex-wrap items-center justify-between gap-4 text-xs text-[#929CAB]">
            <button
              type="button"
              onClick={() => setTab("dynasty")}
              className="cd-heading text-base tracking-[0.18em] text-[#D9E0E8] hover:text-[#C8A96B] transition-colors"
            >
              CLOUD DYNASTY
            </button>
            <span>Beyond Boundaries, Beyond Time · Aperture Optical AI</span>
          </div>
        </footer>
      )}
    </div>
  );
}
