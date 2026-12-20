import { useEffect, useState } from "react";
import { MatrixCanvas } from "./components/MatrixCanvas";

interface ExperimentSummary {
  project: string;
  mode: string;
  n_samples: number;
  epochs: number;
  mask_type: string;
  mask_sparsity: number;
  train_accuracy: number;
  test_accuracy: number;
  measurement_dim: number;
  status: string;
}

interface SamplePreview {
  original: number[];
  measurement: number[];
  label: number;
  predicted: number;
}

interface ExperimentRunResult {
  summary: ExperimentSummary;
  history: number[];
  mask: number[];
  samples: SamplePreview[];
  confusion: number[][];
  duration_ms: number;
}

interface EncodeResult {
  label: number;
  mask_sparsity: number;
  measurement_energy: number;
  original: number[];
  mask: number[];
  clean_measurement: number[];
  noisy_measurement: number[];
}

interface NoiseSweepPoint {
  noise_std: number;
  train_acc: number;
  test_acc: number;
}

interface TestCaseResult {
  name: string;
  passed: boolean;
  detail: string;
}

type Tab = "experiment" | "encoder" | "tests" | "guide";

export function App() {
  const [tab, setTab] = useState<Tab>("experiment");

  // Shared encoder parameters
  const [nSamples, setNSamples] = useState(600);
  const [epochs, setEpochs] = useState(50);
  const [seed, setSeed] = useState(42);
  const [maskType, setMaskType] = useState<"random_binary" | "random_gaussian" | "learned">(
    "random_binary"
  );
  const [sparsity, setSparsity] = useState(0.45);
  const [readNoiseStd, setReadNoiseStd] = useState(0.015);
  const [darkCurrent, setDarkCurrent] = useState(0.005);
  const [quantumEfficiency, setQuantumEfficiency] = useState(0.6);

  // Data states
  const [baselineSummary, setBaselineSummary] = useState<ExperimentSummary | null>(null);
  const [runResult, setRunResult] = useState<ExperimentRunResult | null>(null);
  const [runningExp, setRunningExp] = useState(false);

  const [noiseSweep, setNoiseSweep] = useState<NoiseSweepPoint[] | null>(null);
  const [runningSweep, setRunningSweep] = useState(false);

  const [selectedDigit, setSelectedDigit] = useState(0);
  const [encodeResult, setEncodeResult] = useState<EncodeResult | null>(null);
  const [encoding, setEncoding] = useState(false);

  const [testReport, setTestReport] = useState<{
    all_passed: boolean;
    results: TestCaseResult[];
  } | null>(null);
  const [runningTests, setRunningTests] = useState(false);

  const [buildGuide, setBuildGuide] = useState<string>("");
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/summary")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data) setBaselineSummary(data);
      })
      .catch(() => {});

    fetch("/api/docs/build-guide")
      .then((r) => (r.ok ? r.json() : null))
      .then((data) => {
        if (data?.content) setBuildGuide(data.content);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (tab === "encoder" && !encodeResult) {
      void handleEncode(selectedDigit);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [tab]);

  async function handleRunExperiment() {
    setError(null);
    setRunningExp(true);
    try {
      const res = await fetch("/api/experiment", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          n_samples: nSamples,
          epochs,
          seed,
          mask_type: maskType,
          sparsity,
          read_noise_std: readNoiseStd,
          dark_current: darkCurrent,
          quantum_efficiency: quantumEfficiency,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to run experiment");
      setRunResult(data);
      setBaselineSummary(data.summary);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningExp(false);
    }
  }

  async function handleNoiseSweep() {
    setError(null);
    setRunningSweep(true);
    try {
      const res = await fetch("/api/noise-sweep", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ n_samples: Math.min(nSamples, 400), epochs: Math.min(epochs, 40) }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to run noise sweep");
      setNoiseSweep(data.results);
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
        body: JSON.stringify({
          label: digit,
          seed,
          mask_type: maskType,
          sparsity,
          read_noise_std: readNoiseStd,
          dark_current: darkCurrent,
          quantum_efficiency: quantumEfficiency,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to encode digit");
      setEncodeResult(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setEncoding(false);
    }
  }

  async function handleRunTests() {
    setError(null);
    setRunningTests(true);
    try {
      const res = await fetch("/api/tests", { method: "POST" });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Failed to run tests");
      setTestReport(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setRunningTests(false);
    }
  }

  const activeSummary = runResult?.summary ?? baselineSummary;

  const renderLossChart = (history: number[]) => {
    if (!history.length) return null;
    const w = 520;
    const h = 150;
    const pad = 24;
    const maxLoss = Math.max(...history, 0.1);
    const minLoss = Math.min(...history, 0);
    const span = maxLoss - minLoss > 1e-6 ? maxLoss - minLoss : 1;

    const points = history
      .map((val, idx) => {
        const x = pad + (idx / Math.max(1, history.length - 1)) * (w - pad * 2);
        const y = h - pad - ((val - minLoss) / span) * (h - pad * 2);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(" ");

    return (
      <svg viewBox={`0 0 ${w} ${h}`} className="w-full h-40 bg-slate-950 rounded border border-slate-800">
        <line x1={pad} y1={pad} x2={pad} y2={h - pad} stroke="#334155" strokeWidth="1" />
        <line x1={pad} y1={h - pad} x2={w - pad} y2={h - pad} stroke="#334155" strokeWidth="1" />
        <polyline fill="none" stroke="#22d3ee" strokeWidth="2" points={points} />
        <text x={pad + 6} y={pad + 10} fill="#94a3b8" fontSize="10">
          {maxLoss.toFixed(2)}
        </text>
        <text x={pad + 6} y={h - pad - 4} fill="#94a3b8" fontSize="10">
          {minLoss.toFixed(2)}
        </text>
        <text x={w - pad - 56} y={h - 6} fill="#94a3b8" fontSize="10">
          Epoch {history.length}
        </text>
      </svg>
    );
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100">
      <header className="border-b border-slate-800 bg-slate-900/70">
        <div className="max-w-6xl mx-auto px-4 py-4 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-xl font-semibold tracking-tight text-white">
              Aperture — Camera Sensor as AI Compute Substrate
            </h1>
            <p className="text-xs text-slate-400 mt-0.5">
              Cloud Dynasty Research Prototype · Lensless Coded-Aperture Optical Encoder Simulation
            </p>
          </div>
          <nav className="flex flex-wrap gap-1.5" aria-label="Primary">
            {(
              [
                ["experiment", "Experiment"],
                ["encoder", "Optical Forward Pass"],
                ["tests", "Verification Tests"],
                ["guide", "Physical Build Guide"],
              ] as [Tab, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setTab(key)}
                className={`px-3 py-1.5 text-sm rounded border transition ${
                  tab === key
                    ? "bg-cyan-500/20 border-cyan-400/60 text-cyan-200"
                    : "bg-slate-900 border-slate-700 text-slate-300 hover:border-slate-500"
                }`}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>

      <main className="max-w-6xl mx-auto px-4 py-6 space-y-6">
        {error && (
          <div className="p-3 rounded border border-red-500/50 bg-red-950/50 text-red-200 text-sm">
            {error}
          </div>
        )}

        {/* Summary Metrics */}
        {activeSummary && (
          <section className="grid grid-cols-2 md:grid-cols-5 gap-3">
            <div className="p-3 rounded border border-slate-800 bg-slate-900/60">
              <div className="text-xs text-slate-400">Status</div>
              <div
                className={`text-lg font-semibold mt-0.5 ${
                  activeSummary.status === "VERIFIED" ? "text-emerald-400" : "text-amber-400"
                }`}
              >
                {activeSummary.status}
              </div>
            </div>
            <div className="p-3 rounded border border-slate-800 bg-slate-900/60">
              <div className="text-xs text-slate-400">Train Accuracy</div>
              <div className="text-lg font-semibold mt-0.5 text-white">
                {(activeSummary.train_accuracy * 100).toFixed(1)}%
              </div>
            </div>
            <div className="p-3 rounded border border-slate-800 bg-slate-900/60">
              <div className="text-xs text-slate-400">Test Accuracy (chance 10%)</div>
              <div className="text-lg font-semibold mt-0.5 text-cyan-300">
                {(activeSummary.test_accuracy * 100).toFixed(1)}%
              </div>
            </div>
            <div className="p-3 rounded border border-slate-800 bg-slate-900/60">
              <div className="text-xs text-slate-400">Mask Sparsity</div>
              <div className="text-lg font-semibold mt-0.5 text-white">
                {activeSummary.mask_sparsity.toFixed(3)}
              </div>
            </div>
            <div className="p-3 rounded border border-slate-800 bg-slate-900/60">
              <div className="text-xs text-slate-400">Measurement Dim</div>
              <div className="text-lg font-semibold mt-0.5 text-white">
                {activeSummary.measurement_dim}
              </div>
            </div>
          </section>
        )}

        {/* Experiment Tab */}
        {tab === "experiment" && (
          <div className="space-y-6">
            <section className="p-4 rounded border border-slate-800 bg-slate-900/60 space-y-4">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <h2 className="text-base font-medium text-white">
                  Simulation Parameters (src/experiment.py)
                </h2>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={runningExp}
                    onClick={() => void handleRunExperiment()}
                    className="px-4 py-1.5 rounded bg-cyan-500 text-slate-950 font-medium text-sm hover:bg-cyan-400 disabled:opacity-50"
                  >
                    {runningExp ? "Running..." : "Run Baseline Experiment"}
                  </button>
                  <button
                    type="button"
                    disabled={runningSweep}
                    onClick={() => void handleNoiseSweep()}
                    className="px-4 py-1.5 rounded border border-slate-600 bg-slate-800 text-slate-100 text-sm hover:bg-slate-700 disabled:opacity-50"
                  >
                    {runningSweep ? "Sweeping..." : "Run Noise Sweep"}
                  </button>
                </div>
              </div>

              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 text-sm">
                <label className="space-y-1 block">
                  <span className="text-slate-400 text-xs">Mask Type</span>
                  <select
                    value={maskType}
                    onChange={(e) =>
                      setMaskType(
                        e.target.value as "random_binary" | "random_gaussian" | "learned"
                      )
                    }
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-100"
                  >
                    <option value="random_binary">random_binary</option>
                    <option value="random_gaussian">random_gaussian</option>
                    <option value="learned">learned</option>
                  </select>
                </label>

                <label className="space-y-1 block">
                  <span className="text-slate-400 text-xs">Samples ({nSamples})</span>
                  <input
                    type="number"
                    min={100}
                    max={1000}
                    step={50}
                    value={nSamples}
                    onChange={(e) => setNSamples(Number(e.target.value))}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-100"
                  />
                </label>

                <label className="space-y-1 block">
                  <span className="text-slate-400 text-xs">Epochs ({epochs})</span>
                  <input
                    type="number"
                    min={10}
                    max={120}
                    step={10}
                    value={epochs}
                    onChange={(e) => setEpochs(Number(e.target.value))}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-100"
                  />
                </label>

                <label className="space-y-1 block">
                  <span className="text-slate-400 text-xs">Seed</span>
                  <input
                    type="number"
                    value={seed}
                    onChange={(e) => setSeed(Number(e.target.value))}
                    className="w-full rounded border border-slate-700 bg-slate-950 px-2 py-1.5 text-slate-100"
                  />
                </label>

                <label className="space-y-1 block">
                  <span className="text-slate-400 text-xs">Mask Sparsity ({sparsity.toFixed(2)})</span>
                  <input
                    type="range"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={sparsity}
                    onChange={(e) => setSparsity(Number(e.target.value))}
                    className="w-full"
                  />
                </label>

                <label className="space-y-1 block">
                  <span className="text-slate-400 text-xs">
                    Read Noise σ ({readNoiseStd.toFixed(3)})
                  </span>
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

                <label className="space-y-1 block">
                  <span className="text-slate-400 text-xs">
                    Dark Current ({darkCurrent.toFixed(3)})
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={0.05}
                    step={0.005}
                    value={darkCurrent}
                    onChange={(e) => setDarkCurrent(Number(e.target.value))}
                    className="w-full"
                  />
                </label>

                <label className="space-y-1 block">
                  <span className="text-slate-400 text-xs">
                    Quantum Efficiency ({quantumEfficiency.toFixed(2)})
                  </span>
                  <input
                    type="range"
                    min={0.1}
                    max={1.0}
                    step={0.05}
                    value={quantumEfficiency}
                    onChange={(e) => setQuantumEfficiency(Number(e.target.value))}
                    className="w-full"
                  />
                </label>
              </div>
            </section>

            {runResult && (
              <div className="grid md:grid-cols-3 gap-4">
                <section className="md:col-span-2 p-4 rounded border border-slate-800 bg-slate-900/60 space-y-3">
                  <div className="flex items-center justify-between">
                    <h3 className="text-sm font-medium text-white">Training Loss (Cross-Entropy)</h3>
                    <span className="text-xs text-slate-400">
                      Completed in {runResult.duration_ms} ms
                    </span>
                  </div>
                  {renderLossChart(runResult.history)}
                </section>

                <section className="p-4 rounded border border-slate-800 bg-slate-900/60 flex flex-col items-center justify-between gap-2">
                  <h3 className="text-sm font-medium text-white self-start">
                    Coded Aperture Mask (28×28)
                  </h3>
                  <MatrixCanvas
                    data={runResult.mask}
                    width={140}
                    height={140}
                    colormap="amber"
                    label="Coded aperture mask"
                  />
                  <div className="text-xs text-slate-400">
                    {runResult.summary.mask_type} · sparsity{" "}
                    {runResult.summary.mask_sparsity.toFixed(3)}
                  </div>
                </section>
              </div>
            )}

            {runResult && (
              <section className="p-4 rounded border border-slate-800 bg-slate-900/60 space-y-3">
                <h3 className="text-sm font-medium text-white">
                  Test Set Samples: Input Digit vs Optical Sensor Measurement
                </h3>
                <div className="grid grid-cols-2 md:grid-cols-3 gap-4">
                  {runResult.samples.map((s, idx) => (
                    <div
                      key={idx}
                      className="p-3 rounded border border-slate-800 bg-slate-950/70 space-y-2"
                    >
                      <div className="flex items-center justify-between text-xs">
                        <span className="text-slate-300">True: {s.label}</span>
                        <span
                          className={
                            s.label === s.predicted ? "text-emerald-400" : "text-amber-400"
                          }
                        >
                          Pred: {s.predicted}
                        </span>
                      </div>
                      <div className="flex items-center justify-center gap-2">
                        <MatrixCanvas
                          data={s.original}
                          width={84}
                          height={84}
                          colormap="grayscale"
                          label={`Input digit ${s.label}`}
                        />
                        <span className="text-slate-500 text-xs">→</span>
                        <MatrixCanvas
                          data={s.measurement}
                          width={84}
                          height={84}
                          colormap="cyan"
                          label={`Sensor measurement ${s.label}`}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            )}

            {noiseSweep && (
              <section className="p-4 rounded border border-slate-800 bg-slate-900/60 space-y-3">
                <h3 className="text-sm font-medium text-white">
                  Noise Robustness Sweep (run_noise_sweep)
                </h3>
                <div className="overflow-x-auto">
                  <table className="w-full text-sm text-left border-collapse">
                    <thead>
                      <tr className="border-b border-slate-700 text-slate-400 text-xs">
                        <th className="py-2 pr-4">Read Noise σ</th>
                        <th className="py-2 pr-4">Train Accuracy</th>
                        <th className="py-2 pr-4">Test Accuracy</th>
                        <th className="py-2">Signal vs 10% Chance</th>
                      </tr>
                    </thead>
                    <tbody>
                      {noiseSweep.map((row) => (
                        <tr key={row.noise_std} className="border-b border-slate-800/80">
                          <td className="py-2 pr-4 font-mono">{row.noise_std.toFixed(3)}</td>
                          <td className="py-2 pr-4">{(row.train_acc * 100).toFixed(1)}%</td>
                          <td className="py-2 pr-4 text-cyan-300 font-medium">
                            {(row.test_acc * 100).toFixed(1)}%
                          </td>
                          <td className="py-2">
                            <div className="w-48 h-2 bg-slate-800 rounded overflow-hidden">
                              <div
                                className="h-full bg-cyan-400"
                                style={{ width: `${Math.min(100, row.test_acc * 100)}%` }}
                              />
                            </div>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </section>
            )}

            {activeSummary && (
              <section className="p-4 rounded border border-slate-800 bg-slate-900/60 space-y-2">
                <h3 className="text-sm font-medium text-white">
                  Experiment Summary JSON (demo/experiment_summary.json)
                </h3>
                <pre className="text-xs font-mono bg-slate-950 p-3 rounded border border-slate-800 overflow-x-auto text-slate-300">
                  {JSON.stringify(activeSummary, null, 2)}
                </pre>
              </section>
            )}
          </div>
        )}

        {/* Optical Forward Pass Tab */}
        {tab === "encoder" && (
          <section className="p-4 rounded border border-slate-800 bg-slate-900/60 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="text-base font-medium text-white">
                Single-Sample Optical Forward Pass: y = A x + n
              </h2>
              <div className="flex flex-wrap items-center gap-1.5">
                {Array.from({ length: 10 }, (_, d) => (
                  <button
                    key={d}
                    type="button"
                    onClick={() => {
                      setSelectedDigit(d);
                      void handleEncode(d);
                    }}
                    className={`w-8 h-8 rounded text-sm border ${
                      selectedDigit === d
                        ? "bg-cyan-500 text-slate-950 border-cyan-400 font-semibold"
                        : "bg-slate-950 border-slate-700 text-slate-300 hover:border-slate-500"
                    }`}
                  >
                    {d}
                  </button>
                ))}
                <button
                  type="button"
                  disabled={encoding}
                  onClick={() => void handleEncode(selectedDigit)}
                  className="ml-2 px-3 py-1.5 rounded bg-slate-800 border border-slate-600 text-xs text-slate-100 hover:bg-slate-700 disabled:opacity-50"
                >
                  {encoding ? "Encoding..." : "Re-encode"}
                </button>
              </div>
            </div>

            {encodeResult && (
              <div className="grid grid-cols-2 md:grid-cols-4 gap-4 pt-2">
                <div className="flex flex-col items-center gap-2 p-3 rounded border border-slate-800 bg-slate-950">
                  <span className="text-xs text-slate-400">Object Plane x (Digit {encodeResult.label})</span>
                  <MatrixCanvas data={encodeResult.original} width={140} height={140} colormap="grayscale" />
                </div>
                <div className="flex flex-col items-center gap-2 p-3 rounded border border-slate-800 bg-slate-950">
                  <span className="text-xs text-slate-400">
                    Coded Aperture Mask ({encodeResult.mask_sparsity.toFixed(2)})
                  </span>
                  <MatrixCanvas data={encodeResult.mask} width={140} height={140} colormap="amber" />
                </div>
                <div className="flex flex-col items-center gap-2 p-3 rounded border border-slate-800 bg-slate-950">
                  <span className="text-xs text-slate-400">Clean Multiplexed (A x)</span>
                  <MatrixCanvas data={encodeResult.clean_measurement} width={140} height={140} colormap="signed" />
                </div>
                <div className="flex flex-col items-center gap-2 p-3 rounded border border-slate-800 bg-slate-950">
                  <span className="text-xs text-slate-400">
                    Noisy Sensor Output (Σ={encodeResult.measurement_energy.toFixed(1)})
                  </span>
                  <MatrixCanvas data={encodeResult.noisy_measurement} width={140} height={140} colormap="cyan" />
                </div>
              </div>
            )}
          </section>
        )}

        {/* Verification Tests Tab */}
        {tab === "tests" && (
          <section className="p-4 rounded border border-slate-800 bg-slate-900/60 space-y-4">
            <div className="flex items-center justify-between">
              <div>
                <h2 className="text-base font-medium text-white">
                  Optical Encoder Verification Suite (tests/test_optical_encoder.py)
                </h2>
                <p className="text-xs text-slate-400 mt-0.5">
                  Runs all 7 unit and integration checks ported to TypeScript.
                </p>
              </div>
              <button
                type="button"
                disabled={runningTests}
                onClick={() => void handleRunTests()}
                className="px-4 py-1.5 rounded bg-cyan-500 text-slate-950 font-medium text-sm hover:bg-cyan-400 disabled:opacity-50"
              >
                {runningTests ? "Running Tests..." : "Run All Tests"}
              </button>
            </div>

            {testReport && (
              <div className="space-y-2">
                <div
                  className={`p-2.5 rounded border text-sm font-medium ${
                    testReport.all_passed
                      ? "border-emerald-500/40 bg-emerald-950/40 text-emerald-300"
                      : "border-red-500/40 bg-red-950/40 text-red-300"
                  }`}
                >
                  {testReport.all_passed ? "All tests passed." : "Some tests failed."}
                </div>
                <div className="divide-y divide-slate-800 border border-slate-800 rounded bg-slate-950">
                  {testReport.results.map((r) => (
                    <div key={r.name} className="p-3 flex flex-wrap items-center justify-between gap-2 text-sm">
                      <span className="font-mono text-slate-200">{r.name}</span>
                      <div className="flex items-center gap-3">
                        <span className="text-xs text-slate-400">{r.detail}</span>
                        <span
                          className={`text-xs font-semibold px-2 py-0.5 rounded ${
                            r.passed
                              ? "bg-emerald-500/20 text-emerald-300"
                              : "bg-red-500/20 text-red-300"
                          }`}
                        >
                          {r.passed ? "PASS" : "FAIL"}
                        </span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </section>
        )}

        {/* Physical Build Guide Tab */}
        {tab === "guide" && (
          <section className="p-4 rounded border border-slate-800 bg-slate-900/60 space-y-3">
            <h2 className="text-base font-medium text-white">
              Physical Build Guide (docs/PHYSICAL_BUILD_GUIDE.md)
            </h2>
            <pre className="whitespace-pre-wrap text-sm font-sans leading-relaxed text-slate-300 bg-slate-950 p-4 rounded border border-slate-800">
              {buildGuide || "Loading guide..."}
            </pre>
          </section>
        )}
      </main>
    </div>
  );
}
