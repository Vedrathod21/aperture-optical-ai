import { useEffect, useState } from "react";

interface ScenarioResult {
  id: string;
  label: string;
  description: string;
  conditions: {
    read_noise_std: number;
    temperature_c: number;
    prnu_std: number;
    bit_depth: number;
    enable_quantization: boolean;
    exposure: number;
  };
  train_accuracy: number;
  test_accuracy: number;
  f1_macro: number;
  psnr_db: number;
  ssim: number;
  duration_ms: number;
  mitigation: string;
}

interface ReportsPanelProps {
  runs: unknown[];
  tests?: unknown[];
  maskRows?: unknown[];
  sharedConfig: {
    dataset: string;
    propagation_mode: string;
    model_type: string;
    mask_type: string;
    sparsity: number;
    seed: number;
  };
}

export function ReportsPanel({
  runs,
  tests = [],
  maskRows = [],
  sharedConfig,
}: ReportsPanelProps) {
  const [scenarios, setScenarios] = useState<ScenarioResult[] | null>(null);
  const [deltaPp, setDeltaPp] = useState<number | null>(null);
  const [runningScenarios, setRunningScenarios] = useState(false);
  const [exporting, setExporting] = useState<"docx" | "pdf" | null>(null);
  const [archDoc, setArchDoc] = useState("");
  const [err, setErr] = useState<string | null>(null);

  useEffect(() => {
    fetch("/api/docs/architecture")
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.content) setArchDoc(d.content);
      })
      .catch(() => {});
  }, []);

  async function handleRunScenarios() {
    setErr(null);
    setRunningScenarios(true);
    try {
      const res = await fetch("/api/scenarios", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(sharedConfig),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.error || "Scenario run failed");
      setScenarios(data.scenarios);
      setDeltaPp(data.delta_best_to_worst_pp);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setRunningScenarios(false);
    }
  }

  async function handleDownload(format: "docx" | "pdf") {
    setErr(null);
    setExporting(format);
    try {
      const res = await fetch(`/api/reports/${format}`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          runs,
          tests,
          scenarios: scenarios ?? [],
          maskRows,
        }),
      });
      if (!res.ok) {
        const d = await res.json().catch(() => ({}));
        throw new Error(d.error || `Failed to generate ${format.toUpperCase()}`);
      }
      const blob = await res.blob();
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `Aperture_Master_Report.${format}`;
      a.click();
      URL.revokeObjectURL(url);
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setExporting(null);
    }
  }

  return (
    <div className="space-y-6">
      {err && (
        <div className="p-3 border border-amber-500/50 bg-amber-950/30 text-amber-200 text-xs">
          {err}
        </div>
      )}

      {/* Real Binary DOCX & PDF Report Export */}
      <section className="p-5 border border-[#252F3D] cd-glass flex flex-wrap items-center justify-between gap-4">
        <div className="space-y-1 max-w-2xl">
          <h3 className="text-sm font-semibold text-[#F4F3EF]">
            Master Project Reports (Real DOCX & PDF)
          </h3>
          <p className="text-xs text-[#929CAB]">
            Packages your live recorded experiments ({runs.length}), verification tests ({tests.length}), mask benchmarks ({maskRows.length}), and stress scenarios ({scenarios?.length ?? 0}) into downloadable Word and PDF reports.
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          <button
            type="button"
            disabled={exporting !== null}
            onClick={() => void handleDownload("docx")}
            className="px-4 py-2 text-xs font-medium cd-btn-metallic disabled:opacity-50 whitespace-nowrap"
          >
            {exporting === "docx" ? "Building DOCX..." : "Download DOCX"}
          </button>
          <button
            type="button"
            disabled={exporting !== null}
            onClick={() => void handleDownload("pdf")}
            className="px-4 py-2 text-xs border border-[#3C4A5E] bg-[#030509] text-[#F4F3EF] hover:border-[#D9E0E8] disabled:opacity-50 whitespace-nowrap"
          >
            {exporting === "pdf" ? "Building PDF..." : "Download PDF"}
          </button>
        </div>
      </section>

      {/* Executable Scenario Stress Analysis */}
      <section className="p-5 border border-[#252F3D] cd-glass space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-sm font-semibold text-[#F4F3EF]">
              What-If Scenario Stress Suite (Best / Expected / Worst Case)
            </h3>
            <p className="text-xs text-[#929CAB] mt-0.5">
              Executes three live simulations across cooled lab CMOS, typical 32°C mobile sensor, and stressed 55°C low-light 6-bit capture.
            </p>
          </div>
          <button
            type="button"
            disabled={runningScenarios}
            onClick={() => void handleRunScenarios()}
            className="px-3.5 py-2 text-xs border border-[#2E3A4D] bg-[#030509] text-[#F4F3EF] hover:border-[#AAB7C8] disabled:opacity-50 whitespace-nowrap"
          >
            {runningScenarios ? "Running Scenarios..." : "Run Stress Scenarios"}
          </button>
        </div>

        {scenarios && (
          <div className="space-y-3">
            {deltaPp !== null && (
              <div className="text-xs font-mono text-[#929CAB] tabular-nums">
                Best-to-Worst accuracy drop:{" "}
                <span className="text-amber-400 font-semibold">
                  {deltaPp >= 0 ? "-" : "+"}{Math.abs(deltaPp).toFixed(1)} pp
                </span>
              </div>
            )}
            <div className="grid md:grid-cols-3 gap-4">
              {scenarios.map((s) => (
                <div key={s.id} className="p-4 border border-[#252F3D] bg-[#030509] space-y-2.5">
                  <div className="text-sm font-semibold text-[#F4F3EF]">{s.label}</div>
                  <p className="text-xs text-[#929CAB] leading-relaxed">{s.description}</p>
                  <div className="grid grid-cols-2 gap-2 pt-2 border-t border-[#252F3D] font-mono text-xs tabular-nums">
                    <div>
                      <span className="text-[#7A8698] block">Test Acc</span>
                      <span className="text-[#C8A96B] font-semibold">{(s.test_accuracy * 100).toFixed(1)}%</span>
                    </div>
                    <div>
                      <span className="text-[#7A8698] block">Macro F1</span>
                      <span className="text-[#F4F3EF]">{(s.f1_macro * 100).toFixed(1)}%</span>
                    </div>
                    <div>
                      <span className="text-[#7A8698] block">PSNR</span>
                      <span className="text-[#F4F3EF]">{s.psnr_db.toFixed(2)} dB</span>
                    </div>
                    <div>
                      <span className="text-[#7A8698] block">SSIM</span>
                      <span className="text-[#F4F3EF]">{s.ssim.toFixed(3)}</span>
                    </div>
                  </div>
                  <p className="text-[11px] text-[#929CAB] pt-2 border-t border-[#252F3D]">
                    Mitigation: {s.mitigation}
                  </p>
                </div>
              ))}
            </div>
          </div>
        )}
      </section>

      {/* System & Knowledge Graph Diagram */}
      <section className="p-5 border border-[#252F3D] cd-glass space-y-3">
        <h3 className="text-sm font-semibold text-[#F4F3EF]">
          Cloud Dynasty Architecture & Knowledge Graph
        </h3>
        <div className="overflow-x-auto bg-[#030509] border border-[#252F3D] p-4">
          <svg viewBox="0 0 820 210" className="w-full min-w-[680px] h-52 font-mono">
            {/* Edges */}
            <g stroke="#2E3A4D" strokeWidth="1.2" fill="none">
              <line x1="150" y1="50" x2="210" y2="50" />
              <line x1="150" y1="105" x2="210" y2="105" />
              <line x1="150" y1="160" x2="210" y2="160" />
              <line x1="370" y1="50" x2="430" y2="75" />
              <line x1="370" y1="105" x2="430" y2="75" />
              <line x1="370" y1="105" x2="430" y2="140" />
              <line x1="370" y1="160" x2="430" y2="140" />
              <line x1="600" y1="75" x2="655" y2="55" />
              <line x1="600" y1="75" x2="655" y2="105" />
              <line x1="600" y1="140" x2="655" y2="155" />
            </g>

            {/* Layer 1: Optical & Sensor */}
            <rect x="10" y="28" width="140" height="42" fill="#080F1D" stroke="#C8A96B" />
            <text x="80" y="47" textAnchor="middle" fill="#E2E8F0" fontSize="10">Wave Optics FFT</text>
            <text x="80" y="61" textAnchor="middle" fill="#64748B" fontSize="9">server/fft2d.ts</text>

            <rect x="10" y="84" width="140" height="42" fill="#080F1D" stroke="#C8A96B" />
            <text x="80" y="103" textAnchor="middle" fill="#E2E8F0" fontSize="10">Optical Encoder</text>
            <text x="80" y="117" textAnchor="middle" fill="#64748B" fontSize="9">4 masks · CMOS physics</text>

            <rect x="10" y="140" width="140" height="42" fill="#080F1D" stroke="#F59E0B" />
            <text x="80" y="159" textAnchor="middle" fill="#E2E8F0" fontSize="10">Android Photomask</text>
            <text x="80" y="173" textAnchor="middle" fill="#64748B" fontSize="9">1:1 mm SVG export</text>

            {/* Layer 2: Compute & Recon */}
            <rect x="210" y="28" width="160" height="42" fill="#080F1D" stroke="#2E3A4D" />
            <text x="290" y="47" textAnchor="middle" fill="#E2E8F0" fontSize="10">AI Backend Models</text>
            <text x="290" y="61" textAnchor="middle" fill="#64748B" fontSize="9">LogReg · 2-Layer MLP</text>

            <rect x="210" y="84" width="160" height="42" fill="#080F1D" stroke="#2E3A4D" />
            <text x="290" y="103" textAnchor="middle" fill="#E2E8F0" fontSize="10">Reconstruction Lab</text>
            <text x="290" y="117" textAnchor="middle" fill="#64748B" fontSize="9">L2 CG · L1 ISTA · SSIM</text>

            <rect x="210" y="140" width="160" height="42" fill="#080F1D" stroke="#2E3A4D" />
            <text x="290" y="159" textAnchor="middle" fill="#E2E8F0" fontSize="10">Stress Scenarios</text>
            <text x="290" y="173" textAnchor="middle" fill="#64748B" fontSize="9">Best / Expected / Worst</text>

            {/* Layer 3: Validation */}
            <rect x="430" y="54" width="170" height="42" fill="#080F1D" stroke="#C8A96B" />
            <text x="515" y="73" textAnchor="middle" fill="#E2E8F0" fontSize="10">Experiment Intelligence</text>
            <text x="515" y="87" textAnchor="middle" fill="#64748B" fontSize="9">Deterministic audit</text>

            <rect x="430" y="120" width="170" height="42" fill="#080F1D" stroke="#10B981" />
            <text x="515" y="139" textAnchor="middle" fill="#E2E8F0" fontSize="10">Verification Suite</text>
            <text x="515" y="153" textAnchor="middle" fill="#64748B" fontSize="9">16 automated checks</text>

            {/* Layer 4: Deliverables */}
            <rect x="655" y="34" width="150" height="38" fill="#080F1D" stroke="#475569" />
            <text x="730" y="57" textAnchor="middle" fill="#E2E8F0" fontSize="10">DOCX Report</text>

            <rect x="655" y="86" width="150" height="38" fill="#080F1D" stroke="#475569" />
            <text x="730" y="109" textAnchor="middle" fill="#E2E8F0" fontSize="10">PDF Report</text>

            <rect x="655" y="138" width="150" height="38" fill="#080F1D" stroke="#475569" />
            <text x="730" y="161" textAnchor="middle" fill="#E2E8F0" fontSize="10">JSON / CSV Logs</text>
          </svg>
        </div>
      </section>

      {/* Architecture & Independent Audit Markdown */}
      {archDoc && (
        <section className="p-5 border border-[#252F3D] cd-glass space-y-3">
          <h3 className="text-sm font-semibold text-[#F4F3EF]">
            Architecture, Independent Audit & Roadmap (docs/ARCHITECTURE_AND_AUDIT.md)
          </h3>
          <pre className="whitespace-pre-wrap text-xs font-sans leading-relaxed text-[#D9E0E8] bg-[#030509] p-4 border border-[#252F3D]">
            {archDoc}
          </pre>
        </section>
      )}
    </div>
  );
}
