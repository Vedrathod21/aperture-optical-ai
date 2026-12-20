import { DynastyEmblem } from "./DynastyEmblem";
import heroImg from "../assets/images/cd_celestial_hero_1797795614765.jpg";
import lightRealmImg from "../assets/images/cd_light_realm_1797795615139.jpg";

interface CloudDynastyShowcaseProps {
  onNavigate: (tab: "overview" | "optical" | "generative" | "experiments" | "hardware") => void;
  onRunExperiment: () => void;
  activeTestAccuracy?: number;
  activeF1?: number;
  testsPassedCount?: number;
}

const PRINCIPLES = [
  {
    index: "01",
    name: "Eternal",
    text: "Built on timeless optical mathematics and restrained architectural composition, independent of transient trends.",
  },
  {
    index: "02",
    name: "Celestial",
    text: "Deep infinite black, silver cloud strata, and calm atmospheric depth mirror the physics of light propagation.",
  },
  {
    index: "03",
    name: "Sovereign",
    text: "Self-contained scientific execution with reproducible seeds, local control, and transparent auditability.",
  },
  {
    index: "04",
    name: "Intelligent",
    text: "Every interface element serves a real optical simulation, reconstruction solver, or physical hardware workflow.",
  },
];

const ECOSYSTEM = [
  {
    pillar: "01",
    title: "Aperture Simulation Engine",
    subtitle: "Dense, PSF Convolution & 2D FFT Fresnel Wave Optics",
    desc: "Configure sensor temperature, dark current, quantum efficiency, PRNU, quantization bit depth, and 1–3 cascaded optical layers.",
    action: "Open Overview",
    tab: "overview" as const,
  },
  {
    pillar: "02",
    title: "Optical Lab & Live Capture",
    subtitle: "Draw Pad, Camera Frame & Safe Image Upload",
    desc: "Encode hand-drawn digits, live camera captures, or uploaded PNG/JPEG/WebP samples through the active coded-aperture mask.",
    action: "Enter Optical Lab",
    tab: "optical" as const,
  },
  {
    pillar: "03",
    title: "Generative & Mask Optimizer",
    subtitle: "L2 CG vs L1 ISTA · Fisher-Ratio Ascent",
    desc: "Measure PSNR, SSIM, and MSE reconstruction fidelity, synthesize latent samples, and save optimized masks to your browser.",
    action: "Open Generative Lab",
    tab: "generative" as const,
  },
  {
    pillar: "04",
    title: "Verification, Reports & Hardware",
    subtitle: "16 Checks · DOCX/PDF · 1:1 mm Photomask SVG",
    desc: "Execute controlled 4-mask comparisons, stress scenarios, downloadable Word/PDF reports, and Android prototype photomasks.",
    action: "Open Hardware",
    tab: "hardware" as const,
  },
];

const MILESTONES = [
  {
    phase: "Phase I",
    title: "Original Coded-Aperture Prototype",
    detail: "Preserved all 7 baseline encoder, mixing-matrix energy, and linear classifier verification checks.",
  },
  {
    phase: "Phase II",
    title: "Wave Optics & Sensor Physics Engine",
    detail: "Added 2D Cooley-Tukey FFT Fresnel propagation, temperature-coupled dark current, PRNU, and 6–14 bit ADC quantization.",
  },
  {
    phase: "Phase III",
    title: "Reconstruction, Mask Optimization & Reports",
    detail: "Implemented L2 Conjugate Gradient, L1 ISTA sparse recovery, Fisher-ratio mask optimizer, and real DOCX/PDF report exports.",
  },
];

export function CloudDynastyShowcase({
  onNavigate,
  onRunExperiment,
  activeTestAccuracy,
  activeF1,
  testsPassedCount = 16,
}: CloudDynastyShowcaseProps) {
  return (
    <div className="w-full cd-reveal">
      {/* 01 · THE ENTRANCE */}
      <section className="relative min-h-[78vh] flex items-center overflow-hidden border-b border-[#252F3D]/80">
        <img
          src={heroImg}
          alt="Celestial horizon with muted gold arc over deep midnight navy clouds"
          referrerPolicy="no-referrer"
          className="absolute inset-0 w-full h-full object-cover object-center opacity-90"
        />
        <div
          className="absolute inset-0"
          style={{
            background:
              "linear-gradient(180deg, rgba(3,5,9,0.58) 0%, rgba(3,5,9,0.42) 45%, rgba(3,5,9,0.96) 100%)",
          }}
        />
        <div className="relative z-10 max-w-[1440px] w-full mx-auto px-6 md:px-10 py-24 md:py-32">
          <div className="max-w-3xl space-y-7">
            <div className="flex items-center gap-4">
              <DynastyEmblem size={46} />
              <span className="cd-label text-xs tracking-[0.22em] text-[#C8A96B]">
                01 · The Entrance · Cloud Dynasty
              </span>
            </div>

            <h1 className="cd-heading text-5xl sm:text-6xl lg:text-[72px] font-normal leading-[1.03] tracking-tight text-[#F4F3EF]">
              We were never made to fit the sky.{" "}
              <span className="cd-display italic text-[#D9E0E8]">
                We were made to redefine infinity.
              </span>
            </h1>

            <p className="text-base md:text-lg text-[#D9E0E8]/85 max-w-2xl leading-relaxed font-light">
              Beyond Boundaries. Beyond Time. Aperture transforms camera-sensor optics into a sovereign computational imaging and optical AI research platform.
            </p>

            <div className="flex flex-wrap items-center gap-4 pt-2">
              <button
                type="button"
                onClick={onRunExperiment}
                className="cd-btn-metallic px-7 py-3 text-sm font-medium tracking-wide whitespace-nowrap"
              >
                Run Experiment
              </button>
              <button
                type="button"
                onClick={() => onNavigate("overview")}
                className="px-6 py-3 text-sm text-[#D9E0E8] border border-[#AAB7C8]/30 rounded-[10px] hover:border-[#D9E0E8] hover:text-[#F4F3EF] transition-colors whitespace-nowrap"
              >
                Open Optical Workbench
              </button>
            </div>
          </div>

          {/* Grounded real simulation stats (no fabricated metrics) */}
          <div className="mt-16 pt-8 border-t border-[#AAB7C8]/20 grid grid-cols-2 md:grid-cols-4 gap-8 max-w-4xl">
            <div>
              <div className="cd-label text-[11px] tracking-[0.14em] text-[#929CAB]">
                Propagation Engines
              </div>
              <div className="cd-heading text-3xl text-[#F4F3EF] tabular-nums mt-1">3 Modes</div>
            </div>
            <div>
              <div className="cd-label text-[11px] tracking-[0.14em] text-[#929CAB]">
                Verification Suite
              </div>
              <div className="cd-heading text-3xl text-[#C8A96B] tabular-nums mt-1">
                {testsPassedCount} Checks
              </div>
            </div>
            <div>
              <div className="cd-label text-[11px] tracking-[0.14em] text-[#929CAB]">
                Latest Test Accuracy
              </div>
              <div className="cd-heading text-3xl text-[#F4F3EF] tabular-nums mt-1">
                {activeTestAccuracy !== undefined ? `${(activeTestAccuracy * 100).toFixed(1)}%` : "—"}
              </div>
            </div>
            <div>
              <div className="cd-label text-[11px] tracking-[0.14em] text-[#929CAB]">
                Macro F1 (Synthetic)
              </div>
              <div className="cd-heading text-3xl text-[#D9E0E8] tabular-nums mt-1">
                {activeF1 !== undefined ? `${(activeF1 * 100).toFixed(1)}%` : "—"}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* 02 · THE IDENTITY */}
      <section className="max-w-[1440px] mx-auto px-6 md:px-10 py-24 md:py-28 border-b border-[#252F3D]/70">
        <div className="grid lg:grid-cols-12 gap-12 items-start">
          <div className="lg:col-span-4 space-y-3">
            <div className="cd-label text-xs tracking-[0.2em] text-[#C8A96B]">
              02 · The Identity
            </div>
            <h2 className="cd-heading text-4xl md:text-5xl text-[#F4F3EF] leading-tight">
              The DNA of a Dynasty
            </h2>
            <p className="text-sm text-[#929CAB] leading-relaxed">
              Royal in presence. Futuristic in execution. Eternal in identity. Every decision balances clarity, precision, and restraint.
            </p>
          </div>
          <div className="lg:col-span-8 grid sm:grid-cols-2 gap-x-10 gap-y-10">
            {PRINCIPLES.map((item) => (
              <div key={item.index} className="pt-5 border-t border-[#252F3D] space-y-2">
                <div className="cd-label text-xs text-[#AAB7C8] tracking-[0.16em]">
                  {item.index} · {item.name}
                </div>
                <p className="text-sm text-[#D9E0E8]/85 leading-relaxed">{item.text}</p>
              </div>
            ))}
          </div>
        </div>
      </section>

      {/* 03 · THE EMPIRE */}
      <section className="max-w-[1440px] mx-auto px-6 md:px-10 py-24 md:py-28 border-b border-[#252F3D]/70 space-y-12">
        <div className="flex flex-wrap items-end justify-between gap-6">
          <div className="space-y-2 max-w-2xl">
            <div className="cd-label text-xs tracking-[0.2em] text-[#C8A96B]">
              03 · The Empire
            </div>
            <h2 className="cd-heading text-4xl md:text-5xl text-[#F4F3EF]">
              The Aperture Ecosystem
            </h2>
          </div>
          <span className="text-xs text-[#929CAB]">
            Infinite Possibilities, One Eternal Dynasty
          </span>
        </div>

        <div className="grid md:grid-cols-2 gap-6">
          {ECOSYSTEM.map((mod) => (
            <div
              key={mod.pillar}
              className="cd-glass p-7 flex flex-col justify-between gap-6 hover:border-[#C8A96B]/45 transition-colors"
            >
              <div className="space-y-3">
                <div className="cd-label text-[11px] tracking-[0.18em] text-[#AAB7C8]">
                  {mod.pillar} · {mod.subtitle}
                </div>
                <h3 className="cd-heading text-3xl text-[#F4F3EF]">{mod.title}</h3>
                <p className="text-sm text-[#929CAB] leading-relaxed">{mod.desc}</p>
              </div>
              <div>
                <button
                  type="button"
                  onClick={() => onNavigate(mod.tab)}
                  className="text-xs tracking-[0.14em] uppercase text-[#C8A96B] hover:text-[#F4F3EF] transition-colors cd-label"
                >
                  {mod.action} →
                </button>
              </div>
            </div>
          ))}
        </div>
      </section>

      {/* 04 · THE CREATION */}
      <section className="max-w-[1440px] mx-auto px-6 md:px-10 py-24 md:py-28 border-b border-[#252F3D]/70">
        <div className="grid lg:grid-cols-12 gap-12 items-center">
          <div className="lg:col-span-5 space-y-4">
            <div className="cd-label text-xs tracking-[0.2em] text-[#C8A96B]">
              04 · The Creation
            </div>
            <h2 className="cd-heading text-4xl md:text-5xl text-[#F4F3EF] leading-tight">
              Ideas Into Reality
            </h2>
            <p className="text-sm text-[#929CAB] leading-relaxed">
              Where vision becomes verifiable simulation. Configure physical masks, inspect Fresnel diffraction point-spread functions, optimize sparsity budgets, and export printable 1:1 mm photomasks directly from the browser.
            </p>
            <div className="pt-2">
              <button
                type="button"
                onClick={() => onNavigate("experiments")}
                className="cd-btn-metallic px-6 py-2.5 text-xs tracking-wide whitespace-nowrap"
              >
                Inspect Benchmarks & Reports
              </button>
            </div>
          </div>

          <div className="lg:col-span-7 grid grid-cols-2 sm:grid-cols-4 gap-6 border-t sm:border-t-0 sm:border-l border-[#252F3D] pt-8 sm:pt-0 sm:pl-10">
            <div className="space-y-1">
              <div className="cd-heading text-4xl text-[#F4F3EF] tabular-nums">4</div>
              <div className="text-xs text-[#929CAB]">Coded Masks</div>
            </div>
            <div className="space-y-1">
              <div className="cd-heading text-4xl text-[#F4F3EF] tabular-nums">2</div>
              <div className="text-xs text-[#929CAB]">AI Backends</div>
            </div>
            <div className="space-y-1">
              <div className="cd-heading text-4xl text-[#C8A96B] tabular-nums">1–3</div>
              <div className="text-xs text-[#929CAB]">Optical Layers</div>
            </div>
            <div className="space-y-1">
              <div className="cd-heading text-4xl text-[#F4F3EF] tabular-nums">2</div>
              <div className="text-xs text-[#929CAB]">Report Formats</div>
            </div>
          </div>
        </div>
      </section>

      {/* 05 · THE VISION — THE LIGHT REALM (Signature Eternal Ivory Contrast Section) */}
      <section className="bg-[#F4F3EF] text-[#080F1D] border-y border-[#D9E0E8]">
        <div className="max-w-[1440px] mx-auto px-6 md:px-10 py-24 md:py-32 grid lg:grid-cols-12 gap-12 items-center">
          <div className="lg:col-span-6 space-y-6">
            <div className="cd-label text-xs tracking-[0.22em] text-[#315D91]">
              A Different Dimension · 05 · The Vision
            </div>
            <h2 className="cd-heading text-4xl sm:text-5xl lg:text-6xl text-[#080F1D] leading-[1.06]">
              Not everything extraordinary lives in darkness.{" "}
              <span className="cd-display italic text-[#315D91]">
                Some things are born in light.
              </span>
            </h2>
            <p className="text-base text-[#364152] max-w-xl leading-relaxed">
              A space dedicated to clarity, imagination, and the limitless possibilities of optical intelligence—bridging minimalist light-field physics with accessible hardware.
            </p>
            <div>
              <button
                type="button"
                onClick={() => onNavigate("optical")}
                className="px-7 py-3 text-xs tracking-[0.16em] uppercase cd-label border border-[#080F1D] text-[#080F1D] hover:bg-[#080F1D] hover:text-[#F4F3EF] rounded-[10px] transition-colors whitespace-nowrap"
              >
                Discover the Vision ↗
              </button>
            </div>
          </div>

          <div className="lg:col-span-6">
            <div className="rounded-[14px] overflow-hidden border border-[#AAB7C8]/50 bg-[#E6E8EC] shadow-[0_20px_50px_rgba(8,15,29,0.12)]">
              <img
                src={lightRealmImg}
                alt="Eternal ivory architectural sanctuary with frosted optical glass prism"
                referrerPolicy="no-referrer"
                className="w-full aspect-[16/10] object-cover"
              />
            </div>
          </div>
        </div>
      </section>

      {/* 06 · THE LEGACY */}
      <section className="max-w-[1440px] mx-auto px-6 md:px-10 py-24 md:py-28 border-b border-[#252F3D]/70 space-y-10">
        <div className="space-y-2">
          <div className="cd-label text-xs tracking-[0.2em] text-[#C8A96B]">
            06 · The Legacy
          </div>
          <h2 className="cd-heading text-4xl md:text-5xl text-[#F4F3EF]">
            Stories That Remain
          </h2>
        </div>

        <div className="grid md:grid-cols-3 gap-8">
          {MILESTONES.map((m) => (
            <div key={m.phase} className="pt-5 border-t border-[#252F3D] space-y-2.5">
              <div className="cd-label text-xs tracking-[0.16em] text-[#AAB7C8]">{m.phase}</div>
              <h3 className="cd-heading text-2xl text-[#F4F3EF]">{m.title}</h3>
              <p className="text-sm text-[#929CAB] leading-relaxed">{m.detail}</p>
            </div>
          ))}
        </div>
      </section>

      {/* 07 · THE CONNECTION & MONUMENTAL FOOTER */}
      <footer className="max-w-[1440px] mx-auto px-6 md:px-10 pt-24 pb-14 space-y-16">
        <div className="grid lg:grid-cols-12 gap-10 items-end">
          <div className="lg:col-span-7 space-y-5">
            <div className="cd-label text-xs tracking-[0.22em] text-[#C8A96B]">
              07 · The Connection · The Dynasty Manifesto
            </div>
            <h2 className="cd-heading text-4xl md:text-6xl text-[#F4F3EF] leading-[1.06]">
              Beyond Boundaries.{" "}
              <span className="cd-display italic text-[#D9E0E8]">Beyond Time.</span>
            </h2>
            <p className="text-sm text-[#929CAB] tracking-[0.06em]">
              Built on Vision. United by Purpose. Defined by Infinity.
            </p>
          </div>
          <div className="lg:col-span-5 flex flex-wrap lg:justify-end gap-3">
            <button
              type="button"
              onClick={() => onNavigate("overview")}
              className="cd-btn-metallic px-6 py-2.5 text-xs tracking-wide whitespace-nowrap"
            >
              Enter Aperture Lab
            </button>
            <button
              type="button"
              onClick={() => onNavigate("hardware")}
              className="px-5 py-2.5 text-xs text-[#D9E0E8] border border-[#252F3D] rounded-[10px] hover:border-[#AAB7C8] whitespace-nowrap"
            >
              Android Photomask
            </button>
          </div>
        </div>

        <div className="pt-10 border-t border-[#252F3D] flex flex-col items-center gap-6 text-center">
          <div className="cd-heading text-[clamp(2.8rem,10vw,8.5rem)] leading-none tracking-[0.14em] text-[#F4F3EF]/90 select-none">
            CLOUD DYNASTY
          </div>
          <div className="flex flex-wrap items-center justify-center gap-x-6 gap-y-2 text-xs text-[#929CAB]">
            <span>The Future Has No Ceiling</span>
            <span aria-hidden="true">·</span>
            <span>Aperture Optical AI Platform</span>
            <span aria-hidden="true">·</span>
            <span>Simulation Mode</span>
          </div>
        </div>
      </footer>
    </div>
  );
}
