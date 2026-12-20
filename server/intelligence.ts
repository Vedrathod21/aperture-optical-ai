/**
 * Automated Experiment Intelligence (Deterministic, Data-Backed Analyzer)
 * Inspects recorded experiment history without fabricating findings or calling external LLMs.
 */

export interface RecordedExperiment {
  id: string;
  timestamp: string;
  mode: "simulation";
  dataset: string;
  propagation_mode: string;
  model_type: string;
  mask_type: string;
  mask_sparsity: number;
  read_noise_std: number;
  train_accuracy: number;
  test_accuracy: number;
  precision_macro?: number;
  recall_macro?: number;
  f1_macro?: number;
  param_count?: number;
  flops_per_inference?: number;
  duration_ms?: number;
}

export interface IntelligenceReport {
  total_runs: number;
  best_run: RecordedExperiment | null;
  mean_test_accuracy: number;
  std_test_accuracy: number;
  insights: {
    severity: "info" | "warning" | "positive";
    title: string;
    detail: string;
  }[];
}

export function analyzeExperiments(runs: RecordedExperiment[]): IntelligenceReport {
  if (!runs.length) {
    return {
      total_runs: 0,
      best_run: null,
      mean_test_accuracy: 0,
      std_test_accuracy: 0,
      insights: [
        {
          severity: "info",
          title: "No recorded experiments yet",
          detail: "Run at least one experiment so Aperture can compute empirical comparisons, overfitting checks, and next-step suggestions.",
        },
      ],
    };
  }

  const accs = runs.map((r) => r.test_accuracy);
  const mean = accs.reduce((a, b) => a + b, 0) / accs.length;
  const variance = accs.reduce((s, a) => s + (a - mean) ** 2, 0) / accs.length;
  const std = Math.sqrt(variance);

  const sorted = [...runs].sort((a, b) => b.test_accuracy - a.test_accuracy);
  const best = sorted[0];
  const insights: IntelligenceReport["insights"] = [];

  insights.push({
    severity: "positive",
    title: `Best recorded accuracy: ${(best.test_accuracy * 100).toFixed(1)}%`,
    detail: `Run ${best.id} achieved ${(best.test_accuracy * 100).toFixed(1)}% test accuracy using ${best.model_type} on ${best.dataset} with ${best.mask_type} (${best.propagation_mode}, σ=${best.read_noise_std.toFixed(3)}).`,
  });

  // Overfitting detection
  const overfitRuns = runs.filter((r) => r.train_accuracy - r.test_accuracy > 0.15);
  if (overfitRuns.length > 0) {
    insights.push({
      severity: "warning",
      title: `Generalization gap detected in ${overfitRuns.length} run(s)`,
      detail: `Train–test gap exceeded 15 percentage points (largest: ${(
        Math.max(...overfitRuns.map((r) => r.train_accuracy - r.test_accuracy)) * 100
      ).toFixed(1)}%). Consider increasing sample count, using logistic_regression, or running a noise sweep.`,
    });
  }

  // Noise impact check
  const lowNoise = runs.filter((r) => r.read_noise_std <= 0.02);
  const highNoise = runs.filter((r) => r.read_noise_std >= 0.05);
  if (lowNoise.length > 0 && highNoise.length > 0) {
    const lowMean = lowNoise.reduce((a, b) => a + b.test_accuracy, 0) / lowNoise.length;
    const highMean = highNoise.reduce((a, b) => a + b.test_accuracy, 0) / highNoise.length;
    const drop = (lowMean - highMean) * 100;
    insights.push({
      severity: drop > 10 ? "warning" : "info",
      title: `Noise sensitivity: ${drop >= 0 ? "-" : "+"}${Math.abs(drop).toFixed(1)} pp at σ >= 0.05`,
      detail: `Mean test accuracy shifted from ${(lowMean * 100).toFixed(1)}% (σ <= 0.02) to ${(highMean * 100).toFixed(1)}% (σ >= 0.05).`,
    });
  }

  // Model comparison recommendation
  const modelsSeen = new Set(runs.map((r) => r.model_type));
  if (!modelsSeen.has("mlp")) {
    insights.push({
      severity: "info",
      title: "Try the 2-layer MLP backend",
      detail: "All recorded runs use logistic_regression. Running the same optical mask with mlp measures whether a lightweight nonlinear backend improves class separation.",
    });
  }

  const propsSeen = new Set(runs.map((r) => r.propagation_mode));
  if (!propsSeen.has("fresnel")) {
    insights.push({
      severity: "info",
      title: "Compare against physical Fresnel propagation",
      detail: "Switching propagation mode from dense to fresnel tests whether class signal survives real 2D FFT wave diffraction at your configured gap z and wavelength λ.",
    });
  }

  return {
    total_runs: runs.length,
    best_run: best,
    mean_test_accuracy: mean,
    std_test_accuracy: std,
    insights,
  };
}
