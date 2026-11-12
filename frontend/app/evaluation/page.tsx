"use client";

import Image from "next/image";
import Link from "next/link";
import { useEffect, useState } from "react";

import {
  API_BASE_URL,
  EvaluationModel,
  EvaluationReport,
  TestMetrics,
  getEvaluation,
} from "../../lib/api";

function percentage(value: number | undefined): string {
  return value === undefined || !Number.isFinite(value)
    ? "—"
    : `${(value * 100).toFixed(2)}%`;
}

function count(value: number | undefined | null): string {
  return value === undefined || value === null
    ? "Not available"
    : value.toLocaleString();
}

function errorRates(metrics: TestMetrics | null): {
  falsePositive: number | undefined;
  falseNegative: number | undefined;
} {
  const matrix = metrics?.confusion_matrix;
  if (!matrix || matrix.length !== 2 || matrix.some((row) => row.length !== 2)) {
    return { falsePositive: undefined, falseNegative: undefined };
  }
  const [trueNegative, falsePositive] = matrix[0];
  const [falseNegative, truePositive] = matrix[1];
  const negativeCount = trueNegative + falsePositive;
  const positiveCount = falseNegative + truePositive;
  return {
    falsePositive:
      negativeCount > 0 ? falsePositive / negativeCount : undefined,
    falseNegative:
      positiveCount > 0 ? falseNegative / positiveCount : undefined,
  };
}

function MetricTable({
  rows,
}: {
  rows: Array<{
    label: string;
    metrics: TestMetrics | null;
    threshold: number;
  }>;
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[880px] border-collapse text-left text-xs">
        <thead>
          <tr className="border-b border-white/10 text-[10px] uppercase tracking-[0.12em] text-slate-500">
            <th className="px-3 py-3">Model / split</th>
            <th className="px-3 py-3">Accuracy</th>
            <th className="px-3 py-3">Precision · FAKE</th>
            <th className="px-3 py-3">Recall · FAKE</th>
            <th className="px-3 py-3">F1 · FAKE</th>
            <th className="px-3 py-3">ROC-AUC</th>
            <th className="px-3 py-3">False positive rate</th>
            <th className="px-3 py-3">False negative rate</th>
            <th className="px-3 py-3">Threshold</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => {
            const rates = errorRates(row.metrics);
            return (
              <tr
                key={row.label}
                className="border-b border-white/[0.06] text-slate-300 last:border-0"
              >
                <th className="px-3 py-3 font-medium text-slate-100">
                  {row.label}
                </th>
                <td className="px-3 py-3">
                  {percentage(row.metrics?.accuracy)}
                </td>
                <td className="px-3 py-3">
                  {percentage(row.metrics?.precision_fake)}
                </td>
                <td className="px-3 py-3">
                  {percentage(row.metrics?.recall_fake)}
                </td>
                <td className="px-3 py-3">
                  {percentage(row.metrics?.f1_fake)}
                </td>
                <td className="px-3 py-3">
                  {percentage(row.metrics?.roc_auc)}
                </td>
                <td className="px-3 py-3">
                  {percentage(rates.falsePositive)}
                </td>
                <td className="px-3 py-3">
                  {percentage(rates.falseNegative)}
                </td>
                <td className="px-3 py-3">
                  {row.metrics ? percentage(row.metrics.threshold ?? row.threshold) : "—"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function SummaryCard({
  label,
  value,
  detail,
}: {
  label: string;
  value: string;
  detail?: string;
}) {
  return (
    <div className="glass-panel rounded-2xl p-4">
      <p className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
        {label}
      </p>
      <p className="mt-2 text-sm font-semibold text-slate-100">{value}</p>
      {detail && (
        <p className="mt-1 text-[11px] leading-5 text-slate-500">{detail}</p>
      )}
    </div>
  );
}

function ConfusionMatrix({
  title,
  metrics,
}: {
  title: string;
  metrics: TestMetrics | null;
}) {
  const matrix = metrics?.confusion_matrix;
  const valid = matrix?.length === 2 && matrix.every((row) => row.length === 2);
  return (
    <div className="rounded-xl border border-white/[0.07] bg-black/15 p-4">
      <h3 className="text-xs font-medium text-slate-200">{title}</h3>
      {valid ? (
        <div className="mt-3 grid grid-cols-[auto_1fr_1fr] gap-1 text-center text-[10px]">
          <span />
          <span className="pb-1 text-slate-500">Pred REAL</span>
          <span className="pb-1 text-slate-500">Pred FAKE</span>
          <span className="pr-2 text-right text-slate-500">Actual REAL</span>
          <span className="rounded bg-emerald-300/10 p-2 text-slate-200">
            {matrix[0][0].toLocaleString()}
          </span>
          <span className="rounded bg-rose-300/10 p-2 text-slate-200">
            {matrix[0][1].toLocaleString()}
          </span>
          <span className="pr-2 text-right text-slate-500">Actual FAKE</span>
          <span className="rounded bg-rose-300/10 p-2 text-slate-200">
            {matrix[1][0].toLocaleString()}
          </span>
          <span className="rounded bg-emerald-300/10 p-2 text-slate-200">
            {matrix[1][1].toLocaleString()}
          </span>
        </div>
      ) : (
        <p className="mt-3 rounded-lg border border-dashed border-white/10 px-3 py-5 text-center text-[11px] text-slate-500">
          Confusion matrix was not present in the saved evaluation artifacts.
        </p>
      )}
    </div>
  );
}

function modelMetricRows(
  model: EvaluationModel,
  modelLabel: string,
): Array<{
  label: string;
  metrics: TestMetrics | null;
  threshold: number;
}> {
  return [
    {
      label: `${modelLabel} · validation`,
      metrics: model.validation_metrics,
      threshold: model.decision_threshold,
    },
    {
      label: `${modelLabel} · test`,
      metrics: model.test_metrics,
      threshold: model.decision_threshold,
    },
  ];
}

export default function EvaluationPage() {
  const [report, setReport] = useState<EvaluationReport | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    getEvaluation()
      .then(setReport)
      .catch((reason: unknown) => {
        setError(
          reason instanceof Error
            ? reason.message
            : "Evaluation data could not be loaded.",
        );
      });
  }, []);

  const modelA = report?.models.model_a;
  const modelB = report?.models.model_b;
  const deepguardSource = report?.datasets.deepguard_inventory.sources?.find(
    (source) => source.name === "DeepGuard",
  );
  const deepguardSplits = report?.datasets.deepguard_split_summary.split_counts;
  const df40 = report?.datasets.df40_extracted_test_inventory;

  return (
    <main className="min-h-screen">
      <div className="mx-auto max-w-[1280px] px-5 py-8 sm:px-8 lg:px-10">
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-white/[0.07] pb-5">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-blue-200/75">
              VERITAS · Detect. Explain. Verify.
            </p>
            <h1 className="mt-2 text-2xl font-semibold text-white sm:text-3xl">
              VERITAS – Explainable Deepfake Detection System
            </h1>
            <p className="mt-2 text-sm text-slate-400">
              Model evaluation &amp; experimental results
            </p>
          </div>
          <Link
            href="/"
            className="focus-ring rounded-xl border border-white/10 px-4 py-2 text-xs text-slate-300 transition hover:bg-white/[0.05]"
          >
            Back to detection
          </Link>
        </header>

        {error && (
          <p
            role="alert"
            className="mt-6 rounded-xl border border-rose-300/20 bg-rose-300/[0.05] p-4 text-sm text-rose-200"
          >
            {error}
          </p>
        )}
        {!report && !error && (
          <p className="mt-8 text-sm text-slate-500">
            Loading saved evaluation artifacts…
          </p>
        )}

        {report && (
          <div className="space-y-12 py-8">
            <section>
              <h2 className="text-lg font-semibold text-white">
                Model comparison
              </h2>
              <p className="mt-2 text-xs leading-5 text-slate-500">
                Validation and test metrics are kept separate. FAKE is the
                positive class. False positive and false negative rates are
                calculated from the saved confusion matrix; absent saved
                metrics are shown as unavailable.
              </p>
              <div className="glass-panel mt-4 overflow-hidden rounded-2xl p-2 sm:p-4">
                <MetricTable
                  rows={[
                    ...(modelA ? modelMetricRows(modelA, "Model A · baseline") : []),
                    ...(modelB
                      ? modelMetricRows(modelB, "Model B · combined data")
                      : []),
                  ]}
                />
              </div>
              <p className="mt-3 text-[11px] leading-5 text-amber-200/70">
                Model B validation/test metric files were not present in the
                extracted backup. No comparison values have been inferred from
                the checkpoint&apos;s validation loss.
              </p>
            </section>

            <section>
              <h2 className="text-lg font-semibold text-white">
                Dataset information
              </h2>
              <div className="mt-4 grid gap-4 lg:grid-cols-2">
                <div className="glass-panel rounded-2xl p-5">
                  <h3 className="text-sm font-semibold text-slate-100">
                    DeepGuard
                  </h3>
                  <p className="mt-1 text-[11px] leading-5 text-slate-500">
                    Dataset inventory totals are distinct from split sample
                    counts. The split summary below is the saved local Model A
                    grouped split; Model B-specific split sizes were not
                    included in its backup.
                  </p>
                  <div className="mt-4 grid gap-3 sm:grid-cols-2">
                    <SummaryCard
                      label="Audited dataset total"
                      value={count(
                        deepguardSource?.official_file_inventory?.total_images,
                      )}
                      detail={`${count(deepguardSource?.official_file_inventory?.real_images)} REAL · ${count(deepguardSource?.official_file_inventory?.fake_images)} FAKE`}
                    />
                    {(["train", "validation", "test"] as const).map((split) => {
                      const values = deepguardSplits?.[split];
                      return (
                        <SummaryCard
                          key={split}
                          label={`Saved ${split} split`}
                          value={`${count(values?.images)} images`}
                          detail={`${count(values?.classes?.REAL)} REAL · ${count(values?.classes?.FAKE)} FAKE`}
                        />
                      );
                    })}
                  </div>
                </div>
                <div className="glass-panel rounded-2xl p-5">
                  <h3 className="text-sm font-semibold text-slate-100">DF40</h3>
                  <p className="mt-1 text-[11px] leading-5 text-slate-500">
                    Only file counts in the extracted backup&apos;s test
                    folders are known. They are not full DF40 dataset totals
                    and are not confirmed as Model B&apos;s exact evaluation
                    subset.
                  </p>
                  <div className="mt-4 grid gap-3 sm:grid-cols-2">
                    <SummaryCard
                      label="Extracted test-folder files"
                      value={count(df40?.total_files)}
                      detail={`${count(df40?.real_files)} REAL · ${count(df40?.fake_files)} FAKE`}
                    />
                    <SummaryCard
                      label="Train / validation / full total"
                      value="Not available"
                      detail="No split inventory or dataset-wide count was present in the backup."
                    />
                  </div>
                  <p className="mt-3 text-[10px] leading-4 text-slate-600">
                    {df40?.scope}
                  </p>
                </div>
              </div>
            </section>

            <section>
              <h2 className="text-lg font-semibold text-white">
                Confusion matrices · saved test results
              </h2>
              <div className="mt-4 grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
                <ConfusionMatrix
                  title="Model A · DeepGuard"
                  metrics={modelA?.test_metrics ?? null}
                />
                <ConfusionMatrix title="Model A · DF40" metrics={null} />
                <ConfusionMatrix
                  title="Model B · DeepGuard"
                  metrics={modelB?.test_metrics ?? null}
                />
                <ConfusionMatrix
                  title="Model B · DF40"
                  metrics={null}
                />
              </div>
            </section>

            <section>
              <h2 className="text-lg font-semibold text-white">
                Training and inference configuration
              </h2>
              <div className="mt-4 grid gap-4 lg:grid-cols-2">
                {[modelA, modelB].map((model) =>
                  model ? (
                    <div
                      key={model.id}
                      className="glass-panel rounded-2xl p-5"
                    >
                      <h3 className="text-sm font-semibold text-slate-100">
                        {model.name}
                      </h3>
                      <div className="mt-4 grid grid-cols-2 gap-3">
                        <SummaryCard
                          label="Best epoch"
                          value={count(model.best_epoch)}
                        />
                        <SummaryCard
                          label="Best validation loss"
                          value={
                            model.best_validation_loss === null
                              ? "Not available"
                              : model.best_validation_loss.toPrecision(6)
                          }
                        />
                        <SummaryCard
                          label="Configured FAKE threshold"
                          value={percentage(model.decision_threshold)}
                          detail={
                            model.id === "model_b"
                              ? "Validation-calibrated value from the saved experiment notes; metric JSON was absent."
                              : "Baseline inference threshold."
                          }
                        />
                        <SummaryCard
                          label="Input / architecture"
                          value={`${model.input_size.join(" × ")} · EfficientNet-B0`}
                          detail={model.dataset}
                        />
                        <SummaryCard
                          label="Training hyperparameters"
                          value={
                            model.config.training_config_available === false
                              ? "Not present in backup"
                              : model.config.training
                                ? "Saved in configuration"
                                : "Not available"
                          }
                        />
                      </div>
                      <details className="mt-4">
                        <summary className="cursor-pointer text-xs text-slate-400">
                          View model configuration
                        </summary>
                        <pre className="mt-3 max-h-64 overflow-auto rounded-xl bg-black/25 p-3 text-[10px] leading-5 text-slate-400">
                          {JSON.stringify(model.config, null, 2)}
                        </pre>
                      </details>
                    </div>
                  ) : null,
                )}
              </div>
              {modelA?.training_history && (
                <div className="glass-panel mt-4 overflow-x-auto rounded-2xl p-4">
                  <h3 className="mb-3 text-xs font-medium text-slate-200">
                    Model A saved training history · per epoch
                  </h3>
                  <table className="w-full min-w-[560px] text-left text-[11px]">
                    <thead className="text-[10px] uppercase tracking-[0.1em] text-slate-500">
                      <tr>
                        <th className="px-2 py-2">Epoch</th>
                        <th className="px-2 py-2">Train loss</th>
                        <th className="px-2 py-2">Validation loss</th>
                        <th className="px-2 py-2">Validation accuracy</th>
                        <th className="px-2 py-2">Learning rate</th>
                      </tr>
                    </thead>
                    <tbody>
                      {modelA.training_history.map((epoch) => (
                        <tr
                          key={epoch.epoch}
                          className="border-t border-white/[0.06] text-slate-300"
                        >
                          <td className="px-2 py-2">{epoch.epoch}</td>
                          <td className="px-2 py-2">
                            {Number(epoch.train_loss).toPrecision(5)}
                          </td>
                          <td className="px-2 py-2">
                            {Number(epoch.validation_loss).toPrecision(5)}
                          </td>
                          <td className="px-2 py-2">
                            {percentage(Number(epoch.validation_accuracy))}
                          </td>
                          <td className="px-2 py-2">{epoch.learning_rate}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
              {modelB && !modelB.training_history && (
                <p className="mt-3 text-[11px] text-slate-500">
                  Model B training history CSV was not found in the extracted backup.
                </p>
              )}
            </section>

            <section>
              <h2 className="text-lg font-semibold text-white">
                Explainability evaluation
              </h2>
              <p className="mt-2 text-xs leading-5 text-slate-500">
                {report.explainability.sample_description} This sampled
                experiment is separate from the full DeepGuard test-set
                metrics above.
              </p>
              <div className="mt-4 grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <SummaryCard
                  label="Images per model"
                  value={count(report.explainability.sample_count)}
                  detail="Sampled experiment, not full-test evaluation"
                />
                <SummaryCard
                  label="Dataset-wise sample"
                  value="Balanced sampled experiment"
                  detail={Object.entries(
                    report.explainability.dataset_breakdown_per_model,
                  )
                    .map(
                      ([dataset, classes]) =>
                        `${dataset}: ${classes.real} REAL + ${classes.fake} FAKE`,
                    )
                    .join(" · ")}
                />
                <SummaryCard
                  label="Raw Grad-CAM maps"
                  value={
                    report.explainability.gradcam.raw_maps_present
                      ? "Available in backup"
                      : "Not available"
                  }
                  detail={`${Object.entries(report.explainability.images_per_model)
                    .map(([model, images]) => `${model}: ${images}`)
                    .join(" · ")} ${report.explainability.gradcam.raw_map_format} · ${report.explainability.gradcam.map_size.join(" × ")}`}
                />
                <SummaryCard
                  label="Deletion metrics"
                  value="Not available"
                  detail="No quantitative explainability result files were found."
                />
              </div>
              <div className="mt-4 grid gap-4 lg:grid-cols-[1fr_1.2fr]">
                <div className="glass-panel rounded-2xl p-5">
                  <h3 className="text-sm font-semibold text-slate-100">
                    Existing Model A qualitative example
                  </h3>
                  <p className="mt-1 text-[11px] leading-5 text-slate-500">
                    Saved DeepGuard test example. Grad-CAM highlights regions
                    that influenced a class score; it is not proof of
                    manipulation or a precise segmentation mask.
                  </p>
                  <Image
                    src={`${API_BASE_URL}/results/gradcam_test_example.jpg`}
                    alt="Saved Model A Grad-CAM example showing the source, activation map, and overlay"
                    width={1200}
                    height={520}
                    unoptimized
                    className="mt-4 h-auto w-full rounded-xl border border-white/[0.08]"
                  />
                </div>
                <div className="glass-panel rounded-2xl p-5">
                  <h3 className="text-sm font-semibold text-slate-100">
                    Experiment protocol and missing outputs
                  </h3>
                  <dl className="mt-4 grid grid-cols-[140px_1fr] gap-x-3 gap-y-2 text-[11px]">
                    <dt className="text-slate-500">Target</dt>
                    <dd className="text-slate-300">
                      {report.explainability.gradcam.target}
                    </dd>
                    <dt className="text-slate-500">Target layer</dt>
                    <dd className="text-slate-300">
                      {report.explainability.gradcam.target_layer}
                    </dd>
                    <dt className="text-slate-500">Random seed</dt>
                    <dd className="text-slate-300">
                      {report.explainability.random_seed}
                    </dd>
                    {report.explainability.missing_outputs.map((output) => (
                      <div key={output} className="contents">
                        <dt className="text-slate-500">Not found</dt>
                        <dd className="text-slate-300">{output}</dd>
                      </div>
                    ))}
                  </dl>
                </div>
              </div>
            </section>

            <footer className="border-t border-white/[0.06] pt-5 text-[10px] leading-5 text-slate-600">
              Evaluation values are read from saved local JSON/config artifacts.
              Dataset folder counts describe only the scopes named above; they
              do not establish universal real-world accuracy or cross-dataset
              generalization.
            </footer>
          </div>
        )}
      </div>
    </main>
  );
}
