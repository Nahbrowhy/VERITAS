"use client";

import Image from "next/image";
import {
  AlertCircle,
  ArrowRight,
  ChevronRight,
  Cpu,
  FileImage,
  Gauge,
  ImagePlus,
  LoaderCircle,
  Microscope,
  ScanFace,
  ShieldCheck,
  Sparkles,
  Upload,
  X,
} from "lucide-react";
import {
  ChangeEvent,
  DragEvent,
  useCallback,
  useEffect,
  useRef,
  useState,
} from "react";

import {
  analyzeImage,
  ApiHealth,
  getExplanationUrl,
  getHealth,
  getModelInfo,
  ModelInfo,
  Prediction,
} from "../lib/api";

const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ACCEPTED_TYPES = ["image/jpeg", "image/png", "image/webp"];

function percentage(value: number | undefined): string {
  if (value === undefined || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(2)}%`;
}

export default function Home() {
  const fileInput = useRef<HTMLInputElement>(null);
  const [health, setHealth] = useState<ApiHealth | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfo | null>(null);
  const [backendError, setBackendError] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [prediction, setPrediction] = useState<Prediction | null>(null);
  const [selectedModel, setSelectedModel] = useState("model_a");
  const [busy, setBusy] = useState(false);
  const [dragging, setDragging] = useState(false);
  const [fileError, setFileError] = useState<string | null>(null);

  const refreshStatus = useCallback(async () => {
    try {
      const [healthResponse, infoResponse] = await Promise.all([
        getHealth(),
        getModelInfo(),
      ]);
      setHealth(healthResponse);
      setModelInfo(infoResponse);
      setBackendError(null);
    } catch (error) {
      setHealth(null);
      setModelInfo(null);
      setBackendError(
        error instanceof Error ? error.message : "Backend is unavailable.",
      );
    }
  }, []);

  useEffect(() => {
    void refreshStatus();
  }, [refreshStatus]);

  useEffect(() => {
    if (!file) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const selectFile = useCallback((candidate?: File) => {
    setFileError(null);
    setPrediction(null);
    if (!candidate) return;
    if (!ACCEPTED_TYPES.includes(candidate.type)) {
      setFile(null);
      setFileError("Choose a JPEG, PNG, or WebP image.");
      return;
    }
    if (candidate.size > MAX_FILE_BYTES) {
      setFile(null);
      setFileError("The image must be smaller than 10 MB.");
      return;
    }
    setFile(candidate);
  }, []);

  const onFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    selectFile(event.target.files?.[0]);
    event.target.value = "";
  };

  const onDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setDragging(false);
    selectFile(event.dataTransfer.files?.[0]);
  };

  const runAnalysis = async () => {
    if (!file || busy) return;
    setBusy(true);
    setFileError(null);
    setPrediction(null);
    try {
      const result = await analyzeImage(file, selectedModel);
      setPrediction(result);
      setBackendError(null);
    } catch (error) {
      const message =
        error instanceof Error ? error.message : "Analysis could not be completed.";
      setFileError(message);
      if (message.includes("Cannot reach")) {
        setHealth(null);
        setModelInfo(null);
        setBackendError(message);
      }
    } finally {
      setBusy(false);
      void refreshStatus();
    }
  };

  const clearAnalysis = () => {
    setFile(null);
    setPrediction(null);
    setFileError(null);
    if (fileInput.current) fileInput.current.value = "";
  };

  const backendReady = health !== null;
  const selectedModelInfo = modelInfo?.models.find(
    (model) => model.id === selectedModel,
  );
  const modelReady = backendReady && selectedModelInfo?.model_loaded === true;

  return (
    <main className="min-h-screen">
      <div className="mx-auto flex min-h-screen max-w-[1440px]">
        <aside className="hidden w-[244px] shrink-0 border-r border-white/[0.07] px-5 py-7 lg:flex lg:flex-col">
          <a href="/" className="flex items-center gap-3" aria-label="VERITAS home">
            <span className="flex h-10 w-10 items-center justify-center rounded-xl border border-blue-300/20 bg-blue-400/10 text-blue-200">
              <ScanFace size={21} />
            </span>
            <span>
              <span className="block text-sm font-semibold tracking-wide text-white">
                VERITAS
              </span>
              <span className="block text-[10px] uppercase tracking-[0.12em] text-slate-500">
                Explainable Deepfake Detection
              </span>
            </span>
          </a>

          <div className="mt-14">
            <p className="px-3 text-[10px] font-semibold uppercase tracking-[0.2em] text-slate-600">
              Workspace
            </p>
            <a
              href="#analysis"
              className="mt-3 flex items-center gap-3 rounded-xl border border-blue-300/15 bg-blue-400/[0.08] px-3 py-3 text-sm text-blue-100"
            >
              <Microscope size={17} />
              New analysis
              <ChevronRight className="ml-auto" size={15} />
            </a>
            <a
              href="#how-it-works"
              className="mt-1 flex items-center gap-3 rounded-xl px-3 py-3 text-sm text-slate-500 transition hover:bg-white/[0.04] hover:text-slate-200"
            >
              <Cpu size={17} />
              How it works
            </a>
            <a
              href="/history"
              className="mt-1 flex items-center gap-3 rounded-xl px-3 py-3 text-sm text-slate-500 transition hover:bg-white/[0.04] hover:text-slate-200"
            >
              <Gauge size={17} />
              Prediction history
            </a>
          </div>

          <div className="mt-auto rounded-2xl border border-white/[0.07] bg-white/[0.025] p-4">
            <div className="flex items-center gap-2 text-xs font-medium text-slate-300">
              <ShieldCheck size={15} className="text-emerald-300" />
              Local-first analysis
            </div>
            <p className="mt-2 text-[11px] leading-5 text-slate-500">
              Images are sent only to your locally running backend.
            </p>
          </div>
        </aside>

        <div className="min-w-0 flex-1">
          <header className="flex items-center justify-between border-b border-white/[0.07] px-5 py-4 sm:px-8 lg:px-10">
            <div className="flex items-center gap-3 lg:hidden">
              <span className="flex h-9 w-9 items-center justify-center rounded-xl border border-blue-300/20 bg-blue-400/10 text-blue-200">
                <ScanFace size={19} />
              </span>
              <span>
                <span className="block text-sm font-semibold tracking-wide">VERITAS</span>
                <span className="block text-[9px] text-slate-500">
                  Detect. Explain. Verify.
                </span>
              </span>
            </div>
            <div className="hidden text-xs text-slate-500 lg:block">
              Research workspace <span className="px-2 text-slate-700">/</span>{" "}
              <span className="text-slate-300">Image analysis</span>
            </div>
            <div className="flex items-center gap-2.5">
              <a
                href="/history"
                className="focus-ring mr-1 rounded-lg border border-white/10 px-2.5 py-1.5 text-[11px] text-slate-400 transition hover:border-white/20 hover:text-white"
              >
                History
              </a>
              <a
                href="/evaluation"
                className="focus-ring mr-2 rounded-lg border border-white/10 px-2.5 py-1.5 text-[11px] text-slate-400 transition hover:border-white/20 hover:text-white"
              >
                Evaluation results
              </a>
              <span
                className={`h-2 w-2 rounded-full ${
                  modelReady ? "bg-emerald-400" : "bg-amber-400"
                }`}
              />
              <span className="text-xs text-slate-400">
                {backendError
                  ? "Backend offline"
                  : modelReady
                    ? "Model ready"
                    : backendReady
                      ? "Checkpoint unavailable"
                      : "Connecting"}
              </span>
              <button
                type="button"
                onClick={() => void refreshStatus()}
                className="focus-ring ml-1 rounded-lg border border-white/10 px-2.5 py-1.5 text-[11px] text-slate-400 transition hover:border-white/20 hover:text-white"
              >
                Refresh
              </button>
            </div>
          </header>

          <div className="mx-auto max-w-[1120px] px-5 pb-16 pt-9 sm:px-8 lg:px-10 lg:pt-12">
            <section className="relative overflow-hidden rounded-[26px] border border-white/[0.08] bg-[#10141f]/90 px-6 py-8 sm:px-9 sm:py-10">
              <div className="quiet-grid absolute inset-0 opacity-60" />
              <div className="absolute -right-20 -top-32 h-72 w-72 rounded-full bg-indigo-500/[0.12] blur-3xl" />
              <div className="relative">
                <div className="inline-flex items-center gap-2 rounded-full border border-blue-300/15 bg-blue-300/[0.06] px-3 py-1.5 text-[10px] font-medium uppercase tracking-[0.18em] text-blue-200">
                  <Sparkles size={12} />
                  Explainable AI · Local research system
                </div>
                <h1 className="mt-5 max-w-3xl text-3xl font-semibold leading-tight tracking-[-0.035em] text-white sm:text-[42px]">
                  VERITAS
                  <span className="mt-1 block text-base font-medium tracking-normal text-slate-300 sm:text-lg">
                    Explainable Deepfake Detection System
                  </span>
                </h1>
                <p className="mt-3 text-xs font-medium uppercase tracking-[0.2em] text-blue-200">
                  Detect. Explain. Verify.
                </p>
                <p className="mt-4 max-w-2xl text-sm leading-6 text-slate-400 sm:text-[15px]">
                  Analyze a facial image with a locally trained EfficientNet-B0
                  model. Review the model&apos;s REAL/FAKE probabilities alongside
                  a Grad-CAM visualization of image regions that influenced its
                  result.
                </p>
                <a
                  href="#analysis"
                  className="focus-ring mt-7 inline-flex items-center gap-2 rounded-xl bg-blue-300 px-4 py-2.5 text-sm font-semibold text-slate-950 transition hover:bg-blue-200"
                >
                  Start an analysis
                  <ArrowRight size={16} />
                </a>
              </div>
            </section>

            {backendError && (
              <div
                role="status"
                className="mt-5 flex items-start gap-3 rounded-2xl border border-amber-300/15 bg-amber-300/[0.05] p-4 text-sm text-amber-100"
              >
                <AlertCircle size={18} className="mt-0.5 shrink-0 text-amber-300" />
                <div>
                  <p className="font-medium">Local backend is unavailable</p>
                  <p className="mt-1 text-xs leading-5 text-amber-100/65">
                    {backendError} Start FastAPI from the project root to enable
                    analysis.
                  </p>
                </div>
              </div>
            )}
            {backendReady && !health.model_loaded && (
              <div
                role="status"
                className="mt-5 flex items-start gap-3 rounded-2xl border border-amber-300/15 bg-amber-300/[0.05] p-4 text-sm text-amber-100"
              >
                <AlertCircle size={18} className="mt-0.5 shrink-0 text-amber-300" />
                <div>
                  <p className="font-medium">No trained checkpoint is loaded</p>
                  <p className="mt-1 text-xs leading-5 text-amber-100/65">
                    The prediction button stays disabled until the backend loads
                    a real model checkpoint.
                  </p>
                </div>
              </div>
            )}

            <section
              id="analysis"
              className="mt-10 scroll-mt-8"
              aria-labelledby="analysis-heading"
            >
              <div className="mb-4 flex items-end justify-between gap-4">
                <div>
                  <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-blue-200/75">
                    Analysis workspace
                  </p>
                  <h2
                    id="analysis-heading"
                    className="mt-2 text-xl font-semibold text-white"
                  >
                    Image authenticity scan
                  </h2>
                </div>
                <span className="hidden items-center gap-1.5 text-[11px] text-slate-500 sm:flex">
                  <ShieldCheck size={14} />
                  Private local processing
                </span>
              </div>

              <div className="grid gap-5 xl:grid-cols-[1.05fr_0.95fr]">
                <div className="glass-panel rounded-2xl p-5 sm:p-6">
                  <label
                    htmlFor="model-selection"
                    className="block text-[10px] font-semibold uppercase tracking-[0.15em] text-slate-500"
                  >
                    Detection model
                  </label>
                  <select
                    id="model-selection"
                    value={selectedModel}
                    onChange={(event) => {
                      setSelectedModel(event.target.value);
                      setPrediction(null);
                    }}
                    className="focus-ring mt-2 w-full rounded-xl border border-white/10 bg-[#111522] px-3 py-2.5 text-sm text-slate-100"
                  >
                    {(modelInfo?.models ?? []).map((model) => (
                      <option
                        key={model.id}
                        value={model.id}
                        disabled={!model.model_loaded}
                      >
                        {model.name}
                        {model.model_loaded ? "" : " (checkpoint unavailable)"}
                      </option>
                    ))}
                    {!modelInfo?.models.length && (
                      <option value="model_a">Model A (DeepGuard baseline)</option>
                    )}
                  </select>
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
                      <FileImage size={16} className="text-blue-200" />
                      Source image
                    </div>
                    <span className="text-[10px] text-slate-500">
                      JPEG · PNG · WEBP · max 10 MB
                    </span>
                  </div>

                  {!previewUrl ? (
                    <div
                      onDragEnter={(event) => {
                        event.preventDefault();
                        setDragging(true);
                      }}
                      onDragOver={(event) => event.preventDefault()}
                      onDragLeave={(event) => {
                        if (!event.currentTarget.contains(event.relatedTarget as Node)) {
                          setDragging(false);
                        }
                      }}
                      onDrop={onDrop}
                      className={`mt-5 flex min-h-[260px] flex-col items-center justify-center rounded-2xl border border-dashed px-5 py-9 text-center transition ${
                        dragging
                          ? "border-blue-300/60 bg-blue-300/[0.07]"
                          : "border-slate-700/70 bg-black/10 hover:border-slate-500"
                      }`}
                    >
                      <div className="flex h-12 w-12 items-center justify-center rounded-2xl border border-blue-300/15 bg-blue-300/[0.07] text-blue-200">
                        <Upload size={20} />
                      </div>
                      <p className="mt-4 text-sm font-medium text-slate-200">
                        Drop an image to begin
                      </p>
                      <p className="mt-1 text-xs text-slate-500">
                        or choose a file from your device
                      </p>
                      <button
                        type="button"
                        onClick={() => fileInput.current?.click()}
                        className="focus-ring mt-5 rounded-lg border border-white/10 bg-white/[0.04] px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:bg-white/[0.08]"
                      >
                        Browse images
                      </button>
                    </div>
                  ) : (
                    <div className="mt-5 rounded-2xl border border-white/[0.07] bg-black/20 p-3">
                      <div className="relative flex min-h-[240px] items-center justify-center overflow-hidden rounded-xl bg-black/20">
                        <Image
                          src={previewUrl}
                          alt={`Selected image: ${file?.name ?? "uploaded image"}`}
                          width={720}
                          height={480}
                          unoptimized
                          className="max-h-[360px] w-full object-contain"
                        />
                      </div>
                      <div className="flex items-center justify-between gap-3 px-1 pt-3">
                        <div className="min-w-0">
                          <p className="truncate text-xs font-medium text-slate-200">
                            {file?.name}
                          </p>
                          <p className="mt-1 text-[10px] text-slate-500">
                            {((file?.size ?? 0) / (1024 * 1024)).toFixed(2)} MB
                          </p>
                        </div>
                        <button
                          type="button"
                          aria-label="Remove selected image"
                          onClick={clearAnalysis}
                          className="focus-ring rounded-lg p-2 text-slate-500 transition hover:bg-white/[0.06] hover:text-white"
                        >
                          <X size={16} />
                        </button>
                      </div>
                    </div>
                  )}

                  <input
                    ref={fileInput}
                    type="file"
                    accept="image/jpeg,image/png,image/webp"
                    onChange={onFileChange}
                    className="sr-only"
                    aria-label="Choose an image"
                  />
                  {fileError && (
                    <p role="alert" className="mt-3 text-xs text-rose-300">
                      {fileError}
                    </p>
                  )}
                  <div className="mt-5 flex flex-wrap items-center gap-3">
                    <button
                      type="button"
                      disabled={!file || !modelReady || busy}
                      onClick={() => void runAnalysis()}
                      className="focus-ring inline-flex min-w-[150px] items-center justify-center gap-2 rounded-xl bg-blue-300 px-4 py-3 text-sm font-semibold text-slate-950 transition hover:bg-blue-200 disabled:cursor-not-allowed disabled:bg-slate-700 disabled:text-slate-400"
                    >
                      {busy ? (
                        <>
                          <LoaderCircle size={16} className="animate-spin" />
                          Analyzing…
                        </>
                      ) : (
                        <>
                          <Microscope size={16} />
                          Analyze image
                        </>
                      )}
                    </button>
                    <p className="text-[10px] leading-4 text-slate-600">
                      {busy
                        ? "Running inference and generating Grad-CAM."
                        : "Results are produced by the loaded local model."}
                    </p>
                  </div>
                </div>

                <div className="glass-panel min-h-[350px] rounded-2xl p-5 sm:p-6">
                  <div className="flex items-center justify-between">
                    <div className="flex items-center gap-2 text-sm font-medium text-slate-200">
                      <Gauge size={16} className="text-violet-200" />
                      Analysis result
                    </div>
                    {prediction && (
                      <span className="rounded-full border border-white/10 px-2.5 py-1 text-[10px] text-slate-400">
                        {prediction.processing_time_ms.toFixed(0)} ms
                      </span>
                    )}
                  </div>

                  {!prediction ? (
                    <div className="flex min-h-[290px] flex-col items-center justify-center text-center">
                      <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-white/[0.07] bg-white/[0.025] text-slate-600">
                        <ImagePlus size={22} />
                      </div>
                      <p className="mt-4 text-sm font-medium text-slate-400">
                        Results will appear here
                      </p>
                      <p className="mt-1 max-w-[250px] text-xs leading-5 text-slate-600">
                        Upload a face image and run the local model to see its
                        prediction and explanation.
                      </p>
                    </div>
                  ) : (
                    <div className="mt-5">
                      <div className="flex items-center justify-between gap-3 rounded-xl border border-white/[0.07] bg-black/15 p-4">
                        <div>
                          <p className="text-[10px] uppercase tracking-[0.17em] text-slate-500">
                            Model classification
                          </p>
                          <p
                            className={`mt-1 text-2xl font-semibold ${
                              prediction.prediction === "FAKE"
                                ? "text-rose-300"
                                : "text-emerald-300"
                            }`}
                          >
                            {prediction.prediction}
                          </p>
                        </div>
                        <div className="text-right">
                          <p className="text-[10px] uppercase tracking-[0.17em] text-slate-500">
                            Confidence
                          </p>
                          <p className="mt-1 text-xl font-medium text-white">
                            {percentage(prediction.confidence)}
                          </p>
                        </div>
                      </div>
                      <div className="mt-4 grid grid-cols-2 gap-3">
                        <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                          <p className="text-[10px] uppercase tracking-[0.15em] text-slate-500">
                            REAL probability
                          </p>
                          <p className="mt-1 text-lg font-medium text-slate-200">
                            {percentage(prediction.probabilities.real)}
                          </p>
                        </div>
                        <div className="rounded-xl border border-white/[0.06] bg-white/[0.02] p-3">
                          <p className="text-[10px] uppercase tracking-[0.15em] text-slate-500">
                            FAKE probability
                          </p>
                          <p className="mt-1 text-lg font-medium text-slate-200">
                            {percentage(prediction.probabilities.fake)}
                          </p>
                        </div>
                      </div>
                      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/[0.06] bg-white/[0.02] px-3 py-2.5 text-[11px]">
                        <span className="text-slate-400">
                          {prediction.model_name}
                        </span>
                        <span className="text-slate-500">
                          FAKE decision threshold{" "}
                          <span className="font-medium text-slate-300">
                            {percentage(prediction.decision_threshold)}
                          </span>
                        </span>
                      </div>
                      <div className="mt-4 flex items-start gap-2 rounded-xl border border-blue-300/10 bg-blue-300/[0.04] p-3 text-[11px] leading-5 text-slate-400">
                        <AlertCircle size={15} className="mt-0.5 shrink-0 text-blue-200" />
                        Grad-CAM indicates regions that influenced this prediction;
                        it is not definitive proof or exact forgery localization.
                      </div>
                    </div>
                  )}
                </div>
              </div>

              {prediction && (
                <div className="glass-panel mt-5 rounded-2xl p-5 sm:p-6">
                  <div className="flex flex-wrap items-end justify-between gap-3">
                    <div>
                      <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-violet-200/80">
                        Visual explanation
                      </p>
                      <h3 className="mt-2 text-base font-semibold text-white">
                        Grad-CAM activation map
                      </h3>
                    </div>
                    <button
                      type="button"
                      onClick={clearAnalysis}
                      className="focus-ring rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300 transition hover:bg-white/[0.05]"
                    >
                      Analyze another image
                    </button>
                  </div>
                  <div className="mt-4 overflow-hidden rounded-xl border border-white/[0.08] bg-black/20">
                    <Image
                      src={getExplanationUrl(prediction.explanation_url)}
                      alt="Original image, Grad-CAM heatmap, and overlay produced by the model"
                      width={1200}
                      height={520}
                      unoptimized
                      className="h-auto w-full"
                    />
                  </div>
                  <p className="mt-3 text-xs leading-5 text-slate-500">
                    Warmer colors indicate stronger influence on the selected
                    class score. The heatmap is an approximate model explanation,
                    not a pixel-accurate mask of manipulated content.
                  </p>
                </div>
              )}
            </section>

            <section id="how-it-works" className="mt-14 scroll-mt-8">
              <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-blue-200/75">
                Detection workflow
              </p>
              <h2 className="mt-2 text-xl font-semibold text-white">
                How the analysis works
              </h2>
              <p className="mt-3 max-w-2xl text-sm leading-6 text-slate-400">
                Choose a model and upload a facial image. The selected
                EfficientNet-B0 processes it using that model&apos;s own
                preprocessing and decision threshold. The result includes
                class probabilities and an approximate Grad-CAM explanation.
              </p>
              <div className="mt-5 grid gap-4 md:grid-cols-3">
                {[
                  {
                    title: "AI-based detection",
                    body: "Run local image inference with either the DeepGuard baseline or the combined-data model.",
                  },
                  {
                    title: "Grad-CAM explanations",
                    body: "Review image regions that influenced the selected model's class score; the heatmap is not a segmentation mask or proof of manipulation.",
                  },
                  {
                    title: "Reliability analysis",
                    body: "Review validation, test, dataset, and explainability experiment details separately on the evaluation page.",
                  },
                ].map((feature) => (
                  <article
                    key={feature.title}
                    className="glass-panel rounded-2xl p-5"
                  >
                    <h3 className="text-sm font-semibold text-slate-100">
                      {feature.title}
                    </h3>
                    <p className="mt-2 text-xs leading-5 text-slate-500">
                      {feature.body}
                    </p>
                  </article>
                ))}
              </div>
            </section>

            <footer className="mt-12 flex flex-col gap-2 border-t border-white/[0.06] pt-5 text-[10px] text-slate-600 sm:flex-row sm:items-center sm:justify-between">
              <span>VERITAS – Explainable Deepfake Detection System</span>
              <span>Model output is probabilistic and may be incorrect.</span>
            </footer>
          </div>
        </div>
      </div>
    </main>
  );
}
