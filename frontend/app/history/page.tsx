"use client";

import Image from "next/image";
import Link from "next/link";
import {
  AlertCircle,
  ArrowDown,
  ArrowUp,
  Clock3,
  FileImage,
  LoaderCircle,
  Search,
  ShieldAlert,
  Trash2,
  X,
} from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import {
  clearHistory,
  deleteHistoryRecord,
  getExplanationUrl,
  getHistory,
  getHistoryRecord,
  HistoryRecord,
} from "../../lib/api";

const PAGE_SIZE = 20;

function percentage(value: number): string {
  return `${(value * 100).toFixed(2)}%`;
}

function dateTime(value: string): string {
  const parsed = new Date(value);
  return Number.isNaN(parsed.getTime()) ? value : parsed.toLocaleString();
}

export default function HistoryPage() {
  const [records, setRecords] = useState<HistoryRecord[]>([]);
  const [selectedRecord, setSelectedRecord] = useState<HistoryRecord | null>(null);
  const [search, setSearch] = useState("");
  const [predictionFilter, setPredictionFilter] = useState<
    "REAL" | "FAKE" | ""
  >("");
  const [modelFilter, setModelFilter] = useState<
    "model_a" | "model_b" | ""
  >("");
  const [sort, setSort] = useState<"newest" | "oldest">("newest");
  const [offset, setOffset] = useState(0);
  const [total, setTotal] = useState(0);
  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [confirmClear, setConfirmClear] = useState(false);
  const [deleteTarget, setDeleteTarget] = useState<HistoryRecord | null>(null);
  const [busy, setBusy] = useState(false);

  const loadRecords = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const response = await getHistory({
        search,
        prediction: predictionFilter,
        modelId: modelFilter,
        sort,
        limit: PAGE_SIZE,
        offset,
      });
      setRecords(response.items);
      setTotal(response.total);
    } catch (reason) {
      setError(
        reason instanceof Error ? reason.message : "History could not be loaded.",
      );
    } finally {
      setLoading(false);
    }
  }, [modelFilter, offset, predictionFilter, search, sort]);

  useEffect(() => {
    const timer = window.setTimeout(() => void loadRecords(), 250);
    return () => window.clearTimeout(timer);
  }, [loadRecords]);

  const openRecord = async (record: HistoryRecord) => {
    setDetailLoading(true);
    setActionError(null);
    try {
      setSelectedRecord(await getHistoryRecord(record.id));
    } catch (reason) {
      setActionError(
        reason instanceof Error ? reason.message : "Record details could not be loaded.",
      );
    } finally {
      setDetailLoading(false);
    }
  };

  const confirmDelete = async () => {
    if (!deleteTarget) return;
    setBusy(true);
    setActionError(null);
    try {
      await deleteHistoryRecord(deleteTarget.id);
      setDeleteTarget(null);
      if (selectedRecord?.id === deleteTarget.id) setSelectedRecord(null);
      if (offset > 0 && records.length === 1) {
        setOffset((current) => Math.max(0, current - PAGE_SIZE));
      } else {
        await loadRecords();
      }
    } catch (reason) {
      setActionError(
        reason instanceof Error ? reason.message : "The record could not be deleted.",
      );
    } finally {
      setBusy(false);
    }
  };

  const confirmDeleteAll = async () => {
    setBusy(true);
    setActionError(null);
    try {
      await clearHistory();
      setConfirmClear(false);
      setSelectedRecord(null);
      setOffset(0);
      await loadRecords();
    } catch (reason) {
      setActionError(
        reason instanceof Error ? reason.message : "History could not be cleared.",
      );
    } finally {
      setBusy(false);
    }
  };

  const setFilter = <T extends string>(setter: (value: T) => void, value: T) => {
    setter(value);
    setOffset(0);
  };

  const pageNumber = Math.floor(offset / PAGE_SIZE) + 1;
  const pageCount = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <main className="min-h-screen">
      <div className="mx-auto max-w-[1320px] px-5 py-7 sm:px-8 lg:px-10">
        <header className="flex flex-wrap items-center justify-between gap-4 border-b border-white/[0.07] pb-5">
          <div>
            <p className="text-[10px] font-semibold uppercase tracking-[0.2em] text-blue-200/75">
              VERITAS · Detect. Explain. Verify.
            </p>
            <h1 className="mt-2 text-2xl font-semibold text-white sm:text-3xl">
              VERITAS – Explainable Deepfake Detection System
            </h1>
            <p className="mt-2 text-sm text-slate-400">
              Prediction history · Saved detection results and their Grad-CAM explanations.
            </p>
          </div>
          <nav className="flex flex-wrap gap-2">
            <Link
              href="/"
              className="focus-ring rounded-xl border border-white/10 px-3 py-2 text-xs text-slate-300 transition hover:bg-white/[0.05]"
            >
              New analysis
            </Link>
            <Link
              href="/evaluation"
              className="focus-ring rounded-xl border border-white/10 px-3 py-2 text-xs text-slate-300 transition hover:bg-white/[0.05]"
            >
              Evaluation
            </Link>
          </nav>
        </header>

        <div className="mt-6 flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="text-sm font-medium text-slate-200">
              {total.toLocaleString()} saved {total === 1 ? "analysis" : "analyses"}
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              Originals are not stored separately. A generated Grad-CAM panel
              contains the source image and is kept with its record until
              deletion.
            </p>
          </div>
          <button
            type="button"
            disabled={busy}
            onClick={() => setConfirmClear(true)}
            className="focus-ring inline-flex items-center gap-2 rounded-xl border border-rose-300/20 px-3 py-2 text-xs text-rose-200 transition hover:bg-rose-300/[0.07] disabled:cursor-not-allowed disabled:opacity-40"
          >
            <Trash2 size={14} />
            Clear history
          </button>
        </div>

        <section className="glass-panel mt-5 rounded-2xl p-4 sm:p-5">
          <div className="grid gap-3 md:grid-cols-[minmax(220px,1fr)_160px_180px_150px]">
            <label className="relative">
              <span className="sr-only">Search filename</span>
              <Search
                size={15}
                className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-slate-500"
              />
              <input
                type="search"
                value={search}
                onChange={(event) => setFilter(setSearch, event.target.value)}
                placeholder="Search filename…"
                className="focus-ring w-full rounded-xl border border-white/10 bg-black/20 py-2.5 pl-9 pr-3 text-xs text-slate-100 placeholder:text-slate-600"
              />
            </label>
            <label>
              <span className="sr-only">Filter prediction</span>
              <select
                value={predictionFilter}
                onChange={(event) =>
                  setFilter(
                    setPredictionFilter,
                    event.target.value as "REAL" | "FAKE" | "",
                  )
                }
                className="focus-ring w-full rounded-xl border border-white/10 bg-[#111522] px-3 py-2.5 text-xs text-slate-200"
              >
                <option value="">All predictions</option>
                <option value="REAL">REAL</option>
                <option value="FAKE">FAKE</option>
              </select>
            </label>
            <label>
              <span className="sr-only">Filter model</span>
              <select
                value={modelFilter}
                onChange={(event) =>
                  setFilter(
                    setModelFilter,
                    event.target.value as "model_a" | "model_b" | "",
                  )
                }
                className="focus-ring w-full rounded-xl border border-white/10 bg-[#111522] px-3 py-2.5 text-xs text-slate-200"
              >
                <option value="">All models</option>
                <option value="model_a">Model A · baseline</option>
                <option value="model_b">Model B · combined data</option>
              </select>
            </label>
            <button
              type="button"
              onClick={() =>
                setSort((current) => (current === "newest" ? "oldest" : "newest"))
              }
              className="focus-ring inline-flex items-center justify-center gap-2 rounded-xl border border-white/10 px-3 py-2.5 text-xs text-slate-300 transition hover:bg-white/[0.04]"
            >
              {sort === "newest" ? <ArrowDown size={14} /> : <ArrowUp size={14} />}
              {sort === "newest" ? "Newest first" : "Oldest first"}
            </button>
          </div>
        </section>

        {actionError && (
          <p
            role="alert"
            className="mt-4 rounded-xl border border-rose-300/20 bg-rose-300/[0.05] p-3 text-xs text-rose-200"
          >
            {actionError}
          </p>
        )}

        {error && (
          <div
            role="alert"
            className="mt-5 flex items-center gap-3 rounded-2xl border border-rose-300/20 bg-rose-300/[0.05] p-4 text-sm text-rose-200"
          >
            <AlertCircle size={17} />
            {error}
            <button
              type="button"
              onClick={() => void loadRecords()}
              className="ml-auto underline"
            >
              Retry
            </button>
          </div>
        )}

        <section className="mt-5 space-y-3" aria-live="polite">
          {loading && (
            <div className="glass-panel flex min-h-40 items-center justify-center gap-3 rounded-2xl text-sm text-slate-400">
              <LoaderCircle size={17} className="animate-spin" />
              Loading saved predictions…
            </div>
          )}
          {!loading && !error && records.length === 0 && (
            <div className="glass-panel flex min-h-64 flex-col items-center justify-center rounded-2xl px-6 text-center">
              <FileImage size={28} className="text-slate-600" />
              <h2 className="mt-4 text-sm font-medium text-slate-300">
                {search || predictionFilter || modelFilter
                  ? "No matching predictions"
                  : "No predictions yet"}
              </h2>
              <p className="mt-2 max-w-sm text-xs leading-5 text-slate-500">
                {search || predictionFilter || modelFilter
                  ? "Try changing the search or filters."
                  : "Completed image analyses will appear here. Generated explanation panels are kept with their records until deletion."}
              </p>
              {!search && !predictionFilter && !modelFilter && (
                <Link
                  href="/"
                  className="focus-ring mt-4 rounded-xl bg-blue-300 px-4 py-2 text-xs font-semibold text-slate-950"
                >
                  Analyze an image
                </Link>
              )}
            </div>
          )}
          {!loading &&
            records.map((record) => (
              <article
                key={record.id}
                className="glass-panel grid gap-4 rounded-2xl p-4 sm:grid-cols-[64px_minmax(0,1fr)_auto] sm:items-center"
              >
                <div className="relative h-16 w-16 overflow-hidden rounded-xl border border-white/10 bg-black/25">
                  {record.explanation_available && record.explanation_url ? (
                    <Image
  src={getExplanationUrl(record.explanation_url)}
  alt={`Preview of the analysis for ${record.filename}`}
  fill
  unoptimized
  sizes="64px"
  className="max-w-none object-cover object-left"
/>
                  ) : (
                    <div className="flex h-full items-center justify-center text-slate-600">
                      <FileImage size={20} />
                    </div>
                  )}
                </div>
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <h2 className="max-w-full truncate text-sm font-medium text-slate-100">
                      {record.filename}
                    </h2>
                    <span
                      className={`rounded-full border px-2 py-0.5 text-[10px] font-medium ${
                        record.prediction === "FAKE"
                          ? "border-rose-300/20 bg-rose-300/[0.06] text-rose-200"
                          : "border-emerald-300/20 bg-emerald-300/[0.06] text-emerald-200"
                      }`}
                    >
                      {record.prediction}
                    </span>
                  </div>
                  <div className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-500">
                    <span>{record.model_name}</span>
                    <span>Confidence {percentage(record.confidence)}</span>
                    <span>Threshold {percentage(record.decision_threshold)}</span>
                    <span className="inline-flex items-center gap-1">
                      <Clock3 size={12} />
                      {dateTime(record.analyzed_at)}
                    </span>
                    <span>{record.processing_time_ms.toFixed(0)} ms</span>
                    <span
                      className={
                        record.explanation_available
                          ? "text-emerald-300"
                          : "text-amber-300"
                      }
                    >
                      {record.explanation_available
                        ? "Grad-CAM available"
                        : "Grad-CAM unavailable"}
                    </span>
                  </div>
                </div>
                <div className="flex gap-2 sm:flex-col">
                  <button
                    type="button"
                    onClick={() => void openRecord(record)}
                    className="focus-ring flex-1 rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-200 transition hover:bg-white/[0.05] sm:flex-none"
                  >
                    View details
                  </button>
                  <button
                    type="button"
                    aria-label={`Delete ${record.filename} from history`}
                    onClick={() => setDeleteTarget(record)}
                    className="focus-ring rounded-lg border border-rose-300/15 px-3 py-2 text-rose-200 transition hover:bg-rose-300/[0.07]"
                  >
                    <Trash2 size={14} />
                  </button>
                </div>
              </article>
            ))}
        </section>

        {!loading && total > PAGE_SIZE && (
          <div className="mt-5 flex items-center justify-between rounded-xl border border-white/[0.07] px-4 py-3 text-xs text-slate-400">
            <span>
              Showing {offset + 1}–{Math.min(offset + PAGE_SIZE, total)} of{" "}
              {total}
            </span>
            <div className="flex items-center gap-2">
              <button
                type="button"
                disabled={offset === 0}
                onClick={() => setOffset((current) => Math.max(0, current - PAGE_SIZE))}
                className="focus-ring rounded-lg border border-white/10 px-3 py-1.5 disabled:opacity-40"
              >
                Previous
              </button>
              <span>
                {pageNumber} / {pageCount}
              </span>
              <button
                type="button"
                disabled={offset + PAGE_SIZE >= total}
                onClick={() => setOffset((current) => current + PAGE_SIZE)}
                className="focus-ring rounded-lg border border-white/10 px-3 py-1.5 disabled:opacity-40"
              >
                Next
              </button>
            </div>
          </div>
        )}
      </div>

      {(confirmClear || deleteTarget || selectedRecord || detailLoading) && (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          role="presentation"
          onMouseDown={(event) => {
            if (event.target === event.currentTarget && !busy) {
              setConfirmClear(false);
              setDeleteTarget(null);
              setSelectedRecord(null);
            }
          }}
        >
          {confirmClear || deleteTarget ? (
            <section
              role="dialog"
              aria-modal="true"
              aria-labelledby="confirm-title"
              className="glass-panel w-full max-w-md rounded-2xl p-5"
            >
              <div className="flex items-start gap-3">
                <span className="rounded-xl bg-rose-300/10 p-2 text-rose-200">
                  <ShieldAlert size={18} />
                </span>
                <div>
                  <h2 id="confirm-title" className="text-sm font-semibold text-white">
                    {confirmClear ? "Clear all prediction history?" : "Delete this prediction?"}
                  </h2>
                  <p className="mt-2 text-xs leading-5 text-slate-400">
                    {confirmClear
                      ? "This permanently removes all saved prediction records and their generated Grad-CAM files."
                      : `This permanently removes the record for ${deleteTarget?.filename} and its generated Grad-CAM file.`}
                  </p>
                </div>
              </div>
              <div className="mt-5 flex justify-end gap-2">
                <button
                  type="button"
                  disabled={busy}
                  onClick={() => {
                    setConfirmClear(false);
                    setDeleteTarget(null);
                  }}
                  className="focus-ring rounded-lg border border-white/10 px-3 py-2 text-xs text-slate-300"
                >
                  Cancel
                </button>
                <button
                  type="button"
                  disabled={busy}
                  onClick={() =>
                    confirmClear ? void confirmDeleteAll() : void confirmDelete()
                  }
                  className="focus-ring rounded-lg bg-rose-400 px-3 py-2 text-xs font-semibold text-slate-950 disabled:opacity-50"
                >
                  {busy ? "Deleting…" : "Delete"}
                </button>
              </div>
            </section>
          ) : detailLoading ? (
            <div className="glass-panel flex items-center gap-3 rounded-2xl p-6 text-sm text-slate-300">
              <LoaderCircle size={17} className="animate-spin" />
              Loading prediction details…
            </div>
          ) : selectedRecord ? (
            <section
              role="dialog"
              aria-modal="true"
              aria-labelledby="detail-title"
              className="glass-panel max-h-[92vh] w-full max-w-3xl overflow-y-auto rounded-2xl p-5 sm:p-6"
            >
              <div className="flex items-start justify-between gap-4">
                <div className="min-w-0">
                  <p className="text-[10px] uppercase tracking-[0.16em] text-blue-200/75">
                    Saved analysis
                  </p>
                  <h2
                    id="detail-title"
                    className="mt-2 truncate text-lg font-semibold text-white"
                  >
                    {selectedRecord.filename}
                  </h2>
                </div>
                <button
                  type="button"
                  aria-label="Close prediction details"
                  onClick={() => setSelectedRecord(null)}
                  className="focus-ring rounded-lg p-2 text-slate-400 hover:bg-white/[0.06]"
                >
                  <X size={17} />
                </button>
              </div>
              <div className="mt-5 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
                <Detail label="Prediction" value={selectedRecord.prediction} />
                <Detail label="Confidence" value={percentage(selectedRecord.confidence)} />
                <Detail label="Selected model" value={selectedRecord.model_name} />
                <Detail
                  label="REAL probability"
                  value={percentage(selectedRecord.probabilities.real)}
                />
                <Detail
                  label="FAKE probability"
                  value={percentage(selectedRecord.probabilities.fake)}
                />
                <Detail
                  label="Decision threshold"
                  value={percentage(selectedRecord.decision_threshold)}
                />
                <Detail
                  label="Analyzed at"
                  value={dateTime(selectedRecord.analyzed_at)}
                />
                <Detail
                  label="Processing time"
                  value={`${selectedRecord.processing_time_ms.toFixed(2)} ms`}
                />
                <Detail
                  label="Grad-CAM"
                  value={
                    selectedRecord.explanation_available
                      ? "Available"
                      : "Unavailable (file missing or not retained)"
                  }
                />
              </div>
              {selectedRecord.explanation_available &&
              selectedRecord.explanation_url ? (
                <div className="mt-5">
                  <h3 className="text-xs font-medium text-slate-200">
                    Grad-CAM visualization
                  </h3>
                  <Image
                    src={getExplanationUrl(selectedRecord.explanation_url)}
                    alt="Source image, Grad-CAM heatmap, and overlay from this prediction"
                    width={1200}
                    height={520}
                    unoptimized
                    className="mt-3 h-auto w-full rounded-xl border border-white/10"
                  />
                  <p className="mt-2 text-[11px] leading-5 text-slate-500">
                    Grad-CAM shows regions that influenced the class score. It
                    is not proof of manipulation or a precise segmentation mask.
                  </p>
                </div>
              ) : (
                <p className="mt-5 rounded-xl border border-dashed border-white/10 p-4 text-xs text-slate-500">
                  This explanation file is unavailable. The prediction record
                  and probabilities are still available.
                </p>
              )}
            </section>
          ) : null}
        </div>
      )}
    </main>
  );
}

function Detail({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-xl border border-white/[0.07] bg-black/15 p-3">
      <p className="text-[10px] uppercase tracking-[0.12em] text-slate-500">
        {label}
      </p>
      <p className="mt-1.5 break-words text-xs font-medium text-slate-200">
        {value}
      </p>
    </div>
  );
}
