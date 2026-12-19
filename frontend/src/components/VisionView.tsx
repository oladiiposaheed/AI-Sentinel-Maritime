'use client';

import React, { useEffect, useState } from 'react';
import MarkdownMessage from '@/components/MarkdownMessage';
import {
  NimasaEmblem,
  NigeriaEmblem,
  SentinelBrandLogo,
} from '@/components/MaritimeLogos';
import {
  VisionInspectionResult,
  inspectVesselImage,
} from '@/lib/visionClient';

const VESSEL_CLASSES = [
  'tanker',
  'cargo_ship',
  'container_ship',
  'offshore_supply_vessel',
  'tug',
  'bulk_carrier',
  'passenger_vessel',
  'fishing_vessel',
];

const QUESTION_PRESETS = [
  {
    label: 'Cabotage & safety obligations',
    query: 'What cabotage and safety requirements apply to this detected vessel?',
  },
  {
    label: 'Ownership, crew & build rules',
    query: 'What are the ownership, crewing, and vessel-building requirements for Cabotage registration?',
  },
  {
    label: 'Waiver & tariff conditions',
    query: 'What waiver conditions and tariffs apply if this vessel is foreign-owned or foreign-built?',
  },
  {
    label: 'Required on-board certificates',
    query: 'What registration documents and certificates must be carried on board this vessel?',
  },
  {
    label: 'Penalties & detention rules',
    query: 'What penalties and detention rules apply for operating without compliance in Nigerian waters?',
  },
];

export default function VisionView() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [vesselClass, setVesselClass] = useState<string>('tanker');
  const [modelConfidence, setModelConfidence] = useState<number | null>(null);
  const [streamId, setStreamId] = useState<string>('');
  const [selectedPreset, setSelectedPreset] = useState<string>(QUESTION_PRESETS[0].query);
  const [question, setQuestion] = useState<string>(QUESTION_PRESETS[0].query);
  const [loading, setLoading] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [result, setResult] = useState<VisionInspectionResult | null>(null);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0] ?? null;
    setSelectedFile(file);
    setModelConfidence(null);
    setErrorMsg(null);
    if (file) {
      setStreamId(file.name);
    }
  };

  const handlePresetChange = (e: React.ChangeEvent<HTMLSelectElement>) => {
    const nextQuery = e.target.value;
    setSelectedPreset(nextQuery);
    setQuestion(nextQuery);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setErrorMsg(null);

    if (!selectedFile) {
      setErrorMsg('Select a vessel image first.');
      return;
    }

    setLoading(true);
    try {
      const inspection = await inspectVesselImage({
        file: selectedFile,
        vesselClass,
        streamId: streamId || selectedFile.name,
        question,
      });

      setResult(inspection);
      setModelConfidence(inspection.confidence);
      if (inspection.detectedClass) {
        setVesselClass(inspection.detectedClass);
      }
    } catch (err) {
      setModelConfidence(null);
      setErrorMsg(err instanceof Error ? err.message : 'Detection request failed.');
    } finally {
      setLoading(false);
    }
  };

  const confidenceDisplay =
    modelConfidence !== null && Number.isFinite(modelConfidence)
      ? modelConfidence.toFixed(2)
      : '--';

  return (
    <div className="mx-auto flex w-full max-w-xl flex-col gap-2 rounded-2xl border border-cyan-500/25 bg-[#06131F] p-2.5 text-slate-100 shadow-2xl">
      <div className="flex items-center justify-between gap-2 border-b border-slate-800/80 pb-2">
        <div className="flex items-center gap-2">
          <SentinelBrandLogo className="h-6 w-6 shrink-0" />
          <div className="leading-tight">
            <div className="flex items-center gap-1.5">
              <span className="text-xs font-bold text-white">Sentinel</span>
              <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase text-cyan-200">
                Vessel Vision
              </span>
            </div>
            <p className="text-[10px] text-slate-400">Detection &amp; Compliance</p>
          </div>
        </div>

        <div className="flex items-center gap-1">
          <span className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-[#091D2E] px-1.5 py-0.5 text-[9px] font-semibold text-sky-200">
            <NimasaEmblem className="h-3 w-3" />
            NIMASA
          </span>
          <span className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-[#091D2E] px-1.5 py-0.5 text-[9px] font-semibold text-emerald-200">
            <NigeriaEmblem className="h-2.5 w-4" />
            NG
          </span>
        </div>
      </div>

      <form
        onSubmit={handleSubmit}
        className="space-y-2 rounded-xl border border-slate-800/80 bg-[#081927] p-2.5"
      >
        <div className="flex items-center gap-2">
          <input
            type="file"
            accept="image/*"
            onChange={handleFileChange}
            className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-[#05101A] px-2 py-1 text-[11px] text-slate-200 file:mr-2 file:rounded file:border-0 file:bg-cyan-500/20 file:px-2 file:py-0.5 file:text-[10px] file:font-semibold file:text-cyan-200"
          />
          {previewUrl && (
            <img
              src={previewUrl}
              alt="Preview"
              className="h-9 w-14 shrink-0 rounded border border-slate-700 object-cover"
            />
          )}
        </div>

        <div className="grid grid-cols-3 gap-1.5">
          <select
            value={vesselClass}
            onChange={(e) => setVesselClass(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#05101A] px-2 py-1 text-[11px] text-white focus:border-cyan-400 focus:outline-none"
          >
            {VESSEL_CLASSES.map((cls) => (
              <option key={cls} value={cls}>
                {cls}
              </option>
            ))}
          </select>

          <input
            type="text"
            value={streamId}
            onChange={(e) => setStreamId(e.target.value)}
            placeholder="File / Stream ID"
            className="rounded-lg border border-slate-700 bg-[#05101A] px-2 py-1 text-[11px] text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
          />

          <div className="flex items-center justify-between rounded-lg border border-slate-700/80 bg-[#05101A] px-2 py-1 text-[11px]">
            <span className="font-bold text-emerald-300">{confidenceDisplay}</span>
            <span className="text-[9px] uppercase text-slate-400">
              {modelConfidence !== null ? 'Detected' : 'Ready'}
            </span>
          </div>
        </div>

        <select
          aria-label="Compliance Question Preset"
          value={selectedPreset}
          onChange={handlePresetChange}
          className="w-full rounded-lg border border-slate-700 bg-[#05101A] px-2 py-1 text-[11px] text-cyan-100 focus:border-cyan-400 focus:outline-none"
        >
          {QUESTION_PRESETS.map((preset) => (
            <option key={preset.label} value={preset.query}>
              Preset: {preset.label}
            </option>
          ))}
        </select>

        <div className="flex gap-1.5">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Compliance question (blank = detection only)"
            className="min-w-0 flex-1 rounded-lg border border-slate-700 bg-[#05101A] px-2 py-1 text-[11px] text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
          />
          <button
            type="submit"
            disabled={loading}
            className="shrink-0 rounded-lg bg-cyan-400 px-3 py-1 text-[11px] font-bold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-50"
          >
            {loading ? '...' : 'Verify'}
          </button>
        </div>

        {errorMsg && (
          <div className="rounded-lg border border-rose-500/40 bg-rose-950/50 px-2 py-1 text-[11px] text-rose-200">
            {errorMsg}
          </div>
        )}
      </form>

      <div className="max-h-56 space-y-1.5 overflow-y-auto rounded-xl border border-slate-800/80 bg-[#071624] p-2.5">
        <div className="flex items-center justify-between gap-1.5 border-b border-slate-800 pb-1 text-[10px]">
          <span className="font-bold uppercase tracking-wider text-cyan-200">
            Compliance Briefing
          </span>
          <div className="flex items-center gap-1">
            <span className="rounded bg-[#0B2338] px-1.5 py-0.5 font-semibold text-emerald-300">
              {confidenceDisplay}
            </span>
            <span className="rounded bg-[#0B2338] px-1.5 py-0.5 font-semibold text-cyan-200">
              {result?.detectedClass || vesselClass}
            </span>
            <span className="rounded bg-[#0B2338] px-1.5 py-0.5 text-slate-300">
              {result ? `${result.detections.length} box` : '—'}
            </span>
          </div>
        </div>

        {!result ? (
          <p className="text-[11px] text-slate-400">
            Select an image, pick a question preset, and click Verify.
          </p>
        ) : (
          <div className="space-y-1.5 text-xs">
            <div className="text-[10px] text-emerald-300">
              {result.grounded ? `Grounded • ${result.chunksCount} passages` : 'Summary'}
            </div>
            <MarkdownMessage content={result.briefing} />
            {result.sources.length > 0 && (
              <div className="flex flex-wrap gap-1 border-t border-slate-800/80 pt-1">
                {result.sources.map((src, idx) => (
                  <span
                    key={`${src}-${idx}`}
                    className="rounded border border-cyan-500/25 bg-cyan-500/10 px-1.5 py-0.5 text-[9px] text-cyan-200"
                  >
                    {src}
                  </span>
                ))}
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );
}