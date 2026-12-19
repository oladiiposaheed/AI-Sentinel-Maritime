'use client';

import React, { useEffect, useState } from 'react';
import MarkdownMessage from '@/components/MarkdownMessage';
import {
  ComplianceResult,
  detectVesselCompliance,
  fetchHealth,
  fetchVoiceConfig,
  HealthResponse,
  VoiceConfigResponse,
} from '@/lib/sentinelApi';

const VESSEL_CLASSES = [
  'tanker',
  'cargo_vessel',
  'offshore_supply',
  'supply_vessel',
  'fishing_trawler',
  'tug_barge',
] as const;

function stripInlineCitations(text: string): string {
  return text
    .replace(/【[^】]+】/g, '')
    .replace(/\s*\((?:[^()\n]*\.pdf[^()\n]*,?\s*p\.?\s*(?:\d+|n\/a)|Passage\s*\d+)\)/gi, '')
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/\n{3,}/g, '\n\n')
    .trim();
}

export function ComputerVisionView() {
  const [vesselClass, setVesselClass] = useState<string>('tanker');
  const [confidence, setConfidence] = useState<number>(0.94);
  const [imageName, setImageName] = useState<string>('apapa_channel_feed_04.jpg');
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [question, setQuestion] = useState<string>(
    'What cabotage and safety requirements apply to this detected vessel?'
  );
  const [busy, setBusy] = useState<boolean>(false);
  const [status, setStatus] = useState<string>('Ready for image upload or telemetry.');
  const [detectorBackend, setDetectorBackend] = useState<string | null>(null);
  const [detectedVessel, setDetectedVessel] = useState<string | null>(null);
  const [detectedConfidence, setDetectedConfidence] = useState<number | null>(null);
  const [result, setResult] = useState<ComplianceResult | null>(null);

  function handleFileChange(e: React.ChangeEvent<HTMLInputElement>) {
    const file = e.target.files?.[0] || null;
    setSelectedFile(file);
    if (file) {
      setImageName(file.name);
      setStatus(`Selected ${file.name} (${Math.max(1, Math.round(file.size / 1024))} KB).`);
    }
  }

  async function handleRunDetection(e: React.FormEvent) {
    e.preventDefault();
    if (busy) return;
    setBusy(true);
    setStatus('Running detection & compliance check...');
    try {
      const normalizedQuestion = question.trim() || null;
      const res = await detectVesselCompliance({
        vessel_class: vesselClass,
        confidence,
        image_name: imageName.trim() || null,
        question: normalizedQuestion,
        top_k: 3,
        file: selectedFile,
      });
      const backendName = res.detector_backend || 'metadata_override';
      setDetectorBackend(backendName);
      setDetectedVessel(res.vessel_class);
      setDetectedConfidence(res.confidence);
      setVesselClass(res.vessel_class);
      setConfidence(res.confidence);
      setResult(
        res.compliance
          ? { ...res.compliance, answer: stripInlineCitations(res.compliance.answer || '') }
          : null
      );
      setStatus(
        normalizedQuestion
          ? `Detected ${res.vessel_class} via ${backendName}.`
          : `Detection-only complete for ${res.vessel_class} via ${backendName}.`
      );
    } catch (err) {
      setStatus(err instanceof Error ? err.message : 'Detection failed');
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="mx-auto grid h-full min-h-0 w-full max-w-3xl grid-cols-1 gap-2.5 md:grid-cols-12">
      <form
        onSubmit={handleRunDetection}
        className="space-y-2 rounded-2xl border border-cyan-800/50 bg-[#091829]/95 p-3 shadow-xl md:col-span-5"
      >
        <h2 className="text-xs font-extrabold uppercase tracking-wider text-cyan-200">
          CV Telemetry &amp; Upload
        </h2>

        <div>
          <label className="mb-0.5 block text-[10px] font-bold uppercase tracking-wider text-slate-400">
            Vessel Image
          </label>
          <input
            type="file"
            accept="image/*"
            onChange={handleFileChange}
            className="w-full rounded-lg border border-slate-700 bg-[#06111e] px-2 py-1 text-[11px] text-slate-300"
          />
        </div>

        <div className="grid grid-cols-2 gap-2">
          <div>
            <label className="mb-0.5 block text-[10px] font-bold uppercase tracking-wider text-slate-400">
              Class
            </label>
            <select
              value={vesselClass}
              onChange={(e) => setVesselClass(e.target.value)}
              className="w-full rounded-lg border border-slate-700 bg-[#06111e] px-2 py-1 text-xs text-white"
            >
              {VESSEL_CLASSES.map((vc) => (
                <option key={vc} value={vc}>
                  {vc}
                </option>
              ))}
            </select>
          </div>
          <div>
            <label className="mb-0.5 block text-[10px] font-bold uppercase tracking-wider text-slate-400">
              Confidence
            </label>
            <input
              type="number"
              step="0.01"
              min={0}
              max={1}
              value={confidence}
              onChange={(e) => setConfidence(Number(e.target.value))}
              className="w-full rounded-lg border border-slate-700 bg-[#06111e] px-2 py-1 text-xs text-white"
            />
          </div>
        </div>

        <div>
          <label className="mb-0.5 block text-[10px] font-bold uppercase tracking-wider text-slate-400">
            Stream / File ID
          </label>
          <input
            type="text"
            value={imageName}
            onChange={(e) => setImageName(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-[#06111e] px-2.5 py-1 text-xs text-white"
          />
        </div>

        <div>
          <label className="mb-0.5 block text-[10px] font-bold uppercase tracking-wider text-slate-400">
            Compliance Question (blank = detection-only)
          </label>
          <textarea
            rows={2}
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            className="w-full rounded-lg border border-slate-700 bg-[#06111e] px-2.5 py-1 text-xs text-white"
          />
        </div>

        <button
          type="submit"
          disabled={busy}
          className="w-full rounded-xl bg-cyan-400 py-2 text-xs font-extrabold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-50"
        >
          {busy ? 'Thinking' : 'Detect & Verify'}
        </button>

        <p className="truncate text-[10px] text-slate-400">{status}</p>
      </form>

      <section className="flex min-h-0 flex-col gap-2 rounded-2xl border border-cyan-800/50 bg-[#091829]/95 p-3 shadow-xl md:col-span-7">
        <div className="flex shrink-0 flex-wrap items-center justify-between gap-1.5">
          <h2 className="text-xs font-extrabold uppercase tracking-wider text-cyan-200">
            Compliance Briefing
          </h2>
          <div className="flex flex-wrap items-center gap-1 text-[10px]">
            <span className="rounded-full border border-cyan-500/40 bg-cyan-500/15 px-2 py-0.5 font-mono text-cyan-200">
              {detectorBackend ?? '--'}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-800 px-2 py-0.5 text-slate-200">
              {detectedVessel ?? vesselClass}
            </span>
            <span className="rounded-full border border-slate-700 bg-slate-800 px-2 py-0.5 text-slate-200">
              {detectedConfidence !== null ? `${Math.round(detectedConfidence * 100)}%` : '--'}
            </span>
          </div>
        </div>

        <div className="min-h-0 flex-1 overflow-y-auto rounded-xl border border-slate-800/90 bg-[#06111e]/90 p-3">
          {result?.answer ? (
            <MarkdownMessage content={result.answer} />
          ) : detectedVessel !== null ? (
            <p className="text-xs text-slate-300">
              Detection-only mode completed for{' '}
              <span className="font-mono text-cyan-200">{detectedVessel}</span>. Enter a compliance
              question to retrieve Cabotage and maritime obligations.
            </p>
          ) : (
            <p className="text-xs text-slate-400">
              Upload an image or click Detect &amp; Verify to inspect the detector backend and
              applicable compliance obligations.
            </p>
          )}
        </div>

        {result?.citations && result.citations.length > 0 && (
          <div className="shrink-0 border-t border-slate-800/80 pt-1.5">
            <div className="mb-1 text-[10px] font-bold uppercase tracking-wider text-slate-400">
              Sources
            </div>
            <div className="flex flex-wrap gap-1">
              {result.citations.map((c, idx) => (
                <span
                  key={`${c}-${idx}`}
                  className="rounded border border-cyan-500/25 bg-cyan-500/10 px-1.5 py-0.5 text-[10px] text-cyan-200"
                >
                  {c}
                </span>
              ))}
            </div>
          </div>
        )}
      </section>
    </div>
  );
}

export function SystemStatusView() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [voiceCfg, setVoiceCfg] = useState<VoiceConfigResponse | null>(null);
  const [errMsg, setErrMsg] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    async function load() {
      try {
        const [h, v] = await Promise.all([fetchHealth(), fetchVoiceConfig()]);
        if (active) {
          setHealth(h);
          setVoiceCfg(v);
        }
      } catch (err) {
        if (active) {
          setErrMsg(err instanceof Error ? err.message : 'Unable to fetch status');
        }
      }
    }
    load();
    return () => {
      active = false;
    };
  }, []);

  return (
    <div className="mx-auto grid w-full max-w-3xl grid-cols-1 gap-2.5 md:grid-cols-2">
      <div className="space-y-2 rounded-2xl border border-cyan-800/50 bg-[#091829]/95 p-3.5 shadow-xl">
        <h2 className="text-xs font-extrabold uppercase tracking-wider text-cyan-200">
          Backend &amp; Index Health
        </h2>
        {errMsg && <p className="text-xs text-rose-400">{errMsg}</p>}
        <dl className="space-y-1.5 text-xs">
          <div className="flex justify-between border-b border-slate-800 pb-1.5">
            <dt className="text-slate-400">Service</dt>
            <dd className="font-mono text-cyan-200">{health?.service ?? '--'}</dd>
          </div>
          <div className="flex justify-between border-b border-slate-800 pb-1.5">
            <dt className="text-slate-400">Port</dt>
            <dd className="font-mono text-cyan-200">{health?.port ?? 8001}</dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-slate-400">FAISS Index Ready</dt>
            <dd className="font-mono text-emerald-300">
              {health ? String(health.index_exists) : '--'}
            </dd>
          </div>
        </dl>
      </div>

      <div className="space-y-2 rounded-2xl border border-cyan-800/50 bg-[#091829]/95 p-3.5 shadow-xl">
        <h2 className="text-xs font-extrabold uppercase tracking-wider text-cyan-200">
          Voice &amp; LiveKit
        </h2>
        <dl className="space-y-1.5 text-xs">
          <div className="flex justify-between border-b border-slate-800 pb-1.5">
            <dt className="text-slate-400">STT / TTS Stack</dt>
            <dd className="text-cyan-200">Deepgram + Whisper Fallback</dd>
          </div>
          <div className="flex justify-between border-b border-slate-800 pb-1.5">
            <dt className="text-slate-400">LiveKit Configured</dt>
            <dd className="font-mono text-emerald-300">
              {voiceCfg ? String(voiceCfg.livekit_configured) : '--'}
            </dd>
          </div>
          <div className="flex justify-between">
            <dt className="text-slate-400">LiveKit URL</dt>
            <dd className="max-w-[180px] truncate font-mono text-slate-300">
              {voiceCfg?.livekit_url || '--'}
            </dd>
          </div>
        </dl>
      </div>
    </div>
  );
}