'use client';

import React, { useEffect, useRef, useState } from 'react';
import MarkdownMessage from '@/components/MarkdownMessage';
import {
  NimasaEmblem,
  NigeriaEmblem,
  SentinelBrandLogo,
} from '@/components/MaritimeLogos';

interface BriefTurn {
  id: string;
  role: 'officer' | 'agent';
  text: string;
  grounded?: boolean;
  chunksCount?: number;
  sources?: string[];
}

function extractSources(data: Record<string, unknown>): string[] {
  const labels: string[] = [];
  const seen = new Set<string>();

  const pushLabel = (doc?: unknown, page?: unknown, raw?: unknown) => {
    const docName = typeof doc === 'string' && doc.trim() ? doc.trim() : '';
    const pageStr =
      typeof page === 'number' && Number.isFinite(page)
        ? `p.${page}`
        : typeof page === 'string' && page.trim()
        ? page.trim()
        : '';

    let formatted = '';
    if (docName && pageStr) {
      formatted = `(${docName}, ${pageStr})`;
    } else if (docName) {
      formatted = `(${docName})`;
    } else if (typeof raw === 'string' && raw.trim() && !raw.includes('undefined')) {
      formatted = raw.trim().startsWith('(') ? raw.trim() : `(${raw.trim()})`;
    }

    if (formatted && !seen.has(formatted)) {
      seen.add(formatted);
      labels.push(formatted);
    }
  };

  for (const key of ['citations', 'chunks', 'sources']) {
    const arr = data[key];
    if (Array.isArray(arr) && arr.length > 0) {
      for (const item of arr) {
        if (item && typeof item === 'object') {
          const obj = item as Record<string, unknown>;
          pushLabel(
            obj.source_pdf ?? obj.source ?? obj.source_name ?? obj.filename ?? obj.doc_id,
            obj.page_number ?? obj.page
          );
        } else {
          pushLabel(undefined, undefined, item);
        }
      }
      if (labels.length > 0) break;
    }
  }

  return labels;
}

export default function MaritimeBriefView() {
  const [input, setInput] = useState<string>('');
  const [sending, setSending] = useState<boolean>(false);
  const [turns, setTurns] = useState<BriefTurn[]>([
    {
      id: 'brief-welcome',
      role: 'agent',
      text: 'Hello Officer, I am NIMASA ChatBot. Ask any question on Cabotage, NIMASA, or Merchant Shipping compliance.',
    },
  ]);

  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [turns.length]);

  const sendQuestion = async (promptText: string) => {
    const trimmed = promptText.trim();
    if (!trimmed || sending) return;

    setSending(true);
    setInput('');

    setTurns((prev) => [
      ...prev,
      { id: `u-${Date.now()}`, role: 'officer', text: trimmed },
    ]);

    try {
      // 🚨 CHANGED top_k from 3 to 5
      const payloads: Array<Record<string, unknown>> = [
        { query: trimmed, top_k: 5 },
        { question: trimmed, top_k: 5 },
      ];

      let res: Response | null = null;
      for (const payload of payloads) {
        res = await fetch('http://127.0.0.1:8001/api/compliance/query', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(payload),
        });
        if (res.status !== 422) break;
      }

      if (!res || !res.ok) {
        throw new Error(`HTTP ${res?.status ?? 'ERR'}`);
      }

      const data = (await res.json()) as Record<string, unknown>;
      const answer =
        typeof data.answer === 'string' && data.answer.trim()
          ? data.answer.trim()
          : 'No relevant compliance passage was found for that question.';

      const chunksCount = Array.isArray(data.chunks)
        ? data.chunks.length
        : typeof data.retrieved_chunks === 'number'
        ? data.retrieved_chunks
        : 0;

      // 🚨 CHECK FOR "NO INFO" ANSWER TO HIDE CITATIONS
      const noInfoPhrases = ["do not contain", "do not specify", "not provided", "not mentioned", "does not contain", "does not specify"];
      const isNoInfo = noInfoPhrases.some(p => answer.toLowerCase().includes(p));
      const extractedSources = isNoInfo ? [] : extractSources(data);

      setTurns((prev) => [
        ...prev,
        {
          id: `a-${Date.now() + 1}`,
          role: 'agent',
          text: answer,
          grounded: data.grounded !== false && !isNoInfo,
          chunksCount: isNoInfo ? 0 : chunksCount,
          sources: extractedSources,
        },
      ]);
    } catch (err) {
      const detail = err instanceof Error ? err.message : 'Service unavailable';
      setTurns((prev) => [
        ...prev,
        {
          id: `e-${Date.now() + 1}`,
          role: 'agent',
          text: `Unable to retrieve compliance response (${detail}).`,
          grounded: false,
        },
      ]);
    } finally {
      setSending(false);
    }
  };

  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    void sendQuestion(input);
  };

  return (
    <div className="mx-auto flex h-[520px] max-h-[74vh] w-full max-w-xl flex-col gap-2 overflow-hidden rounded-2xl border border-cyan-500/25 bg-[#06131F] p-2.5 text-slate-100 shadow-2xl">
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-800/80 pb-2">
        <div className="flex items-center gap-2">
          <SentinelBrandLogo className="h-6 w-6 shrink-0" />
          <div className="leading-tight">
            <div className="flex items-center gap-1.5">
              <span className="text-xs font-bold text-white">Sentinel</span>
              <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase text-cyan-200">
                NIMASA ChatBot
              </span>
            </div>
            <p className="text-[10px] text-slate-400">Regulatory Q&amp;A</p>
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

      <div className="min-h-0 flex-1 space-y-2 overflow-y-auto rounded-xl border border-slate-800/80 bg-[#071624] p-2.5">
        {turns.map((turn) => (
          <div
            key={turn.id}
            className={`rounded-xl border p-2 ${
              turn.role === 'officer'
                ? 'ml-auto max-w-[88%] border-cyan-700/45 bg-[#0B2338]'
                : 'mr-auto max-w-[96%] border-teal-800/45 bg-[#081E2B]'
            }`}
          >
            <div className="mb-0.5 flex items-center justify-between gap-2 text-[9px]">
              <span className="font-bold uppercase tracking-wider text-teal-200">
                {turn.role === 'officer' ? 'Officer' : 'NIMASA ChatBot'}
              </span>
              {turn.role === 'agent' && turn.grounded && (
                <span className="text-emerald-300">
                  Grounded • {turn.chunksCount ?? 5} passages
                </span>
              )}
            </div>

            <MarkdownMessage content={turn.text} />

            {turn.sources && turn.sources.length > 0 && (
              <div className="mt-1.5 flex flex-wrap gap-1 border-t border-slate-800/80 pt-1">
                {turn.sources.map((src, idx) => (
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
        ))}
        <div ref={bottomRef} />
      </div>

      <form onSubmit={handleFormSubmit} className="flex shrink-0 items-center gap-1.5">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask NIMASA ChatBot..."
          className="min-w-0 flex-1 rounded-xl border border-slate-700 bg-[#081927] px-2.5 py-1.5 text-xs text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
        />
        <button
          type="submit"
          disabled={sending || !input.trim()}
          className="rounded-xl bg-cyan-400 px-3 py-1.5 text-xs font-bold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-60"
        >
          {sending ? 'Thinking...' : 'Ask'}
        </button>
      </form>
    </div>
  );
}