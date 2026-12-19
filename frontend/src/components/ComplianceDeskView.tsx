'use client';

import React, { useEffect, useRef, useState } from 'react';
import MarkdownMessage from '@/components/MarkdownMessage';
import {
  NimasaEmblem,
  NigeriaEmblem,
  SentinelBrandLogo,
} from '@/components/MaritimeLogos';

interface ChatTurn {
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

  if (Array.isArray(data.citations)) {
    for (const c of data.citations) {
      if (c && typeof c === 'object') {
        const obj = c as Record<string, unknown>;
        pushLabel(obj.source_pdf ?? obj.source ?? obj.filename, obj.page_number ?? obj.page);
      } else {
        pushLabel(undefined, undefined, c);
      }
    }
  }

  if (labels.length === 0 && Array.isArray(data.chunks)) {
    for (const c of data.chunks) {
      if (c && typeof c === 'object') {
        const obj = c as Record<string, unknown>;
        pushLabel(obj.source_pdf ?? obj.source_name ?? obj.doc_id, obj.page_number ?? obj.page);
      }
    }
  }

  if (labels.length === 0 && Array.isArray(data.sources)) {
    for (const s of data.sources) {
      if (s && typeof s === 'object') {
        const obj = s as Record<string, unknown>;
        pushLabel(obj.source_pdf ?? obj.source, obj.page_number ?? obj.page);
      } else {
        pushLabel(undefined, undefined, s);
      }
    }
  }

  return labels;
}

export default function ComplianceDeskView() {
  const [input, setInput] = useState<string>('');
  const [sending, setSending] = useState<boolean>(false);
  const [turns, setTurns] = useState<ChatTurn[]>([
    {
      id: 'desk-welcome',
      role: 'agent',
      text: 'Welcome Officer. Ask any question on the Cabotage Act 2003, NIMASA Act 2007, Merchant Shipping Act 2007, vessel registration, waivers, or levies.',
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
      const payloads: Array<Record<string, unknown>> = [
        { query: trimmed, top_k: 3 },
        { question: trimmed, top_k: 3 },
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
        : 3;

      setTurns((prev) => [
        ...prev,
        {
          id: `a-${Date.now() + 1}`,
          role: 'agent',
          text: answer,
          grounded: data.grounded !== false,
          chunksCount,
          sources: extractSources(data),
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
    <div className="mx-auto flex h-[74vh] min-h-[480px] max-h-[760px] w-full max-w-6xl flex-col gap-3 rounded-2xl border border-cyan-500/30 bg-[#04101A] p-3.5 text-slate-100 shadow-xl">
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-slate-800/90 pb-2.5">
        <div className="flex items-center gap-2.5">
          <SentinelBrandLogo className="h-8 w-8 shrink-0" />
          <div>
            <div className="flex items-center gap-2">
              <span className="text-sm font-extrabold tracking-tight text-white">
                Sentinel Maritime
              </span>
              <span className="rounded-full border border-cyan-400/40 bg-cyan-500/15 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-cyan-200">
                Compliance Desk
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Text Query Assistant • Cabotage, NIMASA &amp; Merchant Shipping Acts
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className="flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-[#081C2C] px-2 py-1">
            <NimasaEmblem className="h-4 w-4" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-sky-200">
              NIMASA
            </span>
          </div>
          <div className="flex items-center gap-1.5 rounded-xl border border-slate-700/80 bg-[#081C2C] px-2 py-1">
            <NigeriaEmblem className="h-3.5 w-5" />
            <span className="text-[10px] font-bold uppercase tracking-wider text-emerald-200">
              Nigeria
            </span>
          </div>
        </div>
      </div>

      <div className="min-h-0 flex-1 space-y-2.5 overflow-y-auto rounded-xl border border-slate-800 bg-[#061522] p-3.5">
        {turns.map((turn) => (
          <div
            key={turn.id}
            className={`rounded-xl border p-3 ${
              turn.role === 'officer'
                ? 'ml-auto max-w-[88%] border-cyan-700/50 bg-[#0A2236]'
                : 'mr-auto max-w-[96%] border-teal-800/50 bg-[#071D29]'
            }`}
          >
            <div className="mb-1 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className="font-bold uppercase tracking-wider text-teal-200">
                {turn.role === 'officer' ? 'Officer' : 'Sentinel Compliance Desk'}
              </span>
              {turn.role === 'agent' && turn.grounded && (
                <span className="text-emerald-300">
                  Grounded: Yes • Passages: {turn.chunksCount ?? 3}
                </span>
              )}
            </div>

            <MarkdownMessage content={turn.text} />

            {turn.sources && turn.sources.length > 0 && (
              <div className="mt-2 border-t border-slate-800/80 pt-1.5">
                <div className="mb-1 text-[10px] font-bold uppercase tracking-wider text-slate-400">
                  Sources
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {turn.sources.map((src, idx) => (
                    <span
                      key={`${src}-${idx}`}
                      className="rounded-md border border-cyan-500/25 bg-cyan-500/10 px-2 py-0.5 text-[10px] text-cyan-200"
                    >
                      {src}
                    </span>
                  ))}
                </div>
              </div>
            )}
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      <form onSubmit={handleFormSubmit} className="flex shrink-0 items-center gap-2">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Type a Cabotage surcharge, waiver, registration, or vessel compliance question..."
          className="min-w-0 flex-1 rounded-xl border border-slate-700 bg-[#071826] px-3.5 py-2 text-xs text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
        />
        <button
          type="submit"
          disabled={sending || !input.trim()}
          className="rounded-xl bg-cyan-400 px-4 py-2 text-xs font-extrabold uppercase tracking-wider text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-60"
        >
          {sending ? 'Sending...' : 'Ask'}
        </button>
      </form>
    </div>
  );
}