'use client';

import React, { useState } from 'react';
import type { AgentRunResponse, AgentTraceEvent } from '@/agentic_langgraph/types';

const SAMPLE_PROMPTS = [
  'Check Cabotage compliance for a foreign-owned vessel with Nigerian crew and no waiver.',
  'Calculate the 2% Cabotage surcharge on gross coastal earnings of 45000000 and explain Cabotage eligibility rules.',
  'What are the statutory conditions for a Cabotage waiver under Nigerian maritime law?',
];

export default function LangGraphAgentView() {
  const [prompt, setPrompt] = useState<string>(SAMPLE_PROMPTS[0]);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AgentRunResponse | null>(null);

  async function handleRunAgent(e: React.FormEvent<HTMLFormElement>) {
    e.preventDefault();
    const trimmed = prompt.trim();
    if (!trimmed) {
      setError('Please enter a maritime compliance prompt before running the agent.');
      return;
    }

    setLoading(true);
    setError(null);

    try {
      const res = await fetch('/api/agentic/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: trimmed }),
      });

      const data = await res.json();
      if (!res.ok) {
        setError(
          typeof data?.error === 'string'
            ? data.error
            : `Agent request failed with status ${res.status}.`
        );
        setResult(null);
        return;
      }

      setResult({
        answer: typeof data?.answer === 'string' ? data.answer : '',
        trace: Array.isArray(data?.trace) ? (data.trace as AgentTraceEvent[]) : [],
      });
    } catch (err) {
      setError(
        err instanceof Error ? err.message : 'Network error while contacting agent endpoint.'
      );
      setResult(null);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6 px-4 py-8">
      {/* Header Banner */}
      <header className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <span className="inline-block rounded-full bg-blue-50 px-3 py-1 text-xs font-semibold text-blue-700">
              Phase 1 • Single Autonomous LangGraph Agent
            </span>
            <h1 className="mt-2 text-2xl font-bold text-slate-900">
              Autonomous Maritime Compliance Sandbox
            </h1>
            <p className="mt-1 text-sm text-slate-600">
              ReAct tool-calling loop over Cabotage Act 2003, NIMASA Act 2007, and Merchant
              Shipping Act 2007 (isolated from the main ChatBot and Velo voice agent).
            </p>
          </div>
        </div>

        {/* Quick Sample Prompts */}
        <div className="mt-4 flex flex-wrap gap-2">
          {SAMPLE_PROMPTS.map((sample) => (
            <button
              key={sample}
              type="button"
              onClick={() => setPrompt(sample)}
              className="rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 text-left text-xs text-slate-700 transition hover:border-blue-300 hover:bg-blue-50"
            >
              {sample}
            </button>
          ))}
        </div>
      </header>

      {/* Prompt Input Form */}
      <form
        onSubmit={handleRunAgent}
        className="space-y-4 rounded-xl border border-slate-200 bg-white p-6 shadow-sm"
      >
        <label htmlFor="agentic-prompt" className="block text-sm font-semibold text-slate-800">
          Compliance Query / Scenario Prompt
        </label>
        <textarea
          id="agentic-prompt"
          rows={4}
          value={prompt}
          onChange={(e) => setPrompt(e.target.value)}
          placeholder="Ask a regulatory question, audit vessel Cabotage pillars, or calculate surcharge..."
          className="w-full rounded-lg border border-slate-300 p-3 text-sm text-slate-900 focus:border-blue-500 focus:outline-none"
        />
        <div className="flex items-center justify-between gap-4">
          <span className="text-xs text-slate-500">
            Endpoint: <code className="rounded bg-slate-100 px-1.5 py-0.5">/api/agentic/run</code>
          </span>
          <button
            type="submit"
            disabled={loading}
            className="rounded-lg bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-700 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? 'Running Autonomous Agent...' : 'Run Single Agent'}
          </button>
        </div>
      </form>

      {/* Error Alert */}
      {error && (
        <div
          role="alert"
          className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-red-800"
        >
          <strong>Error:</strong> {error}
        </div>
      )}

      {/* Results & Trace Panels */}
      {result && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
          {/* Final Answer Panel */}
          <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <h2 className="text-lg font-semibold text-slate-900">Final Grounded Response</h2>
            <div className="mt-3 whitespace-pre-wrap text-sm leading-relaxed text-slate-700">
              {result.answer || 'No response text returned.'}
            </div>
          </section>

          {/* Tool Execution Trace Panel */}
          <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <div className="flex items-center justify-between">
              <h2 className="text-lg font-semibold text-slate-900">Tool Execution Trace</h2>
              <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-xs font-medium text-slate-700">
                {result.trace.length} {result.trace.length === 1 ? 'event' : 'events'}
              </span>
            </div>

            {result.trace.length === 0 ? (
              <p className="mt-3 text-sm text-slate-500">
                No tools were invoked for this prompt.
              </p>
            ) : (
              <ol className="mt-4 space-y-3">
                {result.trace.map((item, i) => {
                  const isCall = item.type === 'tool_call';
                  return (
                    <li
                      key={`${item.index}-${item.type}-${i}`}
                      className={`rounded-lg border p-3 text-xs ${
                        isCall
                          ? 'border-amber-200 bg-amber-50/60'
                          : 'border-emerald-200 bg-emerald-50/60'
                      }`}
                    >
                      <div className="flex items-center justify-between font-semibold text-slate-800">
                        <span>
                          {isCall ? 'Tool Call' : 'Tool Result'}
                          {item.tool ? ` • ${item.tool}` : ''}
                        </span>
                        <span className="text-[11px] text-slate-500">Msg #{item.index}</span>
                      </div>

                      {isCall && item.args && (
                        <pre className="mt-2 overflow-x-auto rounded bg-white/80 p-2 text-[11px] text-slate-700">
                          {JSON.stringify(item.args, null, 2)}
                        </pre>
                      )}

                      {!isCall && item.content && (
                        <p className="mt-2 whitespace-pre-wrap text-[11px] leading-relaxed text-slate-700">
                          {item.content}
                        </p>
                      )}
                    </li>
                  );
                })}
              </ol>
            )}
          </section>
        </div>
      )}
    </div>
  );
}