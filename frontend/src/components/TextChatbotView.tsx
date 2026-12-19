'use client';

import React, { useEffect, useRef, useState } from 'react';
import MarkdownMessage from '@/components/MarkdownMessage';
import {
  ChatTurn,
  formatCitationLabel,
  sendChatQuery,
  synthesizeVoiceReply,
} from '@/lib/chatbotApi';

interface UiMessage {
  id: string;
  sender: 'user' | 'assistant';
  content: string;
  grounded?: boolean;
  chunksCount?: number;
  citations?: string[];
}

export default function TextChatbotView() {
  const [input, setInput] = useState<string>('');
  const [topK, setTopK] = useState<number>(5);
  const [sending, setSending] = useState<boolean>(false);
  const [speakingId, setSpeakingId] = useState<string | null>(null);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [sessionId] = useState<string>(() => `sess-${Date.now()}`);
  const [messages, setMessages] = useState<UiMessage[]>([
    {
      id: 'welcome',
      sender: 'assistant',
      content:
        'Compliance & Policy Assistant ready. Ask a question or continue with follow-up questions.',
      grounded: true,
      chunksCount: 0,
      citations: [],
    },
  ]);

  const audioRef = useRef<HTMLAudioElement | null>(null);
  const bottomRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length, sending]);

  useEffect(() => {
    return () => {
      if (audioRef.current) {
        audioRef.current.pause();
        audioRef.current = null;
      }
      if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
        window.speechSynthesis.cancel();
      }
    };
  }, []);

  function speakWithBrowser(text: string, msgId: string) {
    if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
      setSpeakingId(null);
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(text);
    utterance.onend = () => setSpeakingId(null);
    utterance.onerror = () => setSpeakingId(null);
    window.speechSynthesis.speak(utterance);
  }

  async function handleReadAloud(text: string, msgId: string) {
    const clean = text.trim();
    if (!clean) return;

    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current = null;
    }

    setSpeakingId(msgId);
    try {
      const spoken = await synthesizeVoiceReply(clean);
      if (spoken.provider === 'deepgram' && spoken.audio_base64) {
        const audio = new Audio(
          `data:${spoken.mime_type || 'audio/mpeg'};base64,${spoken.audio_base64}`
        );
        audioRef.current = audio;
        audio.onended = () => setSpeakingId(null);
        audio.onerror = () => {
          setSpeakingId(null);
          speakWithBrowser(spoken.text || clean, msgId);
        };
        await audio.play();
      } else {
        speakWithBrowser(spoken.text || clean, msgId);
      }
    } catch {
      speakWithBrowser(clean, msgId);
    }
  }

  async function handleSend(e: React.FormEvent) {
    e.preventDefault();
    const trimmed = input.trim();
    if (!trimmed || sending) return;

    const history: ChatTurn[] = messages
      .filter((m) => m.id !== 'welcome')
      .slice(-6)
      .map((m) => ({
        role: m.sender === 'user' ? 'user' : 'assistant',
        content: m.content.slice(0, 800),
      }));

    setErrorMsg(null);
    setSending(true);
    setInput('');
    setMessages((prev) => [
      ...prev,
      { id: `u-${Date.now()}`, sender: 'user', content: trimmed },
    ]);

    try {
      const data = await sendChatQuery({
        question: trimmed,
        history,
        sessionId,
        topK,
      });

      const formattedCitations = (data.citations || [])
        .map(formatCitationLabel)
        .filter(Boolean);

      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now() + 1}`,
          sender: 'assistant',
          content: data.answer || 'No relevant information was found for that query.',
          grounded: data.grounded,
          chunksCount: data.retrieved_chunks,
          citations: formattedCitations,
        },
      ]);
    } catch (err) {
      const message = err instanceof Error ? err.message : 'Unable to reach assistant service.';
      setErrorMsg(message);
    } finally {
      setSending(false);
    }
  }

  return (
    <div className="mx-auto flex h-[76vh] min-h-[460px] w-full max-w-4xl flex-col gap-3 rounded-2xl border border-slate-800 bg-[#071320] p-4 text-slate-100 shadow-xl">
      <div className="flex shrink-0 flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-2.5">
        <div>
          <h2 className="text-sm font-bold text-white">Text &amp; Voice Assistant</h2>
          <p className="text-xs text-slate-400">
            Document-grounded responses with conversation context and speech playback
          </p>
        </div>

        <label className="flex items-center gap-2 text-xs text-slate-300">
          <span>Passages</span>
          <select
            aria-label="Retrieved passage count"
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className="rounded-lg border border-slate-700 bg-[#0b1c2e] px-2 py-1 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
          >
            <option value={3}>3</option>
            <option value={5}>5</option>
            <option value={8}>8</option>
          </select>
        </label>
      </div>

      <div className="min-h-0 flex-1 space-y-3 overflow-y-auto pr-1">
        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`rounded-xl border p-3 ${
              msg.sender === 'user'
                ? 'ml-8 border-cyan-700/50 bg-cyan-950/30'
                : 'mr-4 border-slate-800 bg-[#0b1a2a]'
            }`}
          >
            <div className="mb-1 flex items-center justify-between gap-2 text-[11px]">
              <span className="font-semibold uppercase tracking-wide text-cyan-300">
                {msg.sender === 'user' ? 'You' : 'Assistant'}
              </span>

              {msg.sender === 'assistant' && msg.id !== 'welcome' && (
                <div className="flex items-center gap-2 text-slate-400">
                  <span>{msg.grounded ? 'Grounded' : 'Partial / Unverified'}</span>
                  <span>•</span>
                  <span>{msg.chunksCount ?? 0} passages</span>
                  <button
                    type="button"
                    onClick={() => handleReadAloud(msg.content, msg.id)}
                    className="rounded border border-slate-700 bg-slate-800/80 px-2 py-0.5 text-[10px] font-medium text-cyan-200 hover:bg-slate-700"
                  >
                    {speakingId === msg.id ? 'Speaking...' : 'Listen'}
                  </button>
                </div>
              )}
            </div>

            <MarkdownMessage content={msg.content} />

            {msg.citations && msg.citations.length > 0 && (
              <div className="mt-2.5 flex flex-wrap gap-1.5 border-t border-slate-800 pt-2">
                {msg.citations.map((cite, idx) => (
                  <span
                    key={`${msg.id}-src-${idx}`}
                    className="rounded border border-cyan-500/25 bg-cyan-500/10 px-2 py-0.5 text-[10px] text-cyan-200"
                  >
                    {cite}
                  </span>
                ))}
              </div>
            )}
          </div>
        ))}

        {sending && (
          <div className="mr-4 rounded-xl border border-slate-800 bg-[#0b1a2a] p-3 text-xs text-slate-300">
            Searching indexed passages and generating response...
          </div>
        )}
        <div ref={bottomRef} />
      </div>

      {errorMsg && <p className="shrink-0 text-xs text-rose-400">{errorMsg}</p>}

      <form onSubmit={handleSend} className="flex shrink-0 gap-2 pt-1">
        <input
          type="text"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask a question or follow up on the previous answer..."
          className="min-w-0 flex-1 rounded-xl border border-slate-700 bg-[#0b1a2a] px-3 py-2 text-xs text-white placeholder:text-slate-500 focus:border-cyan-400 focus:outline-none"
        />
        <button
          type="submit"
          disabled={sending || !input.trim()}
          className="rounded-xl bg-cyan-400 px-4 py-2 text-xs font-bold text-slate-950 transition hover:bg-cyan-300 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {sending ? 'Sending...' : 'Send'}
        </button>
      </form>
    </div>
  );
}