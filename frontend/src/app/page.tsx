'use client';

import React, { useState } from 'react';
import MaritimeBriefView from '@/components/MaritimeBriefView';
import VoiceAgentView from '@/components/VoiceAgentView';
import { SentinelBrandLogo } from '@/components/MaritimeLogos';

type ActiveTab = 'brief' | 'voice';

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('brief');
  const [logoError, setLogoError] = useState<boolean>(false);

  return (
    <main className="min-h-screen bg-[#030D16] px-3 py-3 text-slate-100">
      <header className="mx-auto mb-2.5 flex max-w-xl flex-wrap items-center justify-between gap-1.5 rounded-2xl border border-slate-800/90 bg-[#061421] px-3 py-1.5 shadow-lg">
        <div className="flex items-center gap-2">
          {!logoError ? (
            <img
              src="/startup_logo.png"
              alt="AI Sentinel Startup Logo"
              onError={() => setLogoError(true)}
              className="h-6 w-6 shrink-0 rounded-md object-contain"
            />
          ) : (
            <SentinelBrandLogo className="h-6 w-6 shrink-0" />
          )}
          <span className="text-xs font-bold text-white">AI Sentinel</span>
        </div>

        <nav className="flex items-center gap-1">
          <button
            type="button"
            onClick={() => setActiveTab('brief')}
            className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
              activeTab === 'brief'
                ? 'bg-cyan-400 text-slate-950'
                : 'border border-slate-700/80 bg-[#091C2C] text-slate-200'
            }`}
          >
            NIMASA ChatBot
          </button>

          <button
            type="button"
            onClick={() => setActiveTab('voice')}
            className={`rounded-lg px-2.5 py-1 text-[11px] font-semibold transition ${
              activeTab === 'voice'
                ? 'bg-teal-400 text-slate-950'
                : 'border border-slate-700/80 bg-[#091C2C] text-slate-200'
            }`}
          >
            Voice
          </button>
        </nav>
      </header>

      {activeTab === 'brief' && <MaritimeBriefView />}
      {activeTab === 'voice' && <VoiceAgentView />}
    </main>
  );
}