'use client';

import React, { useCallback, useEffect, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import MarkdownMessage from '@/components/MarkdownMessage';
import {
  NimasaEmblem,
  NigeriaEmblem,
  SentinelBrandLogo,
} from '@/components/MaritimeLogos';
import {
  VOICE_AGENT_NAME,
  VOICE_GOODBYE_REPLY,
  VOICE_WELCOME_GREETING,
  getLocalConversationalReply,
  isActionableComplianceUtterance,
  isFarewellUtterance,
  speakAtNormalRate,
  stopSpeakingImmediately,
} from '@/lib/voiceSpeech';

type RingPhase = 'LISTENING' | 'THINKING' | 'SPEAKING' | 'BARGE-IN' | 'STANDBY';

interface VoiceMessage {
  id: string;
  role: 'officer' | 'agent';
  text: string;
  heardAs?: string;
  grounded?: boolean;
  chunksCount?: number;
  sources?: string[];
}

interface SpeechAlt {
  transcript: string;
}

interface SpeechRes {
  isFinal: boolean;
  0: SpeechAlt;
}

interface SpeechEv {
  resultIndex: number;
  results: ArrayLike<SpeechRes>;
}

interface SpeechRecInstance {
  lang: string;
  continuous: boolean;
  interimResults: boolean;
  onresult: ((e: SpeechEv) => void) | null;
  onerror: ((e: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

const IDLE_PROMPT_MS = 150000;
const IDLE_CHECK_IN_MESSAGE =
  'Officer, I am still here whenever you have a Cabotage or vessel compliance question.';

function resolveSpeechRecognition(): (new () => SpeechRecInstance) | null {
  if (typeof window === 'undefined') return null;
  const w = window as unknown as {
    SpeechRecognition?: new () => SpeechRecInstance;
    webkitSpeechRecognition?: new () => SpeechRecInstance;
  };
  return w.SpeechRecognition || w.webkitSpeechRecognition || null;
}

// 🚨 ELEGANT PHONETIC CORRECTION DICTIONARY
const PHONETIC_CORRECTIONS: Record<string, string> = {
  "capital": "cabotage",
  "capitals": "cabotage",
  "cartilage": "cabotage",
  "catholic": "cabotage",
  "capote": "cabotage",
  "costa": "cabotage",
  "apple takes": "cabotage",
  "custard": "cabotage",
  "cvs ff": "cvff",
  "cbf": "cvff",
  "creole": "crew",
  "foreign horn": "foreign owned",
  "foreign formed": "foreign owned",
  "forest information": "false information",
  "forest data": "false information",
  "sausage": "surcharge",
  "carpet sources church": "cabotage surcharge",
  "capitol church": "cabotage surcharge",
  "mali pollution": "marine pollution",
  "axe": "act",
  "life of the act": "section of the act",
  "sc life of the app": "section of the act",
  "funny own vessel": "foreign owned vessel",
  "funny ship": "foreign ship",
  "capital charge": "cabotage surcharge"
};

function normalizeVoiceTranscript(rawText: string): string {
  let text = rawText.toLowerCase();
  
  // Apply dictionary replacements
  for (const [wrong, right] of Object.entries(PHONETIC_CORRECTIONS)) {
    const regex = new RegExp(`\\b${wrong}\\b`, 'gi');
    text = text.replace(regex, right);
  }

  text = text.replace(/\s+/g, ' ').trim();
  return text.charAt(0).toUpperCase() + text.slice(1);
}

// 🚨 BULLETPROOF CURRENCY FORMATTER
function cleanTextForSpeech(text: string): string {
  let cleaned = text.replace(/[*_`~#]/g, '');
  
  // Handle N15 000 000 (spaces instead of commas)
  cleaned = cleaned.replace(/\b[N₦]\s*(\d{1,3})\s+(\d{3})\s+(\d{3})\b/g, (match, p1, p2, p3) => {
      const num = parseInt(p1 + p2 + p3);
      if (num >= 1000000) return `${num / 1000000} million Naira`;
      return `${num} Naira`;
  });
  
  // Handle N15,000,000.00
  cleaned = cleaned.replace(/\b[N₦]\s*([\d,\s]+(?:\.\d{1,2})?)\b/g, (match, amountStr) => {
      let cleanNumStr = amountStr.replace(/[,\s]/g, '');
      if (cleanNumStr.endsWith('.00')) cleanNumStr = cleanNumStr.slice(0, -3);
      const num = parseFloat(cleanNumStr);
      if (isNaN(num)) return match;
      if (num >= 1000000000) return `${num / 1000000000} billion Naira`;
      if (num >= 1000000) return `${num / 1000000} million Naira`;
      if (num >= 1000) return `${num / 1000} thousand Naira`;
      return `${num} Naira`;
  });

  return cleaned;
}

function canonicalDocName(rawDoc: string): string {
  const clean = rawDoc.trim().replace(/[,]+$/, '');
  const lower = clean.toLowerCase();
  if (lower.includes('cabotage') || lower.includes('coastal_and_inland_shipping')) {
    return 'Cabotage_Act_2003.pdf';
  }
  if (lower.includes('nimasa')) {
    return 'NIMASA_Act_2007.pdf';
  }
  if (lower.includes('merchant_shipping')) {
    return 'Merchant_Shipping_Act_2007.pdf';
  }
  if (lower.includes('guidlines') || lower.includes('guidelines')) {
    return 'Cabotage_Guidelines.pdf';
  }
  return clean;
}

function formatSourceLabels(data: Record<string, unknown>): string[] {
  const labels: string[] = [];
  const seen = new Set<string>();

  const pushLabel = (pdf?: unknown, page?: unknown, raw?: unknown) => {
    const docRaw = typeof pdf === 'string' && pdf.trim() ? pdf.trim() : '';
    const pageStr =
      typeof page === 'number' && Number.isFinite(page)
        ? `p.${page}`
        : typeof page === 'string' && page.trim() && page.trim().toLowerCase() !== 'n/a'
        ? page.trim()
        : '';

    let formatted = '';
    if (docRaw) {
      const docName = canonicalDocName(docRaw);
      formatted = pageStr ? `(${docName}, ${pageStr})` : `(${docName})`;
    } else if (typeof raw === 'string' && raw.trim() && !raw.toLowerCase().includes('undefined')) {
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

export default function VoiceAgentView() {
  const [phase, setPhase] = useState<RingPhase>('LISTENING');
  const [blinkTick, setBlinkTick] = useState<number>(0);
  const [liveCaption, setLiveCaption] = useState<string>('Listening — speak your full question');
  const [messages, setMessages] = useState<VoiceMessage[]>([
    {
      id: 'init-welcome',
      role: 'agent',
      text: VOICE_WELCOME_GREETING,
    },
  ]);

  const phaseRef = useRef<RingPhase>('LISTENING');
  const standbyRef = useRef<boolean>(false);
  const mountedRef = useRef<boolean>(true);
  const greetingStartedRef = useRef<boolean>(false);
  const idlePromptSpokenRef = useRef<boolean>(false);
  const recRef = useRef<SpeechRecInstance | null>(null);
  const bargeRecRef = useRef<SpeechRecInstance | null>(null);
  const standbyRecRef = useRef<SpeechRecInstance | null>(null);
  const isRecRunningRef = useRef<boolean>(false);
  const isBargeRunningRef = useRef<boolean>(false);
  const isStandbyRecRunningRef = useRef<boolean>(false);
  const silenceTimeoutRef = useRef<number | null>(null);
  const idleTimeoutRef = useRef<number | null>(null);
  const accumulatedUtteranceRef = useRef<string>('');
  const currentTurnTextRef = useRef<string>('');
  const restartTimeoutRef = useRef<number | null>(null);
  const startListeningRef = useRef<() => void>(() => {});
  const startBargeInListenerRef = useRef<() => void>(() => {});
  const startStandbyWakeListenerRef = useRef<() => void>(() => {});
  const processUtteranceRef = useRef<(rawText: string) => Promise<void>>(async () => {});
  const speakReplyRef = useRef<
    (
      text: string,
      onDone?: () => void,
      onActuallyStarted?: () => void,
      allowBargeIn?: boolean
    ) => void
  >(() => {});
  const feedEndRef = useRef<HTMLDivElement | null>(null);
  
  const isSpeakingRef = useRef<boolean>(false);

  const setRingPhase = useCallback((next: RingPhase) => {
    phaseRef.current = next;
    setPhase(next);
  }, []);

  useEffect(() => {
    const interval = window.setInterval(() => {
      setBlinkTick((t) => (t + 1) % 4);
    }, 360);
    return () => window.clearInterval(interval);
  }, []);

  useEffect(() => {
    feedEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages.length]);

  const clearVoiceTimers = useCallback(() => {
    if (silenceTimeoutRef.current !== null) {
      window.clearTimeout(silenceTimeoutRef.current);
      silenceTimeoutRef.current = null;
    }
    if (restartTimeoutRef.current !== null) {
      window.clearTimeout(restartTimeoutRef.current);
      restartTimeoutRef.current = null;
    }
  }, []);

  const clearIdleTimer = useCallback(() => {
    if (idleTimeoutRef.current !== null) {
      window.clearTimeout(idleTimeoutRef.current);
      idleTimeoutRef.current = null;
    }
  }, []);

  const resetBuffers = useCallback(() => {
    accumulatedUtteranceRef.current = '';
    currentTurnTextRef.current = '';
  }, []);

  const stopBargeInListener = useCallback(() => {
    isBargeRunningRef.current = false;
    if (bargeRecRef.current) {
      const activeBarge = bargeRecRef.current;
      bargeRecRef.current = null;
      activeBarge.onend = null;
      activeBarge.onerror = null;
      activeBarge.onresult = null;
      try { activeBarge.stop(); } catch {}
    }
  }, []);

  const stopStandbyWakeListener = useCallback(() => {
    isStandbyRecRunningRef.current = false;
    if (standbyRecRef.current) {
      const activeStandby = standbyRecRef.current;
      standbyRecRef.current = null;
      activeStandby.onend = null;
      activeStandby.onerror = null;
      activeStandby.onresult = null;
      try { activeStandby.stop(); } catch {}
    }
  }, []);

  const stopRecognizerNow = useCallback(() => {
    clearVoiceTimers();
    stopBargeInListener();
    stopStandbyWakeListener();
    isRecRunningRef.current = false;
    if (recRef.current) {
      const activeRec = recRef.current;
      recRef.current = null;
      activeRec.onend = null;
      activeRec.onerror = null;
      activeRec.onresult = null;
      try { activeRec.stop(); } catch {}
    }
  }, [clearVoiceTimers, stopBargeInListener, stopStandbyWakeListener]);

  const resumeFromStandbyWithUtterance = useCallback(
    (heardText: string) => {
      if (!mountedRef.current || isSpeakingRef.current) return;
      const cleaned = normalizeVoiceTranscript(heardText);
      if (!cleaned) return;

      standbyRef.current = false;
      stopStandbyWakeListener();
      setRingPhase('LISTENING');
      accumulatedUtteranceRef.current = cleaned;
      currentTurnTextRef.current = '';
      setLiveCaption(`Resuming — hearing: "${cleaned}"`);

      window.setTimeout(() => {
        if (!mountedRef.current || standbyRef.current || phaseRef.current === 'THINKING' || isSpeakingRef.current) return;
        startListeningRef.current();
        if (silenceTimeoutRef.current !== null) {
          window.clearTimeout(silenceTimeoutRef.current);
        }
        silenceTimeoutRef.current = window.setTimeout(() => {
          const fullSpoken = `${accumulatedUtteranceRef.current} ${currentTurnTextRef.current}`.trim();
          resetBuffers();
          if (fullSpoken.length > 2) {
            void processUtteranceRef.current(fullSpoken);
          } else {
            startListeningRef.current();
          }
        }, 2000);
      }, 60);
    },
    [resetBuffers, setRingPhase, stopStandbyWakeListener]
  );

  const startStandbyWakeListener = useCallback(() => {
    if (!mountedRef.current || !standbyRef.current || phaseRef.current !== 'STANDBY' || isSpeakingRef.current) return;
    if (isStandbyRecRunningRef.current && standbyRecRef.current) return;

    const SpeechCtor = resolveSpeechRecognition();
    if (!SpeechCtor) return;

    try {
      const wakeRec = new SpeechCtor();
      wakeRec.lang = 'en-US';
      wakeRec.continuous = false;
      wakeRec.interimResults = true;

      wakeRec.onresult = (ev: SpeechEv) => {
        if (!mountedRef.current || !standbyRef.current || isSpeakingRef.current) return;
        let heard = '';
        for (let i = ev.resultIndex; i < ev.results.length; i += 1) {
          heard += `${ev.results[i][0]?.transcript || ''} `;
        }
        if (heard.trim().length > 0) {
          resumeFromStandbyWithUtterance(heard);
        }
      };

      wakeRec.onerror = () => { isStandbyRecRunningRef.current = false; };
      wakeRec.onend = () => {
        isStandbyRecRunningRef.current = false;
        if (mountedRef.current && standbyRef.current && phaseRef.current === 'STANDBY' && !isSpeakingRef.current) {
          restartTimeoutRef.current = window.setTimeout(() => {
            if (mountedRef.current && standbyRef.current && phaseRef.current === 'STANDBY') {
              startStandbyWakeListenerRef.current();
            }
          }, 140);
        }
      };

      standbyRecRef.current = wakeRec;
      isStandbyRecRunningRef.current = true;
      wakeRec.start();
    } catch {
      isStandbyRecRunningRef.current = false;
    }
  }, [resumeFromStandbyWithUtterance]);

  const handleImmediateInterrupt = useCallback(
    (heardText: string) => {
      if (!mountedRef.current || standbyRef.current) return;
      clearIdleTimer();
      setRingPhase('BARGE-IN');
      stopSpeakingImmediately();
      stopBargeInListener();

      const cleaned = normalizeVoiceTranscript(heardText);
      if (cleaned) {
        accumulatedUtteranceRef.current = cleaned;
        currentTurnTextRef.current = '';
        setLiveCaption(`Interrupted — hearing: "${cleaned}"`);
      } else {
        setLiveCaption('Interrupted — listening...');
      }

      window.setTimeout(() => {
        if (!mountedRef.current || standbyRef.current || phaseRef.current === 'THINKING') return;
        startListeningRef.current();
        if (cleaned) {
          if (silenceTimeoutRef.current !== null) {
            window.clearTimeout(silenceTimeoutRef.current);
          }
          silenceTimeoutRef.current = window.setTimeout(() => {
            const fullSpoken = `${accumulatedUtteranceRef.current} ${currentTurnTextRef.current}`.trim();
            resetBuffers();
            if (fullSpoken.length > 2) {
              void processUtteranceRef.current(fullSpoken);
            } else {
              startListeningRef.current();
            }
          }, 1500);
        }
      }, 60);
    },
    [clearIdleTimer, resetBuffers, setRingPhase, stopBargeInListener]
  );

  const startBargeInListener = useCallback(() => {
    if (!mountedRef.current || standbyRef.current || phaseRef.current !== 'SPEAKING' || isSpeakingRef.current) return;
    if (isBargeRunningRef.current && bargeRecRef.current) return;

    const SpeechCtor = resolveSpeechRecognition();
    if (!SpeechCtor) return;

    try {
      const barge = new SpeechCtor();
      barge.lang = 'en-US';
      barge.continuous = false;
      barge.interimResults = true;

      barge.onresult = (ev: SpeechEv) => {
        if (!mountedRef.current || standbyRef.current || phaseRef.current !== 'SPEAKING' || isSpeakingRef.current) return;
        let heard = '';
        for (let i = ev.resultIndex; i < ev.results.length; i += 1) {
          heard += `${ev.results[i][0]?.transcript || ''} `;
        }
        if (heard.trim().length > 3) {
          handleImmediateInterrupt(heard);
        }
      };

      barge.onerror = () => { isBargeRunningRef.current = false; };
      barge.onend = () => {
        isBargeRunningRef.current = false;
        if (mountedRef.current && !standbyRef.current && phaseRef.current === 'SPEAKING' && !isSpeakingRef.current) {
          restartTimeoutRef.current = window.setTimeout(() => {
            if (mountedRef.current && !standbyRef.current && phaseRef.current === 'SPEAKING') {
              startBargeInListenerRef.current();
            }
          }, 120);
        }
      };

      bargeRecRef.current = barge;
      isBargeRunningRef.current = true;
      barge.start();
    } catch {
      isBargeRunningRef.current = false;
    }
  }, [handleImmediateInterrupt]);

  const scheduleIdlePrompt = useCallback(() => {
    clearIdleTimer();
    if (standbyRef.current || idlePromptSpokenRef.current || !mountedRef.current || isSpeakingRef.current) return;

    idleTimeoutRef.current = window.setTimeout(() => {
      if (
        !mountedRef.current ||
        standbyRef.current ||
        idlePromptSpokenRef.current ||
        phaseRef.current === 'THINKING' ||
        phaseRef.current === 'SPEAKING' ||
        isSpeakingRef.current
      ) return;

      idlePromptSpokenRef.current = true;
      stopRecognizerNow();
      resetBuffers();
      speakReplyRef.current(
        IDLE_CHECK_IN_MESSAGE,
        () => {
          stopSpeakingImmediately();
          if (mountedRef.current && !standbyRef.current) {
            setRingPhase('LISTENING');
            setLiveCaption('Listening — speak your full question');
            startListeningRef.current();
          }
        },
        undefined,
        false
      );
    }, IDLE_PROMPT_MS);
  }, [clearIdleTimer, resetBuffers, setRingPhase, stopRecognizerNow]);

  const speakReply = useCallback(
    (text: string, onDone?: () => void, onActuallyStarted?: () => void, allowBargeIn = true) => {
      clearIdleTimer();
      stopRecognizerNow();
      resetBuffers();
      
      isSpeakingRef.current = true;
      
      const spokenText = cleanTextForSpeech(text);
      
      speakAtNormalRate(spokenText, {
        rate: 0.8,
        onStart: () => {
          if (!mountedRef.current) return;
          onActuallyStarted?.();
          setRingPhase('SPEAKING');
          setLiveCaption('Speaking full response...');
          
          if (allowBargeIn) {
            window.setTimeout(() => {
              if (mountedRef.current && phaseRef.current === 'SPEAKING') {
                startBargeInListenerRef.current();
              }
            }, 2000); 
          }
        },
        onDone: () => {
          isSpeakingRef.current = false;
          stopBargeInListener();
          if (!mountedRef.current) return;
          if (phaseRef.current === 'SPEAKING') setRingPhase('LISTENING');
          onDone?.();
        },
      });
    },
    [clearIdleTimer, resetBuffers, setRingPhase, stopBargeInListener, stopRecognizerNow]
  );

  const startListening = useCallback(() => {
    if (!mountedRef.current || standbyRef.current || phaseRef.current === 'THINKING' || isSpeakingRef.current) return;
    stopBargeInListener();
    stopStandbyWakeListener();
    if (isRecRunningRef.current && recRef.current) {
      setRingPhase('LISTENING');
      return;
    }

    const SpeechCtor = resolveSpeechRecognition();
    if (!SpeechCtor) {
      setRingPhase('LISTENING');
      setLiveCaption('Speech recognition requires Chrome or Edge.');
      return;
    }

    try {
      const rec = new SpeechCtor();
      rec.lang = 'en-US';
      rec.continuous = false;
      rec.interimResults = true;
      currentTurnTextRef.current = '';

      rec.onresult = (ev: SpeechEv) => {
        if (!mountedRef.current || standbyRef.current || phaseRef.current === 'THINKING' || isSpeakingRef.current) return;

        idlePromptSpokenRef.current = false;
        scheduleIdlePrompt();

        let segmentText = '';
        for (let i = ev.resultIndex; i < ev.results.length; i += 1) {
          segmentText += `${ev.results[i][0]?.transcript || ''} `;
        }

        const cleanedSegment = segmentText.trim();
        if (!cleanedSegment) return;

        currentTurnTextRef.current = cleanedSegment;
        const combined = `${accumulatedUtteranceRef.current} ${cleanedSegment}`.trim();
        const normalizedPreview = normalizeVoiceTranscript(combined);
        setLiveCaption(`Hearing: "${normalizedPreview}"`);

        if (silenceTimeoutRef.current !== null) {
          window.clearTimeout(silenceTimeoutRef.current);
        }

        silenceTimeoutRef.current = window.setTimeout(() => {
          const fullSpoken = `${accumulatedUtteranceRef.current} ${currentTurnTextRef.current}`.trim();
          resetBuffers();
          if (fullSpoken.length > 2) {
            void processUtteranceRef.current(fullSpoken);
          } else {
            startListeningRef.current();
          }
        }, 2000);
      };

      rec.onerror = (ev) => {
        if (!mountedRef.current) return;
        const code = ev?.error || '';
        if (code === 'no-speech' || code === 'aborted') return;
        setLiveCaption(`Mic error (${code || 'unknown'}) — check mic access`);
      };

      rec.onend = () => {
        isRecRunningRef.current = false;
        if (!mountedRef.current) return;

        if (currentTurnTextRef.current.trim()) {
          accumulatedUtteranceRef.current = `${accumulatedUtteranceRef.current} ${currentTurnTextRef.current.trim()}`.trim();
          currentTurnTextRef.current = '';
        }

        if (!standbyRef.current && phaseRef.current !== 'THINKING' && phaseRef.current !== 'SPEAKING' && !isSpeakingRef.current) {
          restartTimeoutRef.current = window.setTimeout(() => {
            if (mountedRef.current && !standbyRef.current && phaseRef.current !== 'THINKING' && phaseRef.current !== 'SPEAKING') {
              startListeningRef.current();
            }
          }, 140);
        }
      };

      recRef.current = rec;
      isRecRunningRef.current = true;
      rec.start();
      setRingPhase('LISTENING');
      setLiveCaption('Listening — speak your full question');
      scheduleIdlePrompt();
    } catch (err) {
      isRecRunningRef.current = false;
      setRingPhase('LISTENING');
      setLiveCaption(err instanceof Error ? `Mic start issue: ${err.message}` : 'Listening — speak your question');
    }
  }, [resetBuffers, scheduleIdlePrompt, setRingPhase, stopBargeInListener, stopStandbyWakeListener]);

  const processUtterance = useCallback(
    async (rawText: string) => {
      const normalized = normalizeVoiceTranscript(rawText);
      
      if (!normalized || normalized.length < 3 || phaseRef.current === 'THINKING') {
        startListeningRef.current();
        return;
      }

      greetingStartedRef.current = true;
      idlePromptSpokenRef.current = false;
      clearVoiceTimers();
      clearIdleTimer();

      if (isFarewellUtterance(normalized)) {
        standbyRef.current = true;
        stopRecognizerNow();
        resetBuffers();
        stopSpeakingImmediately();

        // 🚨 flushSync ensures the farewell transcript paints before TTS starts
        flushSync(() => {
          setMessages((prev) => [
            ...prev,
            { id: `off-${Date.now()}`, role: 'officer', text: normalized },
            { id: `bye-${Date.now() + 1}`, role: 'agent', text: VOICE_GOODBYE_REPLY },
          ]);
        });

        speakReplyRef.current(
          VOICE_GOODBYE_REPLY,
          () => {
            setRingPhase('STANDBY');
            setLiveCaption(`Standing by. Speak your question or say "hello ${VOICE_AGENT_NAME}" anytime.`);
            window.setTimeout(() => {
              if (mountedRef.current && standbyRef.current && phaseRef.current === 'STANDBY') {
                startStandbyWakeListenerRef.current();
              }
            }, 150);
          },
          undefined,
          false
        );
        return;
      }

      const localReply = getLocalConversationalReply(normalized);
      if (localReply) {
        stopSpeakingImmediately();
        // 🚨 flushSync so the user's utterance + local reply paint before speech
        flushSync(() => {
          setMessages((prev) => [
            ...prev,
            { id: `off-${Date.now()}`, role: 'officer', text: normalized, heardAs: rawText.trim() !== normalized ? rawText.trim() : undefined },
            { id: `chat-${Date.now() + 1}`, role: 'agent', text: localReply },
          ]);
        });
        speakReplyRef.current(localReply, () => {
          if (!standbyRef.current) startListeningRef.current();
        });
        return;
      }

      if (!isActionableComplianceUtterance(normalized)) {
        setLiveCaption(`Waiting for full question ("${normalized}")...`);
        startListeningRef.current();
        return;
      }

      stopRecognizerNow();
      resetBuffers();
      stopSpeakingImmediately();
      setRingPhase('THINKING');
      setLiveCaption(`Checking compliance for "${normalized}"...`);

      // Officer's transcript is visible immediately (no await before this call)
      setMessages((prev) => [
        ...prev,
        { id: `off-${Date.now()}`, role: 'officer', text: normalized, heardAs: rawText.trim() !== normalized ? rawText.trim() : undefined },
      ]);

      try {
        const payloads: Array<Record<string, unknown>> = [
          { query: normalized, top_k: 5 },
          { question: normalized, top_k: 5 },
        ];

        let res: Response | null = null;
        for (const p of payloads) {
          res = await fetch('http://127.0.0.1:8001/api/compliance/query', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(p),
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
        
        const chunkCount = Array.isArray(data.chunks)
          ? data.chunks.length
          : typeof data.retrieved_chunks === 'number'
          ? data.retrieved_chunks
          : 0;

        const noInfoPhrases = [
          "do not contain", "do not specify", "not provided", "not mentioned", 
          "does not contain", "does not specify", "not detailed in the provided", 
          "not addressed", "not explicitly mentioned", "not found in the documents"
        ];
        const isNoInfo = noInfoPhrases.some(p => answer.toLowerCase().includes(p));
        const sources = isNoInfo ? [] : formatSourceLabels(data);

        // 🚨 flushSync ensures the Velo reply text is painted BEFORE speech begins.
        // Without this, React 18 batches the setMessages and flushes in the next
        // microtask — so speechSynthesis.speak() starts audio before the transcript
        // is visible on screen (the bug the user reported).
        flushSync(() => {
          setMessages((prev) => [
            ...prev,
            {
              id: `agt-${Date.now() + 1}`,
              role: 'agent',
              text: answer,
              grounded: data.grounded !== false && !isNoInfo,
              chunksCount: isNoInfo ? 0 : chunkCount,
              sources,
            },
          ]);
        });

        speakReplyRef.current(answer, () => {
          if (!standbyRef.current) startListeningRef.current();
        });
      } catch (err) {
        const reason = err instanceof Error ? err.message : 'Service unavailable';
        const fallback = `Unable to reach the compliance service right now (${reason}).`;
        setMessages((prev) => [
          ...prev,
          { id: `err-${Date.now() + 1}`, role: 'agent', text: fallback, grounded: false },
        ]);
        setRingPhase('LISTENING');
        setLiveCaption('Ready — speak your question');
        if (!standbyRef.current) startListeningRef.current();
      }
    },
    [clearIdleTimer, clearVoiceTimers, resetBuffers, setRingPhase, stopRecognizerNow]
  );

  useEffect(() => {
    startListeningRef.current = startListening;
    startBargeInListenerRef.current = startBargeInListener;
    startStandbyWakeListenerRef.current = startStandbyWakeListener;
    processUtteranceRef.current = processUtterance;
    speakReplyRef.current = speakReply;
  }, [processUtterance, speakReply, startBargeInListener, startListening, startStandbyWakeListener]);

  useEffect(() => {
    mountedRef.current = true;
    standbyRef.current = false;

    const triggerWelcomeGreeting = () => {
      if (greetingStartedRef.current || standbyRef.current || !mountedRef.current) return;
      speakReplyRef.current(
        VOICE_WELCOME_GREETING,
        () => { if (mountedRef.current && !standbyRef.current) startListeningRef.current(); },
        () => { greetingStartedRef.current = true; }
      );
    };

    const mountTimer = window.setTimeout(() => { triggerWelcomeGreeting(); }, 120);

    const onFirstInteraction = () => {
      if (!greetingStartedRef.current && phaseRef.current === 'LISTENING') {
        triggerWelcomeGreeting();
      }
    };

    const listenGuard = window.setTimeout(() => {
      if (mountedRef.current && !standbyRef.current && !greetingStartedRef.current) {
        startListeningRef.current();
      }
    }, 1150);

    window.addEventListener('pointerdown', onFirstInteraction);
    window.addEventListener('keydown', onFirstInteraction);

    return () => {
      mountedRef.current = false;
      standbyRef.current = true;
      window.clearTimeout(mountTimer);
      window.clearTimeout(listenGuard);
      clearIdleTimer();
      window.removeEventListener('pointerdown', onFirstInteraction);
      window.removeEventListener('keydown', onFirstInteraction);
      clearVoiceTimers();
      stopBargeInListener();
      stopStandbyWakeListener();
      isRecRunningRef.current = false;
      if (recRef.current) {
        const activeRec = recRef.current;
        recRef.current = null;
        activeRec.onend = null;
        activeRec.onerror = null;
        activeRec.onresult = null;
        try { activeRec.stop(); } catch {}
      }
      stopSpeakingImmediately();
    };
  }, [clearIdleTimer, clearVoiceTimers, stopBargeInListener, stopStandbyWakeListener]);

  const paletteCycle = ['#00F5D4', '#10B981', '#F59E0B', '#38BDF8'];
  const activeBlinkColor =
    phase === 'STANDBY' ? '#64748B'
    : phase === 'BARGE-IN' ? '#F43F5E'
    : phase === 'THINKING' ? (blinkTick % 2 === 0 ? '#F59E0B' : '#A855F7')
    : phase === 'SPEAKING' ? (blinkTick % 2 === 0 ? '#10B981' : '#00F5D4')
    : paletteCycle[blinkTick];

  return (
    <div className="mx-auto flex h-[520px] max-h-[74vh] w-full max-w-lg flex-col gap-2 overflow-hidden rounded-2xl border border-cyan-500/25 bg-[#06131F] p-2.5 text-slate-100 shadow-2xl">
      <div className="flex shrink-0 items-center justify-between gap-2 border-b border-slate-800/80 pb-2">
        <div className="flex items-center gap-2">
          <SentinelBrandLogo className="h-6 w-6 shrink-0" />
          <div className="leading-tight">
            <div className="flex items-center gap-1.5">
              <span className="text-xs font-bold text-white">Sentinel</span>
              <span className="rounded bg-teal-500/15 px-1.5 py-0.5 text-[9px] font-bold uppercase text-teal-200">
                {VOICE_AGENT_NAME}
              </span>
            </div>
            <p className="text-[10px] text-slate-400">Hands-Free Voice</p>
          </div>
        </div>

        <div className="flex items-center gap-1">
          <span className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-[#091D2E] px-1.5 py-0.5 text-[9px] font-semibold text-sky-200">
            <NimasaEmblem className="h-3 w-3" /> NIMASA
          </span>
          <span className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-[#091D2E] px-1.5 py-0.5 text-[9px] font-semibold text-emerald-200">
            <NigeriaEmblem className="h-2.5 w-4" /> NG
          </span>
        </div>
      </div>

      <div className="flex shrink-0 flex-col items-center justify-center gap-1.5 rounded-xl border border-slate-800/80 bg-[#081927] px-3 py-2 text-center">
        <div
          style={{
            borderColor: activeBlinkColor,
            boxShadow: `0 0 ${blinkTick % 2 === 0 ? '14px' : '6px'} ${activeBlinkColor}66`,
          }}
          className="flex h-12 w-12 items-center justify-center rounded-full border-2 bg-[#05101A] transition-all"
        >
          <span style={{ color: activeBlinkColor }} className="text-[8px] font-extrabold leading-none">
            {phase}
          </span>
        </div>
        <div className="text-[11px] text-cyan-100">{liveCaption}</div>
      </div>

      <div className="min-h-0 flex-1 space-y-2 overflow-y-auto rounded-xl border border-slate-800/80 bg-[#071624] p-2.5">
        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`rounded-xl border p-2 ${
              msg.role === 'officer'
                ? 'ml-auto max-w-[88%] border-cyan-700/45 bg-[#0B2338]'
                : 'mr-auto max-w-[96%] border-teal-800/45 bg-[#081E2B]'
            }`}
          >
            <div className="mb-0.5 flex items-center justify-between gap-2 text-[9px]">
              <span className="font-bold uppercase tracking-wider text-teal-200">
                {msg.role === 'officer' ? 'Officer' : VOICE_AGENT_NAME}
              </span>
              {msg.role === 'agent' && msg.grounded && (
                <span className="text-emerald-300">
                  Grounded • {msg.chunksCount ?? 5} passages
                </span>
              )}
            </div>

            <MarkdownMessage content={msg.text} />

            {msg.sources && msg.sources.length > 0 && (
              <div className="mt-1.5 flex flex-wrap gap-1 border-t border-slate-800/80 pt-1">
                {msg.sources.map((src, idx) => (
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
        <div ref={feedEndRef} />
      </div>
    </div>
  );
}