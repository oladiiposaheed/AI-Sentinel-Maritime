export const VOICE_AGENT_NAME = 'Velo';
export const VOICE_ASSISTANT_NAME = VOICE_AGENT_NAME;

export const VOICE_WELCOME_GREETING =
  'Hello Officer. I am Velo. Ask your Cabotage or vessel compliance question.';
export const VOICE_WELCOME_MESSAGE = VOICE_WELCOME_GREETING;

export const VOICE_GOODBYE_REPLY =
  'You are welcome, Officer. Safe sailing, and goodbye.';

export const CABOTAGE_STT_PROMPT =
  'Cabotage Act 2003, NIMASA Act 2007, Merchant Shipping Act 2007, offshore supply vessel, tanker, 2 percent cabotage surcharge, domestic coastal trade, waiver conditions, cabotage registration documents, local tonnage, Nigerian waters.';

const MARITIME_TERMS_RE =
  /\b(cabotage|surcharge|act|law|rule|rules|waiver|waivers|registration|register|vessel|vessels|shipping|maritime|nimasa|percentage|rate|fee|tariff|charter|domestic|coastal|inland|offshore|trade|documents|document|requirements|condition|conditions|penalty|fine|tonnage|crew|manning|flag|licence|license|administration|detention|certificate|certificates|tanker|cargo|ownership|crewing)\b/i;

const FAREWELL_RE =
  /\b(bye(\s+for\s+now)?|goodbye|good\s+bye|see\s+you(\s+later)?|that'?s\s+all|im\s+done|i'?m\s+done|signing\s+off|thank\s+you\s+bye)\b/i;

const GREETING_RE =
  /^(hi+|hello+|hey+|good\s+(morning|afternoon|evening)|yo)\b[\s,.!?]*$/i;

const STATUS_RE =
  /^(how\s+(are\s+you|r\s+u|is\s+it\s+going)|are\s+you\s+(there|ready|online)|can\s+you\s+hear\s+me|are\s+you\s+hear\s+me|do\s+you\s+hear\s+me|hi\s+how\s+are\s+you|hello\s+how\s+are\s+you)\b[\s,.!?]*$/i;

const TRAILING_INCOMPLETE_RE =
  /\b(what\s+is(\s+the)?|what\s+are(\s+the)?|how\s+do(\s+i)?|list\s+(the)?|explain(\s+the)?|the|a|an|for|of|to|in|on|with|and|or)\s*$/i;

let keepAliveTimer: number | null = null;
let startGuardTimer: number | null = null;
let chunkGuardTimer: number | null = null;
let speechAborted = false;

export function isFarewellUtterance(text: string): boolean {
  const cleaned = (text || '').trim().toLowerCase();
  if (!cleaned) return false;
  return FAREWELL_RE.test(cleaned);
}

export function getLocalConversationalReply(normalizedText: string): string | null {
  const text = (normalizedText || '').trim();
  if (!text) return null;

  if (STATUS_RE.test(text)) {
    return 'I am well, Officer, and I can hear you. What Cabotage or vessel compliance question would you like to ask?';
  }

  if (GREETING_RE.test(text)) {
    return 'Hello Officer, Velo here. Ask your Cabotage, waiver, surcharge, or vessel compliance question.';
  }

  return null;
}

export function isActionableComplianceUtterance(normalizedText: string): boolean {
  const text = (normalizedText || '').trim();
  if (!text) return false;

  if (STATUS_RE.test(text) || GREETING_RE.test(text) || isFarewellUtterance(text)) {
    return false;
  }

  if (TRAILING_INCOMPLETE_RE.test(text) && !MARITIME_TERMS_RE.test(text)) {
    return false;
  }

  const words = text.split(/\s+/).filter(Boolean);
  if (words.length < 2) return false;

  if (MARITIME_TERMS_RE.test(text)) {
    return words.length >= 2;
  }

  return words.length >= 3 && !TRAILING_INCOMPLETE_RE.test(text);
}

export function normalizeMaritimeTranscript(rawTranscript: string): string {
  const cleaned = (rawTranscript || '').trim();
  if (!cleaned) return '';

  let normalized = cleaned
    .replace(/\bc\s*a\s*b\s*o\s*t\s*a\s*g\s*e\b/gi, 'cabotage')
    .replace(
      /\b(couple\s+teach|couple\s+reach|capote\s+teach|carpeted|carpetage|carportage|capitec|capote|cabotage\s+stage|capital\s+stage)\b/gi,
      'cabotage'
    )
    .replace(/\b(reg|registration)\b/gi, 'registration');

  if (
    /\b(registration|register|waiver|surcharge|vessel|vessels|nimasa|coastal|trade|compliance|documents|certificate|certificates|crew|ownership)\b/i.test(
      normalized
    )
  ) {
    normalized = normalized.replace(/\b(capital|capitol)\b/gi, 'cabotage');
  }

  normalized = normalized
    .replace(/\bcabotage\s+teach\s+registration\b/gi, 'cabotage registration')
    .replace(/\bcabotage\s+registration\s+registration\b/gi, 'cabotage registration')
    .replace(
      /\bso\s+charge\s+percentage\b/gi,
      'what is the cabotage surcharge percentage on domestic coastal trade'
    )
    .replace(/\b(wafer|weaver)\s+condition(s)?\b/gi, 'waiver condition$2')
    .replace(
      /\bforeign\s+(?:beauty|horned|built\s+this)\s+v(?:essel|essels|is)\b/gi,
      'foreign-built vessel'
    )
    .replace(/\bforeign\s+own\s+v(?:essel|essels|is)\b/gi, 'foreign-owned vessel')
    .replace(/\blocal\s+(?:donage|ponyage|tonnage)\b/gi, 'local tonnage')
    .replace(/\bof\s+show\s+supply\b/gi, 'offshore supply')
    .replace(/\b(constant|coaster|costa|costar|poster|could\s+start)\s+trade\b/gi, 'coastal trade')
    .replace(/\s{2,}/g, ' ')
    .trim();

  return normalized;
}

export function cleanTextForSpeech(text: string): string {
  const withoutCitations = (text || '')
    .replace(/【[^】]+】/g, '')
    .replace(
      /\s*\((?:[^()\n]*\.pdf[^()\n]*,?\s*p\.?\s*(?:\d+|n\/a)|Passage\s*\d+)\)/gi,
      ''
    );

  const lines = withoutCitations
    .split('\n')
    .map((line) =>
      line
        .replace(/^\s*\d+[.)]\s+/, '')
        .replace(/^\s*[-•*]\s+/, '')
        .replace(/[*#_`~]+/g, '')
        .replace(/\bNI\s+NASA\b/gi, 'NIMASA')
        .trim()
    )
    .filter(Boolean);

  return lines
    .join('. ')
    .replace(/,\s*/g, ', ')
    .replace(/\.\s*\./g, '.')
    .replace(/\s{2,}/g, ' ')
    .trim();
}

function splitIntoSpeechChunks(text: string): string[] {
  const cleaned = cleanTextForSpeech(text);
  if (!cleaned) return [];

  const sentences = cleaned
    .split(/(?<=[.!?])\s+/)
    .map((s) => s.trim())
    .filter(Boolean);

  const chunks: string[] = [];
  for (const sentence of sentences) {
    if (sentence.length <= 200) {
      chunks.push(sentence);
    } else {
      const clauses = sentence.split(/,\s+/);
      let current = '';
      for (const clause of clauses) {
        const candidate = current ? `${current}, ${clause}` : clause;
        if (candidate.length > 200 && current) {
          chunks.push(current);
          current = clause;
        } else {
          current = candidate;
        }
      }
      if (current) chunks.push(current);
    }
  }
  return chunks;
}

function clearSpeechTimers(): void {
  if (keepAliveTimer !== null && typeof window !== 'undefined') {
    window.clearInterval(keepAliveTimer);
    keepAliveTimer = null;
  }
  if (startGuardTimer !== null && typeof window !== 'undefined') {
    window.clearTimeout(startGuardTimer);
    startGuardTimer = null;
  }
  if (chunkGuardTimer !== null && typeof window !== 'undefined') {
    window.clearTimeout(chunkGuardTimer);
    chunkGuardTimer = null;
  }
}

export function stopSpeakingImmediately(): void {
  speechAborted = true;
  clearSpeechTimers();
  if (typeof window !== 'undefined' && 'speechSynthesis' in window) {
    try {
      window.speechSynthesis.cancel();
    } catch {
      // Ignore
    }
  }
}
export const stopSpokenReply = stopSpeakingImmediately;

function pickEnglishVoice(): SpeechSynthesisVoice | null {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) return null;
  const voices = window.speechSynthesis.getVoices() || [];
  if (voices.length === 0) return null;

  return (
    voices.find((v) => /en[-_](GB|NG|AU|CA|US)/i.test(v.lang)) ||
    voices.find((v) => /^en/i.test(v.lang)) ||
    voices[0]
  );
}

export function speakAtNormalRate(
  text: string,
  options?: {
    rate?: number;
    onStart?: () => void;
    onDone?: () => void;
  }
): void {
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
    options?.onDone?.();
    return;
  }

  const queue = splitIntoSpeechChunks(text);
  if (queue.length === 0) {
    options?.onDone?.();
    return;
  }

  speechAborted = false;
  clearSpeechTimers();

  const synth = window.speechSynthesis;
  const rate = options?.rate ?? 0.8;

  let started = false;
  let completed = false;
  let index = 0;

  const finishAll = () => {
    if (completed) return;
    completed = true;
    clearSpeechTimers();
    options?.onDone?.();
  };

  startGuardTimer = window.setTimeout(() => {
    if (!started && !completed && !speechAborted) {
      finishAll();
    }
  }, 1100);

  keepAliveTimer = window.setInterval(() => {
    if (speechAborted || completed) {
      clearSpeechTimers();
      return;
    }
    try {
      if (synth.paused) synth.resume();
    } catch {
      // Ignore
    }
  }, 2500);

  const speakNext = () => {
    if (chunkGuardTimer !== null) {
      window.clearTimeout(chunkGuardTimer);
      chunkGuardTimer = null;
    }

    if (speechAborted || completed || index >= queue.length) {
      finishAll();
      return;
    }

    const segment = queue[index];
    index += 1;

    const utterance = new SpeechSynthesisUtterance(segment);
    const chosenVoice = pickEnglishVoice();
    utterance.lang = chosenVoice?.lang || 'en-US';
    utterance.rate = rate;
    utterance.pitch = 0.97;
    utterance.volume = 1.0;
    if (chosenVoice) {
      utterance.voice = chosenVoice;
    }

    let segmentFinished = false;
    const advanceSegment = () => {
      if (segmentFinished) return;
      segmentFinished = true;
      if (chunkGuardTimer !== null) {
        window.clearTimeout(chunkGuardTimer);
        chunkGuardTimer = null;
      }
      if (speechAborted || completed) {
        finishAll();
        return;
      }
      if (index < queue.length) {
        window.setTimeout(speakNext, 140);
      } else {
        finishAll();
      }
    };

    // Per-chunk guard so long full responses never cut off early
    chunkGuardTimer = window.setTimeout(advanceSegment, 12000);

    utterance.onstart = () => {
      if (startGuardTimer !== null) {
        window.clearTimeout(startGuardTimer);
        startGuardTimer = null;
      }
      if (!started) {
        started = true;
        options?.onStart?.();
      }
    };
    utterance.onend = advanceSegment;
    utterance.onerror = advanceSegment;

    try {
      if (synth.paused) synth.resume();
      synth.speak(utterance);
    } catch {
      advanceSegment();
    }
  };

  try {
    if (synth.speaking || synth.pending) {
      synth.cancel();
    }
  } catch {
    // Ignore
  }

  speakNext();
}
export const speakAtNormalPace = speakAtNormalRate;