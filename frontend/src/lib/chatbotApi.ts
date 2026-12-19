export interface ChatTurn {
  role: 'user' | 'assistant' | 'system';
  content: string;
}

export interface SourceCitation {
  source_pdf?: string;
  page_number?: number | null;
  score?: number | null;
}

export interface ChatQueryResponse {
  answer: string;
  grounded: boolean;
  citations: SourceCitation[];
  retrieved_chunks: number;
  session_id?: string | null;
}

export interface VoiceSpeakResponse {
  provider: string;
  model: string | null;
  mime_type: string | null;
  audio_base64: string | null;
  text: string;
}

function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_COMPLIANCE_API_URL?.trim();
  if (configured) {
    return configured.replace(/\/+$/, '');
  }
  return '/api';
}

export function formatCitationLabel(cite: SourceCitation): string {
  const doc = (cite.source_pdf || '').trim();
  if (!doc) return '';
  if (typeof cite.page_number === 'number' && Number.isFinite(cite.page_number)) {
    return `(${doc}, p.${cite.page_number})`;
  }
  return `(${doc})`;
}

export async function sendChatQuery(params: {
  question: string;
  history?: ChatTurn[];
  sessionId?: string;
  topK?: number;
}): Promise<ChatQueryResponse> {
  const baseUrl = getApiBaseUrl();
  const res = await fetch(`${baseUrl}/compliance/query`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      question: params.question,
      query: params.question,
      history: params.history ?? [],
      session_id: params.sessionId,
      top_k: params.topK,
    }),
  });

  if (!res.ok) {
    const errText = await res.text().catch(() => '');
    throw new Error(errText || `Request failed with status ${res.status}`);
  }

  return (await res.json()) as ChatQueryResponse;
}

export async function synthesizeVoiceReply(
  text: string,
  voice?: string
): Promise<VoiceSpeakResponse> {
  const baseUrl = getApiBaseUrl();
  const res = await fetch(`${baseUrl}/voice/speak`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      text,
      ...(voice ? { voice } : {}),
    }),
  });

  if (!res.ok) {
    throw new Error(`Speech synthesis failed with status ${res.status}`);
  }

  return (await res.json()) as VoiceSpeakResponse;
}