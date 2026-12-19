'use client';

export interface ConversationTurn {
  role: 'user' | 'assistant';
  content: string;
}

export interface ComplianceQueryRequest {
  question: string;
  vessel_class?: string | null;
  history?: ConversationTurn[];
  detection_context?: Record<string, unknown> | null;
  top_k?: number;
  method?: string | null;
}

export interface ComplianceResult {
  answer: string;
  grounded?: boolean;
  coverage_complete?: boolean;
  retrieval_attempts?: number;
  retrieved_chunks?: number;
  citations?: string[];
  missing_aspects?: string[];
  vessel_context?: string | null;
}

export interface ComplianceQueryResponse extends ComplianceResult {
  status?: string;
}

export interface DetectVesselRequest {
  vessel_class: string;
  confidence: number;
  image_name?: string | null;
  question?: string | null;
  top_k?: number;
  method?: string | null;
  file?: File | null;
}

export interface DetectVesselResponse {
  status: string;
  vessel_class: string;
  confidence: number;
  image_name?: string | null;
  detector_backend?: string | null;
  compliance: ComplianceResult | null;
}

export interface TranscribeResponse {
  transcript: string;
  provider: string;
  model: string;
}

export interface SpeakResponse {
  text: string;
  provider: string;
  audio_base64?: string | null;
  mime_type?: string | null;
}

export interface HealthResponse {
  status?: string;
  service?: string;
  port?: number;
  index_exists?: boolean;
}

export interface VoiceConfigResponse {
  livekit_configured?: boolean;
  livekit_url?: string | null;
  stt_provider?: string | null;
  tts_provider?: string | null;
}

const API_BASE = (
  process.env.NEXT_PUBLIC_API_BASE_URL ?? 'http://127.0.0.1:8001'
).replace(/\/+$/, '');

async function parseErrorDetail(res: Response): Promise<string> {
  try {
    const text = await res.text();
    return text ? `HTTP ${res.status}: ${text}` : `HTTP ${res.status} (${res.statusText})`;
  } catch {
    return `HTTP ${res.status} (${res.statusText})`;
  }
}

export async function queryCompliance(
  payload: ComplianceQueryRequest
): Promise<ComplianceQueryResponse> {
  const normalizedQuestion = payload.question.trim();
  const body: Record<string, unknown> = {
    question: normalizedQuestion,
    vessel_class: payload.vessel_class ?? null,
    history: payload.history ?? [],
    top_k: payload.top_k ?? 5,
  };
  if (payload.detection_context !== undefined) {
    body.detection_context = payload.detection_context;
  }
  if (payload.method) {
    body.method = payload.method;
  }

  const res = await fetch(`${API_BASE}/api/compliance/query`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(body),
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }

  return (await res.json()) as ComplianceQueryResponse;
}

export async function detectVesselCompliance(
  payload: DetectVesselRequest
): Promise<DetectVesselResponse> {
  const trimmedQ =
    typeof payload.question === 'string' ? payload.question.trim() : '';
  const normalizedQuestion = trimmedQ ? trimmedQ : null;
  const normalizedImageName =
    typeof payload.image_name === 'string' && payload.image_name.trim()
      ? payload.image_name.trim()
      : null;

  let res: Response;

  if (payload.file) {
    const formData = new FormData();
    formData.append('file', payload.file, payload.file.name);
    formData.append('vessel_class', payload.vessel_class);
    formData.append('confidence', String(payload.confidence));
    if (normalizedImageName) {
      formData.append('image_name', normalizedImageName);
    }
    if (normalizedQuestion !== null) {
      formData.append('question', normalizedQuestion);
    }
    if (payload.top_k !== undefined) {
      formData.append('top_k', String(payload.top_k));
    }
    if (payload.method) {
      formData.append('method', payload.method);
    }

    res = await fetch(`${API_BASE}/api/detect`, {
      method: 'POST',
      headers: {
        Accept: 'application/json',
      },
      body: formData,
    });
  } else {
    const jsonBody: Record<string, unknown> = {
      vessel_class: payload.vessel_class,
      confidence: payload.confidence,
      image_name: normalizedImageName,
      question: normalizedQuestion,
      top_k: payload.top_k ?? 5,
    };
    if (payload.method) {
      jsonBody.method = payload.method;
    }

    res = await fetch(`${API_BASE}/api/detect`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Accept: 'application/json',
      },
      body: JSON.stringify(jsonBody),
    });
  }

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }

  return (await res.json()) as DetectVesselResponse;
}

export async function transcribeVoiceBlob(
  blob: Blob,
  mimeType = 'audio/webm'
): Promise<TranscribeResponse> {
  const ext = mimeType.includes('mp4')
    ? 'mp4'
    : mimeType.includes('ogg')
      ? 'ogg'
      : mimeType.includes('wav')
        ? 'wav'
        : 'webm';
  const formData = new FormData();
  formData.append('file', blob, `voice_input.${ext}`);
  formData.append('mime_type', mimeType);

  const res = await fetch(`${API_BASE}/api/voice/transcribe`, {
    method: 'POST',
    headers: {
      Accept: 'application/json',
    },
    body: formData,
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }

  return (await res.json()) as TranscribeResponse;
}

export async function speakReplyText(text: string): Promise<SpeakResponse> {
  const res = await fetch(`${API_BASE}/api/voice/speak`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify({ text }),
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }

  return (await res.json()) as SpeakResponse;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`, {
    method: 'GET',
    headers: {
      Accept: 'application/json',
    },
    cache: 'no-store',
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }

  return (await res.json()) as HealthResponse;
}

export async function fetchVoiceConfig(): Promise<VoiceConfigResponse> {
  const res = await fetch(`${API_BASE}/api/voice/config`, {
    method: 'GET',
    headers: {
      Accept: 'application/json',
    },
    cache: 'no-store',
  });

  if (!res.ok) {
    throw new Error(await parseErrorDetail(res));
  }

  return (await res.json()) as VoiceConfigResponse;
}