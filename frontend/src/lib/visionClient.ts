export interface VesselDetectionItem {
  label: string;
  confidence: number | null;
  bbox?: number[];
}

export interface VisionInspectionResult {
  detectedClass: string;
  confidence: number | null;
  detections: VesselDetectionItem[];
  briefing: string;
  grounded: boolean;
  chunksCount: number;
  sources: string[];
}

const BRIEFING_KEYS = [
  'compliance_briefing',
  'briefing',
  'briefing_text',
  'compliance_summary',
  'compliance_answer',
  'rag_response',
  'answer',
  'response',
  'summary',
  'analysis',
  'output',
  'result',
  'explanation',
  'markdown',
  'content',
  'text',
];

function parseSources(data: Record<string, unknown>): string[] {
  const results: string[] = [];
  const seen = new Set<string>();

  const addSource = (doc?: unknown, page?: unknown, fallback?: unknown) => {
    const docStr = typeof doc === 'string' && doc.trim() ? doc.trim() : '';
    const pageStr =
      typeof page === 'number' && Number.isFinite(page)
        ? `p.${page}`
        : typeof page === 'string' && page.trim()
        ? page.trim()
        : '';

    let formatted = '';
    if (docStr && pageStr) {
      formatted = `(${docStr}, ${pageStr})`;
    } else if (docStr) {
      formatted = `(${docStr})`;
    } else if (
      typeof fallback === 'string' &&
      fallback.trim() &&
      !fallback.toLowerCase().includes('undefined')
    ) {
      formatted = fallback.trim().startsWith('(')
        ? fallback.trim()
        : `(${fallback.trim()})`;
    }

    if (formatted && !seen.has(formatted)) {
      seen.add(formatted);
      results.push(formatted);
    }
  };

  for (const key of ['citations', 'chunks', 'sources']) {
    const arr = data[key];
    if (Array.isArray(arr) && arr.length > 0) {
      for (const item of arr) {
        if (item && typeof item === 'object') {
          const obj = item as Record<string, unknown>;
          addSource(
            obj.source_pdf ?? obj.source ?? obj.source_name ?? obj.filename ?? obj.doc_id,
            obj.page_number ?? obj.page
          );
        } else {
          addSource(undefined, undefined, item);
        }
      }
      if (results.length > 0) break;
    }
  }

  return results;
}

function parseDetections(data: Record<string, unknown>): VesselDetectionItem[] {
  const rawList = Array.isArray(data.detections)
    ? data.detections
    : Array.isArray(data.boxes)
    ? data.boxes
    : Array.isArray(data.predictions)
    ? data.predictions
    : [];

  return rawList
    .filter((entry): entry is Record<string, unknown> => Boolean(entry && typeof entry === 'object'))
    .map((entry) => {
      const labelRaw = entry.label ?? entry.class_name ?? entry.class ?? 'vessel';
      const confRaw = entry.confidence ?? entry.score;
      const confidence =
        typeof confRaw === 'number' && Number.isFinite(confRaw)
          ? confRaw
          : typeof confRaw === 'string' && confRaw.trim() !== '' && !Number.isNaN(Number(confRaw))
          ? Number(confRaw)
          : null;

      const bbox = Array.isArray(entry.bbox)
        ? entry.bbox.filter((n): n is number => typeof n === 'number')
        : undefined;

      return {
        label: String(labelRaw),
        confidence,
        bbox,
      };
    });
}

function findNestedBriefing(value: unknown, depth = 0): string | null {
  if (depth > 4 || value === null || value === undefined) return null;

  if (typeof value === 'string') {
    const trimmed = value.trim();
    return trimmed.length > 0 ? trimmed : null;
  }

  if (Array.isArray(value)) {
    const parts: string[] = [];
    for (const item of value) {
      const found = findNestedBriefing(item, depth + 1);
      if (found) parts.push(found);
    }
    return parts.length > 0 ? parts.join('\n\n') : null;
  }

  if (typeof value === 'object') {
    const obj = value as Record<string, unknown>;
    for (const key of BRIEFING_KEYS) {
      if (key in obj) {
        const found = findNestedBriefing(obj[key], depth + 1);
        if (found) return found;
      }
    }
    for (const [k, v] of Object.entries(obj)) {
      if (k === 'image_base64' || k === 'bbox' || k === 'detections' || k === 'boxes') {
        continue;
      }
      if (v && typeof v === 'object') {
        const found = findNestedBriefing(v, depth + 1);
        if (found) return found;
      }
    }
  }

  return null;
}

function extractBriefingText(
  data: Record<string, unknown>,
  detectedClass: string,
  confidence: number | null,
  detectionsCount: number
): string {
  const nestedText = findNestedBriefing(data);
  if (nestedText) {
    return nestedText;
  }

  return `Detected ${detectionsCount} item(s). Primary class: ${detectedClass}${
    confidence !== null ? ` (confidence ${confidence.toFixed(2)})` : ''
  }.`;
}

async function fileToBase64(file: File): Promise<string> {
  const buffer = await file.arrayBuffer();
  const bytes = new Uint8Array(buffer);
  let binary = '';
  const chunkSize = 0x8000;
  for (let i = 0; i < bytes.length; i += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunkSize));
  }
  return btoa(binary);
}

export async function inspectVesselImage(params: {
  file: File;
  vesselClass?: string;
  streamId?: string;
  question?: string;
  baseUrl?: string;
}): Promise<VisionInspectionResult> {
  const baseUrl = params.baseUrl ?? 'http://127.0.0.1:8001';
  const effectiveStreamId = (params.streamId || params.file.name).trim();
  const effectiveClass = (params.vesselClass || 'tanker').trim();
  const effectiveQuestion = (params.question || '').trim();

  const base64Image = await fileToBase64(params.file);
  const payload: Record<string, unknown> = {
    filename: params.file.name,
    image_base64: base64Image,
    vessel_class: effectiveClass,
    stream_id: effectiveStreamId,
  };
  if (effectiveQuestion) {
    payload.question = effectiveQuestion;
    payload.query = effectiveQuestion;
  }

  const response = await fetch(`${baseUrl}/api/detect`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const rawErr = await response.text();
    throw new Error(`HTTP ${response.status}: ${rawErr || 'Bad Request'}`);
  }

  const data = (await response.json()) as Record<string, unknown>;
  const detections = parseDetections(data);

  const topDetection = detections[0];
  const fallbackConf =
    typeof data.confidence === 'number' && Number.isFinite(data.confidence)
      ? data.confidence
      : typeof data.top_confidence === 'number' && Number.isFinite(data.top_confidence)
      ? data.top_confidence
      : null;

  const confidence = topDetection?.confidence ?? fallbackConf;

  const detectedClass =
    topDetection?.label ||
    (typeof data.predicted_class === 'string' && data.predicted_class.trim()
      ? data.predicted_class.trim()
      : typeof data.vessel_class === 'string' && data.vessel_class.trim()
      ? data.vessel_class.trim()
      : effectiveClass);

  const briefing = extractBriefingText(
    data,
    detectedClass,
    confidence,
    detections.length
  );

  const chunksCount = Array.isArray(data.chunks)
    ? data.chunks.length
    : typeof data.retrieved_chunks === 'number'
    ? data.retrieved_chunks
    : 3;

  return {
    detectedClass,
    confidence,
    detections,
    briefing,
    grounded: data.grounded !== false,
    chunksCount,
    sources: parseSources(data),
  };
}