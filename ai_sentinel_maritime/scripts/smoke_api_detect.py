from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any
import urllib.error
import urllib.request

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def post_detect_query(
    base_url: str,
    vessel_class: str = 'supply_vessel',
    confidence: float = 0.91,
    image_name: str | None = 'sentinel_frame_001.jpg',
    question: str | None = (
        'What Cabotage licensing, waiver, and penalty rules apply to this detected vessel?'
    ),
    top_k: int | None = 5,
    method: str | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any]]:
    '''Send a POST request to /api/detect; omit compliance when question is blank/None.'''
    endpoint = f'{base_url.rstrip("/")}/api/detect'
    cleaned_question = question.strip() if isinstance(question, str) else question
    normalized_question = cleaned_question if cleaned_question else None

    payload: dict[str, Any] = {
        'vessel_class': vessel_class,
        'confidence': confidence,
        'image_name': image_name,
        'question': normalized_question,
        'top_k': top_k,
    }
    if method:
        payload['method'] = method

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode('utf-8'),
        headers={
            'Content-Type': 'application/json',
            'Accept': 'application/json',
        },
        method='POST',
    )

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_body = resp.read().decode('utf-8')
            parsed = json.loads(raw_body) if raw_body.strip() else {}
            return resp.status, parsed
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode('utf-8', errors='replace')
        raise RuntimeError(f'HTTP {exc.code} from {endpoint}: {err_body}') from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(
            f'Could not connect to {endpoint} ({exc.reason}). '
            'Verify Django runserver is running on port 8001.'
        ) from exc


def main() -> int:
    '''Run the /api/detect smoke test in compliance or detection-only mode.'''
    parser = argparse.ArgumentParser(
        description='Smoke test for AI Sentinel Maritime /api/detect endpoint.'
    )
    parser.add_argument(
        '--base-url',
        default='http://127.0.0.1:8001',
        help='Base URL of the running compliance API server.',
    )
    parser.add_argument(
        '--vessel-class',
        default='supply_vessel',
        help='Detected vessel class.',
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.91,
        help='Detection confidence score between 0.0 and 1.0.',
    )
    parser.add_argument(
        '--image-name',
        default='sentinel_frame_001.jpg',
        help='Optional source image filename.',
    )
    parser.add_argument(
        '--question',
        default=(
            'What Cabotage licensing, waiver, and penalty rules apply to this detected vessel?'
        ),
        help='Compliance question; pass "" for detection-only mode (compliance: null).',
    )
    parser.add_argument(
        '--top-k',
        type=int,
        default=5,
        help='Number of top chunks requested.',
    )
    parser.add_argument(
        '--method',
        default=None,
        help='Optional retrieval method override.',
    )
    parser.add_argument(
        '--timeout',
        type=float,
        default=180.0,
        help='Request timeout in seconds.',
    )
    args = parser.parse_args()

    status_code, body = post_detect_query(
        base_url=args.base_url,
        vessel_class=args.vessel_class,
        confidence=args.confidence,
        image_name=args.image_name,
        question=args.question,
        top_k=args.top_k,
        method=args.method,
        timeout=args.timeout,
    )

    print('HTTP Status:', status_code)
    print('Detect Status:', body.get('status'))
    print('Vessel Class:', body.get('vessel_class'))
    print('Confidence:', body.get('confidence'))
    print('Image Name:', body.get('image_name'))

    compliance = body.get('compliance')
    if compliance is None:
        print('Compliance: None (detection-only mode)')
        return 0

    print('Grounded:', compliance.get('grounded'))
    print('Coverage Complete:', compliance.get('coverage_complete'))
    print('Retrieval Attempts:', compliance.get('retrieval_attempts'))
    print('Retrieved Chunks:', compliance.get('retrieved_chunks'))
    print('Missing Aspects:', compliance.get('missing_aspects'))
    print('Citations:', compliance.get('citations'))
    print('Vessel Context:', compliance.get('vessel_context'))
    print('\nCompliance Answer:\n', compliance.get('answer'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())