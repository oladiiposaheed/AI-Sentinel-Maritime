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


def post_compliance_query(
    base_url: str,
    question: str,
    vessel_class: str | None = 'supply_vessel',
    detection_context: dict[str, Any] | str | None = None,
    top_k: int | None = 5,
    method: str | None = None,
    timeout: float = 180.0,
) -> tuple[int, dict[str, Any]]:
    '''Send a POST request to /api/compliance/query and parse the JSON response.'''
    endpoint = f'{base_url.rstrip("/")}/api/compliance/query'
    payload: dict[str, Any] = {
        'question': question,
        'vessel_class': vessel_class,
        'detection_context': detection_context,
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
    '''Run the /api/compliance/query smoke check and print key response fields.'''
    parser = argparse.ArgumentParser(
        description='Smoke test for AI Sentinel Maritime /api/compliance/query endpoint.'
    )
    parser.add_argument(
        '--base-url',
        default='http://127.0.0.1:8001',
        help='Base URL of the running compliance API server.',
    )
    parser.add_argument(
        '--question',
        default='What are the Cabotage licensing requirements, exemptions, and penalties?',
        help='Compliance question to send.',
    )
    parser.add_argument(
        '--vessel-class',
        default='supply_vessel',
        help='Optional vessel class context.',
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

    status_code, body = post_compliance_query(
        base_url=args.base_url,
        question=args.question,
        vessel_class=args.vessel_class,
        detection_context={'confidence': 0.91, 'source': 'smoke_api_query'},
        top_k=args.top_k,
        method=args.method,
        timeout=args.timeout,
    )

    print('HTTP Status:', status_code)
    print('Grounded:', body.get('grounded'))
    print('Coverage Complete:', body.get('coverage_complete'))
    print('Retrieval Attempts:', body.get('retrieval_attempts'))
    print('Retrieved Chunks:', body.get('retrieved_chunks'))
    print('Missing Aspects:', body.get('missing_aspects'))
    print('Citations:', body.get('citations'))
    print('Vessel Context:', body.get('vessel_context'))
    print('\nAnswer:\n', body.get('answer'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())