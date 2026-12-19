from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.smoke_api_detect import post_detect_query
from scripts.smoke_api_query import post_compliance_query


def _print_banner(title: str) -> None:
    '''Print a clear section header for each smoke check.'''
    print('\n' + '=' * 72)
    print(title)
    print('=' * 72)


def run_all_smoke_checks(
    base_url: str,
    vessel_class: str,
    confidence: float,
    image_name: str | None,
    query_question: str,
    detect_question: str,
    top_k: int | None,
    method: str | None,
    timeout: float,
) -> int:
    '''Execute all three smoke checks sequentially and print concise summaries.'''
    failures = 0

    # 1. /api/compliance/query check
    _print_banner('1/3 — POST /api/compliance/query')
    try:
        status_code, body = post_compliance_query(
            base_url=base_url,
            question=query_question,
            vessel_class=vessel_class,
            detection_context={'confidence': confidence, 'source': 'smoke_api_all'},
            top_k=top_k,
            method=method,
            timeout=timeout,
        )
        print('HTTP Status:', status_code)
        print('Grounded:', body.get('grounded'))
        print('Coverage Complete:', body.get('coverage_complete'))
        print('Retrieval Attempts:', body.get('retrieval_attempts'))
        print('Retrieved Chunks:', body.get('retrieved_chunks'))
        print('Citations:', body.get('citations'))
        print('Vessel Context:', body.get('vessel_context'))
        answer_preview = str(body.get('answer') or '').strip().splitlines()
        print('Answer Preview:', answer_preview[0] if answer_preview else '')
        if status_code != 200 or not body.get('grounded'):
            failures += 1
    except Exception as exc:
        failures += 1
        print('FAILED (/api/compliance/query):', exc)

    # 2. /api/detect with compliance question
    _print_banner('2/3 — POST /api/detect (with compliance question)')
    try:
        status_code, body = post_detect_query(
            base_url=base_url,
            vessel_class=vessel_class,
            confidence=confidence,
            image_name=image_name,
            question=detect_question,
            top_k=top_k,
            method=method,
            timeout=timeout,
        )
        compliance: dict[str, Any] = body.get('compliance') or {}
        print('HTTP Status:', status_code)
        print('Detect Status:', body.get('status'))
        print('Vessel Class:', body.get('vessel_class'))
        print('Confidence:', body.get('confidence'))
        print('Grounded:', compliance.get('grounded'))
        print('Coverage Complete:', compliance.get('coverage_complete'))
        print('Retrieval Attempts:', compliance.get('retrieval_attempts'))
        print('Retrieved Chunks:', compliance.get('retrieved_chunks'))
        print('Citations:', compliance.get('citations'))
        print('Vessel Context:', compliance.get('vessel_context'))
        if status_code != 200 or body.get('status') != 'ok' or compliance is None:
            failures += 1
    except Exception as exc:
        failures += 1
        print('FAILED (/api/detect with question):', exc)

    # 3. /api/detect in detection-only mode (question="")
    _print_banner('3/3 — POST /api/detect (detection-only mode, question="")')
    try:
        status_code, body = post_detect_query(
            base_url=base_url,
            vessel_class=vessel_class,
            confidence=confidence,
            image_name=image_name,
            question='',
            top_k=top_k,
            method=method,
            timeout=timeout,
        )
        compliance_val = body.get('compliance')
        print('HTTP Status:', status_code)
        print('Detect Status:', body.get('status'))
        print('Vessel Class:', body.get('vessel_class'))
        print('Confidence:', body.get('confidence'))
        print('Image Name:', body.get('image_name'))
        print('Compliance:', compliance_val)
        if status_code != 200 or body.get('status') != 'ok' or compliance_val is not None:
            failures += 1
    except Exception as exc:
        failures += 1
        print('FAILED (/api/detect detection-only):', exc)

    _print_banner('Summary')
    print('Total Failures:', failures)
    return 1 if failures else 0


def main() -> int:
    '''Parse CLI arguments and run the full smoke suite.'''
    parser = argparse.ArgumentParser(
        description='Run combined smoke checks for AI Sentinel Maritime API endpoints.'
    )
    parser.add_argument(
        '--base-url',
        default='http://127.0.0.1:8001',
        help='Base URL of the running compliance API server.',
    )
    parser.add_argument(
        '--vessel-class',
        default='supply_vessel',
        help='Vessel class sent across checks.',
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
        help='Source image filename for /api/detect checks.',
    )
    parser.add_argument(
        '--query-question',
        default=(
            'What are the Cabotage licensing requirements, exemptions, and penalties?'
        ),
        help='Question sent to /api/compliance/query.',
    )
    parser.add_argument(
        '--detect-question',
        default=(
            'What Cabotage licensing, waiver, and penalty rules apply to this detected vessel?'
        ),
        help='Question sent to /api/detect during compliance check #2.',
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
        help='Per-request timeout in seconds.',
    )
    args = parser.parse_args()

    return run_all_smoke_checks(
        base_url=args.base_url,
        vessel_class=args.vessel_class,
        confidence=args.confidence,
        image_name=args.image_name,
        query_question=args.query_question,
        detect_question=args.detect_question,
        top_k=args.top_k,
        method=args.method,
        timeout=args.timeout,
    )


if __name__ == '__main__':
    raise SystemExit(main())