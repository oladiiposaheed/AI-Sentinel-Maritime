import argparse
import json
import mimetypes
from pathlib import Path
from urllib.request import Request, urlopen
import uuid


def _encode_multipart(field_name: str, filename: str, content: bytes) -> tuple[bytes, str]:
    '''Build a multipart/form-data payload for a single file upload.'''
    boundary = f'----SentinelBoundary{uuid.uuid4().hex}'
    mime_type = mimetypes.guess_type(filename)[0] or 'application/octet-stream'

    # Assemble multipart header, file bytes, and closing boundary
    lines = [
        f'--{boundary}\r\n'.encode('utf-8'),
        f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'.encode('utf-8'),
        f'Content-Type: {mime_type}\r\n\r\n'.encode('utf-8'),
        content,
        f'\r\n--{boundary}--\r\n'.encode('utf-8'),
    ]
    body = b''.join(lines)
    return body, f'multipart/form-data; boundary={boundary}'


def check_health(base_url: str) -> None:
    '''Hit GET /api/health and print the JSON response.'''
    url = f'{base_url.rstrip("/")}/api/health'
    with urlopen(url, timeout=15.0) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    print('Health:', data)


def check_detect(base_url: str, image_path: Path, conf_threshold: float = 0.5) -> None:
    '''Hit POST /api/detect with an image file and print detections.'''
    if not image_path.is_file():
        raise FileNotFoundError(f'Image file not found: {image_path}')

    # Read image bytes and send as multipart form data
    url = f'{base_url.rstrip("/")}/api/detect?conf_threshold={conf_threshold}'
    raw = image_path.read_bytes()
    body, content_type = _encode_multipart('file', image_path.name, raw)

    req = Request(url, data=body, headers={'Content-Type': content_type}, method='POST')
    with urlopen(req, timeout=60.0) as resp:
        data = json.loads(resp.read().decode('utf-8'))
    print('Detect:', json.dumps(data, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Smoke test sentinel-ml API endpoints.')
    parser.add_argument('--url', default='http://127.0.0.1:8000', help='Base API URL.')
    parser.add_argument('--image', required=True, type=Path, help='Path to test image.')
    parser.add_argument('--conf', type=float, default=0.5, help='Confidence threshold.')
    args = parser.parse_args()

    check_health(args.url)
    check_detect(args.url, args.image, args.conf)