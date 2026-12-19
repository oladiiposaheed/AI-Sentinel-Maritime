import importlib.util
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

from asgiref.sync import sync_to_async
import cv2
from django.conf import settings as django_settings
from django.core.asgi import get_asgi_application
import django
from django.urls import path
import numpy as np
import onnxruntime as ort
from pydantic import BaseModel

# Put project root and backend folder on sys.path before calling django.setup()
ROOT_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = ROOT_DIR / 'backend'
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Strip accidental whitespace from DJANGO_SETTINGS_MODULE
settings_mod = os.environ.get('DJANGO_SETTINGS_MODULE', 'sentinel_core.settings').strip()
os.environ['DJANGO_SETTINGS_MODULE'] = settings_mod or 'sentinel_core.settings'

if importlib.util.find_spec(os.environ['DJANGO_SETTINGS_MODULE']) is None and not django_settings.configured:
    # Fallback standalone Django configuration if sentinel_core package is missing
    django_settings.configure(
        DEBUG=os.getenv('DJANGO_DEBUG', 'false').strip().lower() == 'true',
        SECRET_KEY=os.getenv('DJANGO_SECRET_KEY', 'sentinel-ml-dev-secret-key'),
        ALLOWED_HOSTS=['*'],
        ROOT_URLCONF=__name__,
        INSTALLED_APPS=[
            'django.contrib.contenttypes',
            'django.contrib.auth',
            'ninja',
            'maritime',
        ],
        DATABASES={
            'default': {
                'ENGINE': 'django.db.backends.sqlite3',
                'NAME': str(BACKEND_DIR / 'db.sqlite3'),
            }
        },
        MIDDLEWARE=[
            'django.middleware.common.CommonMiddleware',
        ],
    )

django.setup()

# Import Django Ninja and ORM models only after django.setup() completes
from maritime.models import BoundingBox, DetectionEvent, VesselClass  # noqa: E402
from ninja import File, NinjaAPI, UploadedFile  # noqa: E402
from ninja.errors import HttpError  # noqa: E402

ONNX_PATH = ROOT_DIR / 'models' / 'sentinel_detector.onnx'

LABEL_MAP: Dict[int, str] = {
    1: VesselClass.ORE_CARRIER,
    2: VesselClass.BULK_CARGO,
    3: VesselClass.GENERAL_CARGO,
    4: VesselClass.CONTAINER_SHIP,
    5: VesselClass.FISHING_BOAT,
    6: VesselClass.PASSENGER_SHIP,
}


class BoxOut(BaseModel):
    '''Single predicted bounding box in response.'''

    id: int
    label_id: int
    vessel_class: str
    vessel_class_label: str
    confidence: float
    x_min: float
    y_min: float
    x_max: float
    y_max: float


class DetectOut(BaseModel):
    '''Detection response returned to client.'''

    event_id: int
    source_name: str
    width: int
    height: int
    inference_time_ms: float
    detections: List[BoxOut]


def _load_onnx_session() -> Tuple[ort.InferenceSession, str]:
    '''Create and cache the ONNX Runtime CPU session.'''
    # Load ONNX Runtime CPU session once and reuse across requests
    if not ONNX_PATH.is_file():
        raise RuntimeError(f'Missing ONNX model: {ONNX_PATH}')

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    session = ort.InferenceSession(
        str(ONNX_PATH),
        sess_options=opts,
        providers=['CPUExecutionProvider'],
    )
    input_name = session.get_inputs()[0].name
    return session, input_name


_ONNX_SESSION: ort.InferenceSession | None = None
_ONNX_INPUT_NAME: str | None = None


def _get_onnx_session() -> Tuple[ort.InferenceSession, str]:
    '''Lazily initialize the ONNX session on first request.'''
    global _ONNX_SESSION, _ONNX_INPUT_NAME
    if _ONNX_SESSION is None or _ONNX_INPUT_NAME is None:
        _ONNX_SESSION, _ONNX_INPUT_NAME = _load_onnx_session()
    return _ONNX_SESSION, _ONNX_INPUT_NAME


def _prep_image(raw: bytes, size: int = 640) -> Tuple[np.ndarray, int, int]:
    '''Decode image bytes into a (1, 3, size, size) float32 tensor.'''
    # Decode bytes via OpenCV, convert BGR to RGB, and resize to square input
    arr = np.frombuffer(raw, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Invalid image file.')

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size))
    chw = np.transpose(resized.astype(np.float32) / 255.0, (2, 0, 1))
    nchw = np.expand_dims(np.ascontiguousarray(chw), axis=0)
    return nchw, size, size


def _parse_boxes(
    boxes_out: np.ndarray,
    labels_out: np.ndarray,
    scores_out: np.ndarray,
    conf_thresh: float,
    width: int,
    height: int,
) -> List[Dict[str, Any]]:
    '''Filter ONNX outputs by confidence and clamp box coordinates.'''
    # Handle both (N, 5) with batch index and (N, 4) plain box coordinates
    coords = boxes_out[:, 1:5] if boxes_out.ndim == 2 and boxes_out.shape[1] == 5 else boxes_out
    labels_flat = labels_out.reshape(-1)
    scores_flat = scores_out.reshape(-1)

    items: List[Dict[str, Any]] = []
    for i in range(len(scores_flat)):
        score = float(scores_flat[i])
        if score < conf_thresh:
            continue

        label_id = int(round(float(labels_flat[i])))
        if label_id <= 0:
            continue

        x1, y1, x2, y2 = [float(v) for v in coords[i]]
        x_min = max(0.0, min(float(width), x1))
        y_min = max(0.0, min(float(height), y1))
        x_max = max(0.0, min(float(width), x2))
        y_max = max(0.0, min(float(height), y2))

        if x_max <= x_min or y_max <= y_min:
            continue

        items.append(
            {
                'label_id': label_id,
                'vessel_class': LABEL_MAP.get(label_id, VesselClass.UNKNOWN),
                'confidence': round(score, 4),
                'x_min': x_min,
                'y_min': y_min,
                'x_max': x_max,
                'y_max': y_max,
            }
        )
    return items


def _save_to_django(
    source_name: str,
    width: int,
    height: int,
    elapsed_ms: float,
    conf_thresh: float,
    items: List[Dict[str, Any]],
) -> DetectOut:
    '''Save DetectionEvent and BoundingBox rows in Django ORM.'''
    # Create parent DetectionEvent row first
    event = DetectionEvent.objects.create(
        source_name=source_name,
        image_width=width,
        image_height=height,
        model_version='sentinel_detector.onnx',
        inference_time_ms=elapsed_ms,
        confidence_threshold=conf_thresh,
    )

    # Create child BoundingBox rows linked to the event
    box_objs = [
        BoundingBox(
            event=event,
            label_id=d['label_id'],
            vessel_class=d['vessel_class'],
            confidence=d['confidence'],
            x_min=d['x_min'],
            y_min=d['y_min'],
            x_max=d['x_max'],
            y_max=d['y_max'],
        )
        for d in items
    ]
    saved_boxes = BoundingBox.objects.bulk_create(box_objs)

    out_boxes = [
        BoxOut(
            id=b.id,
            label_id=b.label_id,
            vessel_class=b.vessel_class,
            vessel_class_label=b.get_vessel_class_display(),
            confidence=b.confidence,
            x_min=b.x_min,
            y_min=b.y_min,
            x_max=b.x_max,
            y_max=b.y_max,
        )
        for b in saved_boxes
    ]

    return DetectOut(
        event_id=event.id,
        source_name=event.source_name,
        width=event.image_width,
        height=event.image_height,
        inference_time_ms=elapsed_ms,
        detections=out_boxes,
    )


api = NinjaAPI(title='Sentinel Maritime API', urls_namespace='sentinel_ml_api')


@api.get('/health')
def health(request: Any) -> Dict[str, Any]:
    '''Return API and ONNX model status.'''
    # Check whether the ONNX model file exists on disk
    return {'status': 'ok', 'model_exists': ONNX_PATH.is_file()}


@api.post('/detect', response=DetectOut)
async def detect(
    request: Any,
    file: UploadedFile = File(...),
    conf_threshold: float = 0.5,
) -> DetectOut:
    '''Run vessel detection on an image and save results to Django.'''
    # Clamp confidence threshold into [0.0, 1.0] and validate uploaded file
    conf_clamped = max(0.0, min(1.0, float(conf_threshold)))
    if not file.name:
        raise HttpError(400, 'Filename is required.')

    raw = await sync_to_async(file.read, thread_sensitive=False)()
    if not raw:
        raise HttpError(400, 'Uploaded file is empty.')

    try:
        tensor, width, height = _prep_image(raw)
    except ValueError as exc:
        raise HttpError(400, str(exc)) from exc

    # Load or reuse the ONNX session and run inference off the main event loop
    try:
        session, input_name = await sync_to_async(_get_onnx_session, thread_sensitive=False)()
    except RuntimeError as exc:
        raise HttpError(500, str(exc)) from exc

    t0 = time.perf_counter()
    boxes_out, labels_out, scores_out = await sync_to_async(session.run, thread_sensitive=False)(
        None, {input_name: tensor}
    )
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    items = _parse_boxes(boxes_out, labels_out, scores_out, conf_clamped, width, height)

    # Save DetectionEvent and BoundingBox records safely via Django ORM
    return await sync_to_async(_save_to_django, thread_sensitive=True)(
        source_name=file.name,
        width=width,
        height=height,
        elapsed_ms=elapsed_ms,
        conf_thresh=conf_clamped,
        items=items,
    )


urlpatterns = [
    path('api/', api.urls),
]

asgi_app = get_asgi_application()