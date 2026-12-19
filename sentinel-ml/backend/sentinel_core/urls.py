from pathlib import Path
import sys
from django.contrib import admin
from django.urls import path

# Ensure sentinel-ml root is on sys.path so api.main can be imported
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.main import api  # noqa: E402

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/', api.urls),
]