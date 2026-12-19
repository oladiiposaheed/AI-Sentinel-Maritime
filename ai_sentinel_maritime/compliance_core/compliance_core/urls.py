import importlib
from django.conf import settings
from django.contrib import admin
from django.http import JsonResponse
from django.urls import path


def _root_status(request):
    '''Return compliance service status and bound port from Django settings.'''
    port = getattr(settings, 'COMPLIANCE_PORT', 8001)
    return JsonResponse({
        'service': 'compliance_core',
        'status': 'ok',
        'port': port,
        'endpoints': {
            'compliance_health': '/api/compliance/health',
            'compliance_query': '/api/compliance/query',
            'docs': '/api/docs',
        },
    })


urlpatterns = [
    path('', _root_status, name='root_status'),
    path('admin/', admin.site.urls),
]

# Mount the compliance NinjaAPI router from api/routes.py under /api/
routes_mod = importlib.import_module('api.routes')
urlpatterns.append(path('api/', routes_mod.api.urls))