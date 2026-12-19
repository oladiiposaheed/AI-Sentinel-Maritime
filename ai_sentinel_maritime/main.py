# import os
# from pathlib import Path
# import sys
# from django.conf import settings as django_settings
# import django
# from django.core.asgi import get_asgi_application
# from django.urls import path

# # Ensure project root is on sys.path before importing services and api modules
# BASE_DIR = Path(__file__).resolve().parent
# if str(BASE_DIR) not in sys.path:
#     sys.path.insert(0, str(BASE_DIR))

# from services.config import get_settings  # noqa: E402
# from services.logger import configure_logging, get_logger  # noqa: E402

# configure_logging()
# logger = get_logger('nimasa.main')

# # Configure minimal standalone Django settings before importing NinjaAPI routes
# if not django_settings.configured:
#     app_settings = get_settings()
#     secret_key = (
#         os.getenv('DJANGO_SECRET_KEY')
#         or getattr(app_settings, 'django_secret_key', None)
#         or 'nimasa-hackathon-dev-secret-key'
#     )
#     allowed_hosts_raw = os.getenv('DJANGO_ALLOWED_HOSTS', '*')
#     allowed_hosts = (
#         ['*']
#         if allowed_hosts_raw.strip() == '*'
#         else [h.strip() for h in allowed_hosts_raw.split(',') if h.strip()]
#     )
#     django_settings.configure(
#         DEBUG=os.getenv('DJANGO_DEBUG', 'false').strip().lower() == 'true',
#         SECRET_KEY=secret_key,
#         ALLOWED_HOSTS=allowed_hosts,
#         ROOT_URLCONF='main',
#         INSTALLED_APPS=[
#             'django.contrib.contenttypes',
#             'django.contrib.auth',
#             'ninja',
#         ],
#         MIDDLEWARE=[
#             'django.middleware.common.CommonMiddleware',
#         ],
#     )

# django.setup()

# from api.routes import api  # noqa: E402

# urlpatterns = [
#     path('api/', api.urls),
# ]

# asgi_app = get_asgi_application()


# if __name__ == '__main__':
#     import uvicorn

#     # Default compliance service to port 8001 while sentinel-ml runs on 8000
#     host = os.getenv('API_HOST', '127.0.0.1')
#     port = int(os.getenv('API_PORT', '8001'))
#     logger.info('starting_django_ninja_server', host=host, port=port)
#     uvicorn.run('main:asgi_app', host=host, port=port, reload=False)