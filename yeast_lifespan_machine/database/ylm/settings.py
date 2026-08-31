"""Django settings — ORM-only.

Django is used purely as an ORM against a local MySQL database, driven by the
``YLM_DB_*`` environment variables. There is **no web layer**: no admin, no URL
config, no WSGI, no middleware/templates/static. ``manage.py`` is retained for
migrations and other management commands.

``DJANGO_SETTINGS_MODULE=ylm.settings`` (the ``ylm`` app package doubles as the
Django "project" for this ORM-only release).
"""

import os

from yeast_lifespan_machine.utils import config

# Django requires SECRET_KEY to be set, but in ORM-only mode it signs nothing
# (no sessions, CSRF, or web requests). Override via env only if you ever add a
# web surface.
SECRET_KEY = os.environ.get("YLM_DJANGO_SECRET_KEY", "orm-only-not-a-secret")

# Keep DEBUG off: with DEBUG=True Django retains every SQL query on the
# connection, which leaks memory in the long-running pipeline processes.
DEBUG = False

# The ylm app is self-contained (its migrations/models depend on no other
# Django app), so ORM + migrations need only the app itself.
INSTALLED_APPS = [
    "ylm.apps.YlmConfig",
]

# Plain MySQL connection (no Cloud SQL / IAM). Values come from the environment
# so the Docker stack points the ORM at its local MySQL container; defaults
# preserve historical local-dev behavior (root@127.0.0.1 on SERVER_DB_PORT).
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.mysql",
        "NAME": os.getenv("YLM_DB_NAME", "experiments"),
        "USER": os.getenv("YLM_DB_USER", "root"),
        "PASSWORD": os.getenv("YLM_DB_PASSWORD", ""),
        "HOST": os.getenv("YLM_DB_HOST", "127.0.0.1"),
        "PORT": os.getenv("YLM_DB_PORT", str(config.CONFIG.get("SERVER_DB_PORT"))),
    }
}

DEFAULT_AUTO_FIELD = "django.db.models.AutoField"

TIME_ZONE = "UTC"
USE_TZ = True
