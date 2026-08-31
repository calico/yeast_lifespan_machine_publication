import __main__

if not getattr(__main__, '__file__', '').endswith('manage.py'):
    from .maintenance.setup import set_up_env

    def _connect():
        """Connect to the YLM database (local MySQL via the ``YLM_DB_*`` env vars).

        Points ``DJANGO_SETTINGS_MODULE`` at ``ylm.settings`` (via
        ``set_up_env()``) and returns. There is no authentication in the
        public/local release.

        Example:
            ylm.db.connect()
        """
        set_up_env()
        print('Connected to YLM database')

    connect = _connect
