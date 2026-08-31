import sys
import os
import django
import pymysql

pymysql.install_as_MySQLdb()

DEFAULT_DJANGO_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_PROJECT_SETTINGS_MODULE = 'ylm.settings'

def set_up_env(django_dir=None, project_settings_modules=None):
    '''
    Function to set up django environment for access to django models outside
    of the django project (i.e. to be used by microscopes)

    django_dir <path> | Path to where the project's manage.py can be found
    settings_file <str> | e.g. app.settings
    '''
    if django_dir is None:
        django_dir = DEFAULT_DJANGO_DIR
    if project_settings_modules is None:
        project_settings_modules = DEFAULT_PROJECT_SETTINGS_MODULE
    sys.path.append(django_dir)
    os.environ.setdefault("DJANGO_SETTINGS_MODULE", project_settings_modules)
    django.setup()

