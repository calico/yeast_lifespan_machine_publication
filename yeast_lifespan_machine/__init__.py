import sys
import os
import warnings
import traceback
sys.path.append(os.path.join(os.path.dirname(__file__), 'database'))

try:
    import ylm as db
except Exception as e:
    msg = 'Unable to import yeast_lifespan_machine database:\n'
    msg += traceback.format_exc()
    warnings.warn(msg)