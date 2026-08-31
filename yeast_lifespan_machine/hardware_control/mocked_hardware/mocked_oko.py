from .. import oko
from .mocked_interfaces import mocked_oko_api

oko.core.dll = mocked_oko_api.MockedOkoTouchApi()

class OkoTouch(oko.OkoTouch):
    pass

if __name__ == "__main__":
    tunit = OkoTouch(expected_number_of_modules=2, db_path = r'D:\oko')
    tunit.set_enabled_status(what_module=1, status=True)
    tunit.set_enabled_status(what_module=1, status=True)
    tunit.get_current_value(what_module='TEMP')
    tunit.set_temperature(25)
    tunit.close()