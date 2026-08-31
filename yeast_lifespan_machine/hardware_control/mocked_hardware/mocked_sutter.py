from .. import sutter
from  .mocked_interfaces import mocked_sutter_serial

# Re-export so `lifespan_machine_scope.sutter.FilterWheelException` resolves when
# the mocked module stands in for the real one (the run's exception handler
# references it).
FilterWheelException = sutter.FilterWheelException

class Controller(sutter.Controller):
    CONFIGURATION = b'\xfd10-3WA-25WB-NCWC-NCSA-VSSB-VS\r'
    def _init_port(self, which_port):
        self.port = mocked_sutter_serial.MockedSutter10SerialPort(
            configuration=Controller.CONFIGURATION, which_port=which_port
        )

if __name__ == '__main__':
    pass