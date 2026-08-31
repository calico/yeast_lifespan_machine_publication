from .mocking import MockedSerialPort
import threading
import time
from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()


class MockedSpectraXSerialPort(MockedSerialPort):
    def __init__(self, *args, **kwargs):
        self.VERSION = 'Version: Sutter 10B Mocked'
        super().__init__(*args, **kwargs)
        self.buffer_out = b''


    def write(self, data):
        super().write(data)
        th = threading.Thread(target=self._loop)
        th.start()
        time.sleep(.001)

    def _loop(self):
        if self.buffer_in.endswith(b'\x50'):
            command_bytes = bytes(self.buffer_in)
            commands = command_bytes.split(b'\x50')
            commands = [cmd+b'\x50' for cmd in commands if cmd]
            self.buffer_in = b''
            for cmd in commands:
                self._handle_command(cmd)

    def _handle_command(self, command):
        if command == b'\x53\x91\x02\x50':
            self._send_temp()
        else:
            logger.warning(f"MockedSpectraXSerialPort: unhandled command {command}")
            return

    def _send_temp(self):
        logger.debug(f"MockedSpectraXSerialPort: sending temperature response")
        # Mocking a temperature response of 25 degrees Celsius
        # temperature_c = 0.125 * (int.from_bytes(response, byteorder='big') >> 5)
        temp_c = 25.0
        response = (int((temp_c / 0.125)) << 5).to_bytes(2, byteorder='big')
        logger.debug(f"MockedSpectraXSerialPort: mocked temperature response = {response}")
        self.buffer_out += response

        