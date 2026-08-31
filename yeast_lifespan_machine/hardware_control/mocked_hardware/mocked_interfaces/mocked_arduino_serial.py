from .mocking import MockedSerialPort
import threading
import time

class MockedArduino(MockedSerialPort):
    def __init__(self, *args, **kwargs):
        self.VERSION = 'Version: USB-9.2m'
        super().__init__(self, *args, **kwargs)
        self.buffer_out = b'\n'

        self._verbosity = 0
        self._board_id = 1
        self._pins_used = '2,3,4,5,6,7,8,9'
        self._status = {p: 0 for p in range(100)}
        self._ao = {p: 0.0 for p in range(100)}

    def write(self, data):
        super().write(data)
        th = threading.Thread(target=self._loop)
        th.start()
        time.sleep(.001)

    def _loop(self):
        if self.buffer_in.endswith(b'\r\n'):
            command_bytes = bytes(self.buffer_in)
            commands = command_bytes.split(b'\r\n')
            self.buffer_in = b''
            for cmd in commands:
                self._handle_command(cmd)

    def _handle_command(self, command):
        command_string = command.decode('ascii')
        if not command_string:
            return
        # The combined pneumatic controller uses 3-token DO/AO commands, which
        # the generic parser below can't unpack; handle them up front.
        parts = command_string.split()
        if parts[0] == 'DO':
            self.DO(int(parts[1]), parts[2])
            return
        if parts[0] == 'AO':
            self.AO(int(parts[1]), parts[2])
            return
        cmd, param = self._parse_command(command_string)
        if cmd == 'PING':
            self.PING()
        elif cmd == 'VERBOSE':
            self.VERBOSE(int(param))
        elif cmd == 'ID':
            self.ID()
        elif cmd == 'PINS':
            self.PINS()
        elif cmd == 'ON':
            self.ON(int(param))
        elif cmd == 'OFF':
            self.OFF(int(param))
        elif cmd == 'STATUS':
            self.STATUS(int(param))

    def _parse_command(self, command_string):
        if command_string == 'PING':
            return 'PING', None
        elif command_string == 'PINS?':
            return 'PINS', None
        elif command_string == 'ID':
            return 'ID', None
        else:
            return command_string.split()

    def PING(self):
        self.buffer_out += b'OK\r\n'

    def ID(self):
        self.buffer_out += f'{self._board_id}\r\n'.encode('ascii')

    def VERBOSE(self, verbosity):
        self._verbosity = int(verbosity)
        if self._verbosity:
            self.buffer_out += b'Arduino verbosity set to high\r\n'
        else:
            self.buffer_out += b'OK\r\n'

    def PINS(self):
        self.buffer_out += f'{self._pins_used}\r\n'.encode('ascii')

    def ON(self, pin):
        self._status[pin] = 1
        self.buffer_out += b'{pin}\r\n'

    def OFF(self, pin):
        self._status[pin] = 0
        self.buffer_out += b'{pin}\r\n'

    def STATUS(self, pin):
        if self._verbosity:
            self.buffer_out += f'{self._status[pin]}\r\n'.encode('ascii')
        else:
            self.buffer_out += f'{pin}={self._status[pin]}\r\n'.encode('ascii')

    def DO(self, pin, value):
        # 'DO <pin> ?' queries; 'DO <pin> 0|1' sets. The combined controller
        # parses the reply as '<verb> <pin> <status>'.
        if value != '?':
            self._status[pin] = int(value)
        self.buffer_out += f'DO {pin} {self._status[pin]}\r\n'.encode('ascii')

    def AO(self, pin, value):
        # 'AO <pin> ?' queries; 'AO <pin> <voltage>' sets. Reply parsed as
        # '<verb> <pin> <voltage>'.
        if value != '?':
            self._ao[pin] = float(value)
        self.buffer_out += f'AO {pin} {self._ao[pin]:.3f}\r\n'.encode('ascii')
