import threading
import time
import numpy as np

from .mocking import MockedSerialPort
from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()

class MockedPureFocusSerialPort(MockedSerialPort):
    def __init__(self, *args, **kwargs):
        self.m = 'S'
        self.s = 'L'
        self.upr = 400
        # Power up mid-range (DAC 2048 of 4096 -> ~5V), like a real piezo after
        # homing/focus, so relative z-stacks around the current focus stay in
        # range instead of underflowing from 0.
        self.piezo = 2048
        self.servo = '0'
        self.lens = '0'
        self.lensp = '1'
        self.laser = 300
        self.pinhole = (750, 200)
        super().__init__(self, *args, **kwargs)


    def write(self, data):
        super().write(data)
        th = threading.Thread(target=self._loop)
        th.start()
        time.sleep(.001)

    def _loop(self):
        if self.buffer_in.endswith(b'\r'):
            command_bytes = bytes(self.buffer_in)
            commands = command_bytes.split(b'\r')
            self.buffer_in = b''
            for cmd in commands:
                self._handle_command(cmd)

    def _handle_command(self, command):
        command_string = command.decode('ascii')
        if not command_string:
            return
        cmd, params = self._parse_command(command_string)
        if cmd == 'DATE':
            self.DATE()
        elif cmd == 'CONFIG':
            self.CONFIG(*params)
        elif cmd == 'UPR':
            self.UPR(*params)
        elif cmd == 'PIEZO':
            self.PIEZO(*params)
        elif cmd == 'SERVO':
            self.SERVO(*params)
        elif cmd == 'LENS':
            self.LENS(*params)
        elif cmd in ['LENSP', 'LENSG']:
            self.LENSP(*params)
        elif cmd == 'LENS$':
            self.LENS_dollar(*params)
        elif cmd == 'FOCUS':
            self.FOCUS(*params)
        elif cmd == 'LASER':
            self.LASER(*params)
        elif cmd == 'PINHOLE':
            self.PINHOLE(*params)
        elif cmd == '@':
            self.AT(*params)
        else:
            self.error()

    def _parse_command(self, command_string):
        parsed_command = command_string.split(',')
        if len(parsed_command) == 1:
            cmd, params = parsed_command[0], tuple()
        else:
            cmd, params = parsed_command[0], tuple(parsed_command[1:])
        return cmd, params
    
    def error(self, e=4):
        resp = f'E,{e}\r'
        self.buffer_out += bytes(resp, 'ascii')

    def DATE(self,):
        self.buffer_out += b'Prior Scientific Instruments OptiScan LF\r'
        self.buffer_out += b'Mocked.Serial.Port\r'

    def CONFIG(self, *args):
        if args: # setter
            try:
                self.m, self.s = args
            except:
                self.error()
            else:
                self.buffer_out += b'0\r'
        else: # getter
            self.buffer_out += bytes(f'{self.m},{self.s}\r', 'ascii')
    
    def UPR(self, *args):
        if args: # setter
            try:
                assert len(args) == 1
                self.upr = args[0]
            except:
                self.error()
            else:
                self.buffer_out += b'0\r'
        else: # getter
            self.buffer_out += bytes(f'{self.upr}\r', 'ascii')

    def PIEZO(self,  *args):
        if args: # setter
            try:
                assert len(args) == 1
                p = int(float(args[0]))
                assert 0 <= p <= 4096
            except:
                raise
                self.error(8)
            else:
                self.piezo = int(float(p)) 
                self.buffer_out += b'0\r'
        else: # getter
            self.buffer_out += bytes(f'{self.piezo}\r', 'ascii')

    def SERVO(self, *args):
        if args: # setter
            try:
                assert len(args) == 1
                assert args[0] in ['0', '1']
                self.servo = args[0]
            except:
                self.error()
            else:
                self.buffer_out += b'0\r'
        else: # getter
            self.buffer_out += bytes(f'{self.servo}\r', 'ascii')

    def LENS(self, *args):
        if args: # setter
            try:
                assert len(args) == 1
                assert args[0] in ['0', '1']
                self.lens = args[0]
            except:
                self.error()
            else:
                self.buffer_out += b'0\r'
        else: # getter
            self.buffer_out += bytes(f'{self.lens}\r', 'ascii')

    def LENSP(self, *args):
        if args: # setter
            try:
                assert len(args) == 1
                self.lensp = args[0]
            except:
                self.error()
            else:
                self.buffer_out += b'0\r'
        else: # getter
            self.buffer_out += bytes(f'{self.lensp}\r', 'ascii')

    def LENS_dollar(self, *args):
        try:
            assert not args
        except:
            self.error()
        self.buffer_out += b'0\r'

    def FOCUS(self, *args):
        try:
            assert not args
        except:
            self.error()
        else:
            self.buffer_out += b'1\r'


    def LASER(self, *args):
        if args: # setter
            try:
                assert len(args) == 1
                i = int(float(args[0]))
                assert 0 <= i <= 4096
            except:
                self.error()
            else:
                self.laser = int(float(i))
                self.buffer_out += b'0\r'
        else: # getter
            self.buffer_out += bytes(f'LASER,{self.laser}\r', 'ascii')

    def PINHOLE(self, *args):
        if args: # setter
            try:
                assert len(args) == 2
                c = int(float(args[0]))
                w = int(float(args[1]))
            except:
                self.error()
            else:
                self.pinhole = c, w
                self.buffer_out += b'0\r'
        else: # getter
            self.buffer_out += bytes(f'{self.pinhole[0]}, {self.pinhole[1]}\r', 'ascii')

    def AT(self, *args):
        try:
            assert args
            start = int(float(args[0]))
            num = int(float(args[1]))
            fake_values = np.random.randint(0, 4096, 1500)
            # Step through the fake values in chunks of 64, as the real device does
            # If the number of values is not a multiple of 64, the last chunk will be smaller
            for i in range(start, num, 64):
                j = i + 64 if i + 64 < num else num
                chunk = fake_values[i:j]
                ## format the data in the chunk:
                ##   -series of bytes, each 3 bytes are 0-FFF hex pixel values
                dat = b''.join([f'{v:03X}'.encode('ascii') for v in chunk])
                ## write out the lines
                self.buffer_out += bytes(f"@,{j-i},", 'ascii')+dat+b'\r'
        except Exception as e:
            logger.error(e)
            self.error()