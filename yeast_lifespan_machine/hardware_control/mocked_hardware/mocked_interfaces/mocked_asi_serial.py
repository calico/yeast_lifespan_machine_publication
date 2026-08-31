from io import BytesIO
import os
import time
import threading

from .mocking import MockedSerialPort
from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()

VERBOSE = False

class MockedMS2000SerialPort(MockedSerialPort):
    def __init__(self, *args, **kwargs):
        self.VERSION = 'Version: USB-9.2m'
        self._PC_x = .02
        self._PC_y = .02
        self._PC_z = .02
        self._S_x = 1
        self._S_y = 1
        self._S_z = 1

        self._SL_x = -1000
        self._SL_y = -1000
        self._SL_z = -1000

        self._SU_x = 1000
        self._SU_y = 1000
        self._SU_z = 1000

        self._in_motion = False

        # Power on looking at a device feature so the very first mocked frame
        # shows something (see mocked_dxf_scene). The default is a catcher on the
        # device DXF; override with MOCK_YLM_STAGE_START_UM="x,y,z" (microns).
        self._apply_start_position()

        super().__init__(self, *args, **kwargs)

    def _apply_start_position(self):
        raw = os.environ.get('MOCK_YLM_STAGE_START_UM', '36601,78893,0')
        try:
            parts = [float(v) for v in raw.split(',')]
            while len(parts) < 3:
                parts.append(0.0)
            x_um, y_um, z_um = parts[:3]
        except Exception:
            x_um, y_um, z_um = 36601.0, 78893.0, 0.0
        # Stored in ASI units (um2asi == round(um * 10)); W reads these back.
        self._M_x = str(round(x_um * 10))
        self._M_y = str(round(y_um * 10))
        self._M_z = str(round(z_um * 10))
        self._write_stage_position()

    def write(self, data):
        super().write(data)
        # Process synchronously: a move ('M') must finish writing the stage
        # position to the camera bridge before this returns, otherwise the real
        # driver's blocking move can complete (and a snap fire) while the write
        # is still in flight, so the camera renders the *previous* position.
        th = threading.Thread(target=self._loop)
        th.start()
        th.join()


    def _loop(self):
        if VERBOSE:
            logger.debug(f'Buffer written to! -- current buffer {self.buffer_in}')
        if self.buffer_in.endswith(b'\r'):
            command_bytes = bytes(self.buffer_in)
            commands = command_bytes.split(b'\r')
            self.buffer_in = b''
            for cmd in commands:
                self._handle_command(cmd)

    def _handle_command(self, cmd):
        cmd = cmd.decode('ascii')
        if cmd == '':
            return
        elif cmd == '/':
            self.STATUS()
            return
        self.buffer_out += b':'
        if VERBOSE:
            logger.debug(f'Command recieved: {cmd}')
        if cmd == 'V':
            self.V()
            return
        cmd, params = self._parse_cmd(cmd)
        if cmd in ['TTL', 'SL', 'SU', 'S', 'AC', 'WT', 'PC', 'M', 'LED']:
            self._setting(cmd, params)
        elif cmd in ['W']:
            self.W(cmd, params)

    def _parse_cmd(self, command_string):
        try:
            split_command_string = command_string.split()
            cmd = split_command_string[0]
            params = split_command_string[1:]
            parsed_params = []
            for p in params:
                a = p[0]
                if len(p) == 1:
                    is_query = False
                    value = None
                else:
                    is_query = p[1] == '?'
                    if not is_query:
                        value = p[2:]
                    else:
                        value = None
                parsed_params.append((a, is_query, value))
            return cmd, parsed_params
        except:
            logger.error(command_string)
            raise

    def V(self):
        self.buffer_out += b'A '
        self.buffer_out += self.VERSION.encode('ascii')
        self.buffer_out += b'\n'

    def W(self, cmd, params):
        self.buffer_out += b'A '
        axes = [p[0].lower() for p in params]
        for a in ['x', 'y', 'z']:
            if a in axes:
                value = getattr(self, f'_M_{a}', 0)
                self.buffer_out += f'{value} '.encode('ascii')
        # Keep the camera bridge fresh even when position is only queried
        # (autofocus / drift checks) and not commanded.
        self._write_stage_position()
        self.buffer_out += b'\n'

    def STATUS(self):
        if self._in_motion:
            self.buffer_out += b'B\r\n'
        else:
            self.buffer_out += b'N\r\n'


    def _setting(self, cmd, params):
        self.buffer_out += b'A '
        for a, is_query, value in params:
            if is_query:
                value = getattr(self, f'_{cmd}_{a.lower()}', 0)
                self.buffer_out += f'{a}={value} '.encode('ascii')
            elif value is not None:
                setattr(self, f'_{cmd}_{a.lower()}', value)
        if cmd == 'M':
            # Bridge the commanded position to the mocked camera so it can
            # render the matching region of the device DXF. Values are stored in
            # ASI units (tenths of a micron); convert with asi2um (== /10).
            self._write_stage_position()
        self.buffer_out += b'\n'


    def _write_stage_position(self):
        try:
            from .mocked_stage_bridge import write_position

            def um(axis):
                try:
                    return float(getattr(self, f'_M_{axis}', 0)) / 10.0
                except (TypeError, ValueError):
                    return 0.0

            write_position(um('x'), um('y'), um('z'))
        except Exception:  # pragma: no cover - never break the serial mock
            pass



class MockedFW1000SerialPort(MockedSerialPort):
    def __init__(self, *args, **kwargs):
        self.state = {
            'active_wheel': 0,
            'current_position': 0,
            'speed': 9,
            'sequence': [0]*8,
            'sequence_idx': None,
            'disconnected_wheels': [1]
        }
        super().__init__(self, *args, **kwargs)

    def write(self, data):
        super().write(data)
        th = threading.Thread(target=self._loop)
        th.start()
        time.sleep(.001)

    def _loop(self):
        if VERBOSE:
            logger.debug(f'Buffer written to! -- current buffer {self.buffer_in}')
        if self.buffer_in.endswith(b'\r') | self.buffer_in.endswith(b'?'):
            command_bytes = bytes(self.buffer_in)
            commands = command_bytes.split(b'\r')
            self.buffer_in = b''
            for cmd in commands:
                if cmd == b'':
                  pass
                elif cmd == b'F70':
                    self.reboot()
                elif cmd.startswith(b'FW'):
                    self.FW(int(cmd.split()[1]))
                elif cmd.startswith(b'VB'):
                    self.VB(int(cmd.split()[1]))
                elif cmd.startswith(b'SV'):
                    self.SV(int(cmd.split()[1]))
                elif cmd.startswith(b'P'):
                    pidx = int(cmd.split()[0][1:])
                    pos = int(cmd.split()[1])
                    self.P(pidx, pos)
                elif cmd.startswith(b'MP'):
                    self.MP(int(cmd.split()[1]))
                elif cmd.startswith(b'G'):
                    self.G(int(cmd.split()[1]))
                elif cmd == b'?':
                    self.in_motion()
                else:
                    raise ValueError(f'Unknown command:{cmd} from {command_bytes}-{commands}')

    def FW(self, which_wheel):
        if VERBOSE:
            logger.debug('>> Command called: FW!')
        self.state['active_wheel'] = which_wheel
        self.buffer_out += f'FW {which_wheel}\n\r'.encode('ascii')
        if VERBOSE:
            logger.debug(f'<< Command completed: FW {self.buffer_out}')

    def SV(self, speed):
        if VERBOSE:
            logger.debug('>> Command called: SV!')
        self.state['speed'] = speed
        self.buffer_out += f'SV {speed}\n\r'.encode('ascii')
        if VERBOSE:
            logger.debug(f'<< Command completed: SV {self.buffer_out}')


    def G(self, protocol_position):
        if VERBOSE:
            logger.debug('>> Command called: G!')
        idx = int(protocol_position)
        self.state['sequence_idx'] = idx
        self.state['current_position'] = self.state['sequence'][idx]
        self.buffer_out += f'G {protocol_position}\n\r'.encode('ascii')
        if VERBOSE:
            logger.debug(f'<< Command completed: G {self.buffer_out}')


    def P(self, protocol_position, wheel_position):
        if VERBOSE:
            logger.debug('>> Command called: P!')
        self.state['sequence'][protocol_position]  = int(wheel_position)
        self.buffer_out += f'P{protocol_position} {wheel_position}\n\r'.encode(
            'ascii'
        )
        if VERBOSE:
            logger.debug(f'<< Command completed: P {self.buffer_out}')

    def MP(self, wheel_position):
        if VERBOSE:
            logger.debug('>> Command called: MP!')
        self.state['current_position'] = int(wheel_position)
        self.buffer_out += f'MP {wheel_position}\n\r'.encode('ascii')
        if VERBOSE:
            logger.debug(f'<< Command completed: MP {self.buffer_out}')


    def in_motion(self):
        self.buffer_out += b'0'

    def VB(self, val):
        if VERBOSE:
            logger.debug('>> Command called: VB!')
        self.buffer_out += f'VB {val} {val}\n\r'.encode('ascii')
        if VERBOSE:
            logger.debug(f'<< Command completed: VB {self.buffer_out}')

    def reboot(self):
        self.buffer_out += b'RESET\r\n'
        self.buffer_out += b'0'
        self.buffer_out += b'>'
        def detect_wheels():
            """ It takes a while to notice that a wheel is disconnected"""
            time.sleep(1)
            for w in self.state['disconnected_wheels']:
                self.buffer_out += b'\n'
                self.buffer_out += b'MOTOR %d NOT RESPONDING\r\n'%w
        th = threading.Thread(target=detect_wheels)
        th.start()
        time.sleep(.01)