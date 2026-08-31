import serial

from yeast_lifespan_machine.utils.logging import LifespanLogger
logger = LifespanLogger()

class Controller:
    '''
    Basic device adaptor for Sutter Lambda 10-3 pptical filter changer and
    SmartShutter® control system. Many more commands are available and have
    not been implemented.
    - Note: to enable serial communication use the front of the controller to
    set the default port to 'S' (press: LOCAL -> MODE -> 7 1 4 2 0 + restart)
    '''
    def __init__(self,
                 which_port,
                 name='Lambda 10-3',
                 verbose=True):
        self.name = name
        self.verbose = verbose
        self._init_port(which_port)
        self.port.write(b'\xEE') # Put the controller in on-line mode
        self.port.read_until(b'\r')
        self.port.write(b'\xFD') # get controller type and configuration
        configuration = self.port.read_until(b'\r')
        self.parse_configuration(configuration)
        for wheel in self.wheels:
            self.move(0, wheel=wheel)
        logger.debug('%s: done opening'%self.name)

    def _init_port(self, which_port):
        try:
            self.port = serial.Serial(
                port=which_port, 
                timeout=10,
                baudrate=9600,
            )
        except serial.serialutil.SerialException:
            raise IOError('%s: unable to connect on %s'%(
                self.name, which_port))
        
    def parse_configuration(self, configuration_bytes):
        assert configuration_bytes[:1] == b'\xfd', (f"Unexpected configuration start: {configuration_bytes[:1]}")
        assert configuration_bytes[-1:] == b'\r', (f"Unexpected configuration end: {configuration_bytes[-1:]}") 
        config_s = configuration_bytes[1:-1].decode('ascii')
        controller_type = config_s[0:4]
        assert controller_type in ('10-3', '10-B'), (f"Unsupported controller type: {controller_type}")
        if controller_type == '10-3':
            self.parse_103_configuration(config_s)
        elif controller_type == '10-B':
            self.parse_10b_configuration(config_s)

    def parse_10b_configuration(self, config_string):
        ## This could have a single wheel and/or a single shutter
        if len(config_string) == 12: ## wheel and shutter configuration
            wt = config_string[4:4+4]
            st = config_string[8:8+4]
        elif len(config_string) == 14: ## dual-smartshutter configuration
            sat = config_string[4:4+5]
            sbt = config_string[9:9+5]
            raise NotImplementedError(
                f"{self.name}: Dual SmartShutter configuration not implemented yet: {config_string}")
        wts = {
            'W-25': {},
            'W-32': {},
            'W-HS': {},
            'W-BD': {},
            'W-NC': {}, # Not connected
            'W-ER': {}, # Error state
        }
        sts = {
            'SA-IQ': {}, # Smarter Shutter
            'S-VS': {}, # Vincent Shutter or no shutter connected 
        }
        if wt == 'W-ER': 
            raise RuntimeError(F"{self.name}: Error in wheel type: {wt}")
        if wt not in wts:
            raise RuntimeError(F"{self.name}: Unsupported wheel type: {wt}")
        if st != 'S-VS':
            raise NotImplementedError(
                f"{self.name}: Unsupported shutter type: {st}")
        self.wheels = (0,)
        if wt in ['W-25', 'W-32', 'W-BD']:
            self.position_max = (10,)
        elif wt == 'W-HS':
            self.position_max = (4,)
        elif wt == 'W-NC':
            raise RuntimeError('%s: No wheel connected!'%self.name)
        self.position = [None]
        self._pending_cmd = [None]

    def parse_103_configuration(self, config_string):
        assert len(config_string) == 29, (
            f"{self.name}: Unsupported configuration string length: {len(config_string)} (expected 29): {config_string}")
        wts = {
            'W-25': {},
            'W-32': {},
            'W-HS': {},
            'W-BD': {},
            'W-NC': {}, # Not connected
            'W-ER': {}, # Error state
        }
        sts = {
            'SA-IQ': {}, # Smarter Shutter
            'S-VS': {}, # Vincent Shutter or no shutter connected 
        }
        offset = 4
        wheel_A_type = config_string[offset:offset+5]
        offset += 5
        wheel_B_type = config_string[offset:offset+5]
        offset += 5
        wheel_C_type = config_string[offset:offset+5]
        offset += 5
        shutter_A_type = config_string[offset:offset+5]
        offset += 5
        shutter_B_type = config_string[offset:offset+5]
        assert wheel_A_type[1] == 'A', f"{self.name}: Wheel A type should start with 'A': {wheel_A_type}"
        assert wheel_B_type[1] == 'B', f"{self.name}: Wheel B type should start with 'B': {wheel_B_type}"
        assert wheel_C_type[1] == 'C', f"{self.name}: Wheel C type should start with 'C': {wheel_C_type}"
        assert shutter_A_type[1] == 'A', f"{self.name}: Shutter A type should start with 'A': {shutter_A_type}"
        assert shutter_B_type[1] == 'B', f"{self.name}: Shutter B type should start with 'B': {shutter_B_type}"
        ## Remove the wheel letter
        wheel_A_type = 'W' + wheel_A_type[2:]
        wheel_B_type = 'W' + wheel_B_type[2:]
        wheel_C_type = 'W' + wheel_C_type[2:]
        shutter_A_type = 'S' + shutter_A_type[2:]
        shutter_B_type = 'S' + shutter_B_type[2:]
        if wheel_A_type == 'W-ER' or wheel_B_type == 'W-ER' or wheel_C_type == 'W-ER':
            raise RuntimeError(F"{self.name}: Error in wheel type: {wheel_A_type}, {wheel_B_type}, {wheel_C_type}")
        if wheel_A_type not in wts or wheel_B_type not in wts or wheel_C_type not in wts:
            raise RuntimeError(F"{self.name}: Unsupported wheel type: {wheel_A_type}, {wheel_B_type}, {wheel_C_type}")
        if shutter_A_type not in sts or shutter_B_type not in sts:
            raise RuntimeError(F"{self.name}: Unsupported shutter type: {shutter_A_type}, {shutter_B_type}")
        wheels = []
        positions_max = []
        if wheel_A_type != 'W-NC':
            wheels.append(0)
            positions_max.append(10 if wheel_A_type != 'W-HS' else 4)
        if wheel_B_type != 'W-NC':
            wheels.append(1)
            positions_max.append(10 if wheel_B_type != 'W-HS' else 4)
        if wheel_C_type != 'W-NC':
            wheels.append(2)
            positions_max.append(10 if wheel_C_type != 'W-HS' else 4)
        assert len(wheels) > 0, f"{self.name}: No wheels connected!"
        self.wheels = tuple(wheels)
        self.position_max = tuple(positions_max)
        self.position = [None] * len(self.wheels)
        self._pending_cmd = [None] * len(self.wheels)

    def move(self, position, wheel=0, speed=6, block=True): # speed=6 = reliable
        try:
            assert wheel in self.wheels, (
                f"{self.name}: Invalid wheel index: {wheel}, available wheels: {self.wheels}")
            if self._pending_cmd[wheel] is not None:
                self._finish_moving()
            assert position in range(self.position_max[wheel])
            assert speed in range(8)
            logger.debug('%s: moving wheel %i to position %i (speed=%i)'%(
                self.name, wheel, position, speed))
            cmd = bytes([(wheel << 7) + (speed << 4) + position])
            self.port.write(cmd)
            self._pending_cmd[wheel] = cmd
            if block:
                self._finish_moving()
        except Exception as e:
            raise FilterWheelException(f"{self.name}: Error moving wheel {wheel} to position {position}: {e}") from e
        else:
            return None

    def _finish_moving(self):
        if all(cmd is None for cmd in self._pending_cmd):
            return
        response = self.port.read_until(b'\r')
        if not response.endswith(b'\r'):
            raise TimeoutError(f"{self.name}: Unexpected response: {repr(response)}, expected to end with '\\r'")
        assert len(response) == 2, 'We dont handle 3 wheel commands yet!'
        wheel, speed, position = response[0] >> 7, (response[0] >> 4) & 0x07, response[0] & 0x0F
        wheel_idx = self.wheels.index(wheel)
        wheel_pending_cmd = self._pending_cmd[wheel_idx]
        assert wheel_pending_cmd+ b'\r' == response, (
            f"{self.name}: Unexpected response: {response} for pending command: {wheel_pending_cmd}")
        self.position[wheel_idx] = position
        self._pending_cmd[wheel_idx] = None
        if all(cmd is None for cmd in self._pending_cmd):
            assert self.port.in_waiting == 0
        logger.debug('%s: -> finished moving.'%self.name)
        return None

    def close(self):
        for wheel in self.wheels:
            self.move(0, wheel=wheel) # use as shutter
        self.port.close()
        logger.debug('%s: closed.'%self.name)
        return None

class FilterWheelException(Exception):
    def __init__(self, value=''):
        self.value = value
    def __str__(self):
        return repr(self.value)
    

if __name__ == '__main__':
    from .mocked_hardware.mocked_sutter import Controller as MockedController
    import time
    import random

    # test 1 wheel (1x LB10-NWE):
    MockedController.CONFIGURATION = b'\xfd10-BW-25S-VS\r'
    filter_wheel = MockedController(which_port='COM2', verbose=True)

    # performance tests:
    for wheel in filter_wheel.wheels:
        print('\n#Filter wheel %i position = %i'%(
            wheel, filter_wheel.position[wheel]))

    print('\n# Adjacent (fastest) move:')
    for wheel in filter_wheel.wheels:
        t0 = time.perf_counter()
        filter_wheel.move(1, wheel=wheel)
        print('(time: %0.4fs)'%(time.perf_counter() - t0))

    print('\n# Opposite (slowest) move:')
    for wheel in filter_wheel.wheels:
        t0 = time.perf_counter()
        filter_wheel.move(6, wheel=wheel)
        print('(time: %0.4fs)'%(time.perf_counter() - t0))    

    print('\n# Non blocking call:')
    for wheel in filter_wheel.wheels:
        t0 = time.perf_counter()
        filter_wheel.move(0, wheel=wheel, block=False)
        print('(time: %0.4fs)'%(time.perf_counter() - t0))
        print('(do something else...)')
        print('# Finish call:')
        filter_wheel._finish_moving()
        print('(time: %0.4fs, including prints)\n'%(time.perf_counter() - t0))
    filter_wheel.close()

   # test 2 wheels (2x LB10-NWE):
    MockedController.CONFIGURATION = b'\xfd10-3WA-25WB-25WC-NCSA-VSSB-VS\r'
    filter_wheel = MockedController(
       which_port='COM9', verbose=True)

    print('\n# Non blocking call with 2 wheels:')
    for i in range(10):
        t0 = time.perf_counter()
        filter_wheel.move(6, wheel=0, block=False) # move to 6 is slower...
        filter_wheel.move(1, wheel=1, block=False)
        print('(time: %0.4fs)'%(time.perf_counter() - t0))
        print('(do something else...)')
        print('# Finish call:')
        filter_wheel._finish_moving()
        filter_wheel._finish_moving()
        print('(time: %0.4fs, including prints)\n'%(time.perf_counter() - t0))
        for wheel in filter_wheel.wheels:
            filter_wheel.move(0, wheel=wheel) # reset

    # reliability tests:
    moves = 100
    for wheel in filter_wheel.wheels:
        filter_wheel.verbose = True
        for i in range(moves):
            position = i%10
            filter_wheel.move(position, wheel=wheel)
        for i in range(moves):
            position = random.randint(0, 9)
            filter_wheel.move(position, wheel=wheel)

        filter_wheel.verbose = False
        for i in range(moves):
            position = i%10
            filter_wheel.move(position, wheel=wheel)
        for i in range(moves):
            position = random.randint(0, 9)
            filter_wheel.move(position, wheel=wheel)

    filter_wheel.close()