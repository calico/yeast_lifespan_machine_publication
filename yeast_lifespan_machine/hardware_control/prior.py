import atexit

import time
import threading

import serial
import numpy as np
from serial import SerialException

from yeast_lifespan_machine.utils.logging import LifespanLogger
logger = LifespanLogger()

class PureFocus850:
    '''
    Basic device adaptor for Prior PureFocus850 Laser Autofocus System. Many
    more commands are available and have not been implemented.
    '''
    def __init__(self,
                 which_port,
                 name='PureFocus850',
                 control_mode='Piezo drive',
                 sensor_mode='Line mode',
                 verbose=True,
                 very_verbose=False):
        self.port_lock = threading.Lock()
        self.name = name
        self.verbose = verbose
        self.very_verbose = very_verbose
        logger.debug("%s: opening..."%self.name)
        try:
            self.port = serial.Serial(
                port=which_port, baudrate=460800, timeout=1)
        except SerialException:
            raise IOError('%s: unable to connect on %s'%(self.name, which_port))
        logger.debug('done.')
        self._get_info()
        if self.info[0] != "Prior Scientific Instruments OptiScan LF":
            raise IOError("%s: product not supported"%self.name)
        self._set_config(control_mode, sensor_mode)
        self._piezo_range_tol_pct = 0.1 # 10%? only certain ranges are accepted
        self._piezo_voltage_tol  = 2 * (10 / 4096) # 2x min voltage step
        self.get_current_offset()
        self.get_piezo_voltage()
        self.get_focus_flag()
        self.get_servo_enable()
        self.get_laser_power()
        self.get_sensor_values()
        self.get_pinhole()
        atexit.register(self.close)

    def _send(self, cmd, response_lines=1):
        logger.debug('%s: sending cmd = %s' % (self.name, cmd))
        with self.port_lock:
            cmd = bytes(cmd + '\r', 'ascii')
            self.port.write(cmd)
            response = []
            for line in range(response_lines):
                response_line = (
                    self.port.read_until(b'\r').decode('ascii').strip('\r\n'))
                response.append(response_line)
                logger.debug('%s: -> response = %s' % (self.name, response_line))
                self._check_error(response_line)
            assert self.port.inWaiting() == 0
            if len(response) == 1:
                response = response[0] # avoid list for single line responses
            return response

    def _check_error(self, response):
        error_codes = {
            'E,2' :'Not idle',
            'E,3' :'No drive',
            'E,4' :'String parse',
            'E,5' :'Command not found',
            'E,8' :'Value out of range',
            'E,10':'Argument 1 out of range',
            'E,11':'Argument 2 out of range',
            'E,12':'Argument 3 out of range',
            'E,13':'Argument 4 out of range',
            'E,14':'Argument 5 out of range',
            'E,15':'Argument 6 out of range',
            }
        error = None
        if response =='':
            logger.error('%s: ***ERROR***: No response!'%(self.name))
            raise TypeError('Is the PF850 autofocus powered up?')
        if response[0] == 'E':
            error = error_codes[response]
            logger.error('%s: ***ERROR***: %s (%s)'%(self.name, response, error))
        return error

    def _get_info(self):
        logger.debug('%s: getting info'%self.name)
        self.info = self._send('DATE', response_lines=2)
        logger.debug('%s: -> product = %s'%(self.name, self.info[0]))
        logger.debug('%s: -> version = %s'%(self.name, self.info[1]))
        return self.info

    def _get_config(self):
        logger.debug('%s: getting config'%self.name)
        m, s = self._send('CONFIG').split(',')
        m_to_config = {
            'S':'Stepper drive', 'P':'Piezo drive', 'H':'Measure mode'}
        s_to_config = {'S':'Slice mode', 'L':'Line mode'}
        self.control_mode = m_to_config[m]
        self.sensor_mode  = s_to_config[s]
        logger.debug('%s: -> control_mode = %s'%(self.name, self.control_mode))
        logger.debug('%s: -> sensor_mode  = %s'%(self.name, self.sensor_mode))
        return self.control_mode, self.sensor_mode

    def _set_config(self, control_mode, sensor_mode):
        logger.debug('%s: setting config:'%self.name)
        logger.debug('%s: -> control_mode = %s'%(self.name, control_mode))
        logger.debug('%s: -> sensor_mode  = %s'%(self.name, sensor_mode))
        config_to_m = {'Stepper drive':'S', # Prior (or other) stepper drive
                       'Piezo drive':'P',   # 0-10V analogue output
                       'Measure mode':'H'}  # error is output to DAC
        config_to_s = {'Slice mode':'S',    # PF850  system, PF185  head
                       'Line mode':'L'}     # PF850M system, PF185M head
        self._send('CONFIG' +
                   ',' + config_to_m[control_mode] +
                   ',' + config_to_s[sensor_mode])
        assert self._get_config() == (control_mode, sensor_mode)
        logger.debug('%s: done setting config'%self.name)
        return None

    def get_piezo_range_um(self):
        logger.debug('%s: getting piezo range'%self.name)
        assert self.control_mode == 'Piezo drive'
        self.piezo_range_um = int(self._send('UPR'))
        logger.debug('%s: -> piezo_range_um = %i'%(
            self.name, self.piezo_range_um))
        return self.piezo_range_um

    def set_piezo_range_um(self, range_um):
        # NOTE: only certain values are accepted!
        # consider setting this range as close as possible to the desired value
        # then setting the actual piezo range (on the piezo controller) to match
        assert isinstance(range_um, int) or isinstance(range_um, float)
        assert 1 <= range_um <= 1000 # 1mm limit?
        logger.debug('%s: setting piezo range (um) = %0.2f'%(self.name, range_um))
        self._send('UPR,' + str(range_um))
        self.get_piezo_range_um()
        tol_pct = self._piezo_range_tol_pct
        assert self.piezo_range_um <= range_um + range_um * tol_pct
        assert self.piezo_range_um >= range_um - range_um * tol_pct
        logger.debug('%s: -> done setting piezo range'%self.name)
        return None

    def get_piezo_voltage(self):
        logger.debug('%s: getting piezo voltage'%self.name)
        DAC_output = int(self._send('PIEZO'))
        self.piezo_voltage = 10 * DAC_output / 4096
        logger.debug('%s: -> voltage = %0.2f'%(self.name, self.piezo_voltage))
        return self.piezo_voltage

    def set_piezo_voltage(self, voltage):
        assert isinstance(voltage, int) or isinstance(voltage, float)
        assert 0 <= voltage <= 10
        logger.debug('%s: setting piezo voltage = %0.2f'%(self.name, voltage))
        DAC_output = 4096 * (voltage / 10)
        self._send('PIEZO,' + str(DAC_output))
        self.get_piezo_voltage()
        assert self.piezo_voltage <= voltage + self._piezo_voltage_tol, self.piezo_voltage
        assert self.piezo_voltage >= voltage - self._piezo_voltage_tol, self.piezo_voltage
        logger.debug('%s: -> done setting piezo voltage'%self.name)
        return None

    def get_servo_enable(self):
        logger.debug('%s: getting servo enable'%self.name)
        self.servo_enable = bool(int(self._send('SERVO')))
        logger.debug('%s: -> enable = %s'%(self.name, self.servo_enable))
        return self.servo_enable

    def set_servo_enable(self, enable):
        assert isinstance(enable, bool)
        logger.debug('%s: setting servo enable = %s'%(self.name, enable))
        self._send('SERVO,' + str(int(enable)))
        assert self.get_servo_enable() == enable
        logger.debug('%s: -> done setting servo enable'%self.name)
        return None

    def get_digipot_mode(self):
        logger.debug('%s: getting digipot mode'%self.name)
        n = int(self._send('LENS'))
        if n == 0: self.digipot_mode = 'Focus'
        if n == 1: self.digipot_mode = 'Offset'
        logger.debug('%s: -> mode = %s'%(self.name, self.digipot_mode))
        return self.digipot_mode

    def set_digipot_mode(self, mode): # not actually documented but works :)
        assert mode in (
            'Focus',    # the user manually focuses (no autofocus)
            'Offset')   # the user adjusts the offset (autofocus typically on)
        logger.debug('%s: setting digipot mode = %s'%(self.name, mode))
        if mode == 'Focus':  n = 0
        if mode == 'Offset': n = 1
        self._send('LENS,' + str(n))
        assert self.get_digipot_mode() == mode
        logger.debug('%s: -> done setting digipot mode'%self.name)
        return None

    def get_current_offset(self):
        ''' Get the current offset position in steps (there are 25600 steps/mm)'''
        logger.debug(f'{self.name} getting offset lens position...')
        offset_steps = int(self._send('LENSP'))
        logger.debug(f'{self.name} offset lens position is {offset_steps}.')
        self.current_offset = offset_steps
        return offset_steps

    def set_offset_steps(self, offset_steps, blocking=True):
        ''' Go to the offset position in step units'''
        assert isinstance(offset_steps, int)
        self._send(f'LENSG,{offset_steps:d}')
        logger.debug(f'{self.name} moving offset to {offset_steps}')
        if blocking:
            time.sleep(.1)
            self._finish_offset_move()

    def _offset_moving(self):
        ''' Is the offset lens in motion? '''
        return bool(int(self._send('LENS$')))

    def _finish_offset_move(self):
        logger.debug(f'Will wait for {self.name} offset to finish moving...')
        while self._offset_moving():
            logger.debug('.')
            time.sleep(0.010)
        logger.debug('Done!')
        return

    def get_focus_flag(self):
        logger.debug('%s: getting focus flag'%self.name)
        in_focus = bool(int(self._send('FOCUS')))
        logger.debug('%s: -> in_focus = %s'%(self.name, in_focus))
        self.in_focus = in_focus
        return in_focus

    def close(self):
        logger.debug("%s: closing..."%self.name)
        self.port.close()
        logger.debug("done.")
        return None

    def move_relative(self, relative_move_microns):
        self.set_servo_enable(False)
        current_voltage = self.get_piezo_voltage()
        m2v = self.piezo_range_um / 10
        new_voltage = current_voltage + relative_move_microns * 1/m2v
        if not (0 <= new_voltage <= 10):
            raise OutOfRange('This move would move the piezo out of range!')
        self.set_piezo_voltage(new_voltage)

    def stack_generator(self, positions):
        starting_position = self.get_piezo_voltage()
        positions = np.pad(np.asarray(positions), 1)
        moves = np.diff(positions)
        try:
            for idx, m in enumerate(moves):
                logger.debug(f'Moving to {positions[1:][idx]} (relative {m})')
                self.move_relative(m)
                yield idx
        except GeneratorExit:
            if idx != len(moves)-1:
                logger.warning('Did not complete stack...')
                try:
                    self.move_relative(-1*positions[1:][idx])
                except serial.serialutil.PortNotOpenError:
                    pass

    def get_sensor_values(self):
        ''' Get the sensor values from the autofocus system '''
        start = 0
        pix_num = 1500
        expected_num_responses = pix_num // 64 
        expected_num_responses += 1 if pix_num % 64 else 0
        resps = self._send(f"@,{start},{pix_num}", response_lines=expected_num_responses)
        ## parse the data
        sensor_values = []
        for r in resps:
            ## Response structure:
            # 1: @
            # 2: decimal number of pixels in part 3
            # 3: series of bytes, each 3 bytes are 0-FFF hex pixel values
            cmd, n, d = r.strip().split(',')
            assert cmd == '@'
            n = int(n)
            ## parse the data
            for i in range(n):
                sensor_values.append(int(d[i*3:i*3+3], 16))
        self.sensor_values = sensor_values
        return sensor_values
        
    def get_laser_power(self):
        ''' Get the laser power '''
        cmd, value = self._send('LASER').strip().split(',')
        assert cmd == 'LASER'
        self.laser_power = int(value)
        return int(value)

    def set_laser_power(self, power):
        ''' Set the laser power '''
        assert 0 <= power <= 4095
        self._send(f'LASER,{power}')
        self.get_laser_power()

    def get_pinhole(self):
        ''' Get the pinhole size  (center, width) '''
        center, width = [int(v) for v in self._send('PINHOLE').strip().split(',')]
        self.pin_hole = center, width
        return center, width
    
    def set_pinhole(self, center, width):
        ''' Set the pinhole size '''
        assert 0 <= center <= 1499
        assert 0 <= center - width
        assert center + width <= 1499
        self._send(f'PINHOLE,{center},{width}')
        self.get_pinhole()
        return None
    
class OutOfRange(Exception):
    pass

if __name__ == '__main__':
    autofocus = PureFocus850(which_port='COM4', verbose=True, very_verbose=False)

    input('Hit enter to try to lock')
    autofocus.set_piezo_range_um(400)
    autofocus.get_piezo_range_um()
    autofocus.set_servo_enable(True)                    # enable autofocus
    autofocus.set_digipot_mode('Offset')                # set digipot for user
    input('\nRe-test stability (enter to continue)\n')  # is it working? (test)
    if not autofocus.get_focus_flag():                  # has it found focus?
        print('\n***WARNING***: focus flag=FALSE\n')

    relative_move_microns = np.linspace(-5, 5, 3)
    stack = autofocus.stack_generator(relative_move_microns)
    for i in range(len(relative_move_microns)):
        input(f'Press enter to move to next slice {i}')
        next(stack)
    input('Return to zero')
    next(stack)
    print('Done with stack.')
    autofocus.close()