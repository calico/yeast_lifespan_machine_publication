import platform
import threading

import serial

from yeast_lifespan_machine.utils.logging import LifespanLogger
logger = LifespanLogger()

DEFAULT_PINS = [2, 3, 4, 5, 6, 7, 8, 9]

class katara(object):
    ''' Script for running Arduino Mega2560 to drive a Katara Shield PCB.
        - The Katara PCB was manufactured according to "Controller for
        microfluidic large-scale integration" by Jonathan A White and
        Aaron M Streets (http://dx.doi.org/10.1101/188615)
        - This python script is made to run with Arduino firmware script:
        "ArduinoMega_Calico_Katara_firmware_1.0.ino"
        The arduino must be flashed with this firmware first!

        WARNING!: There are a number of quirks and bugs that should be noted
        before using this hardware:

        1) The Katara Shield PCB power connector must be connected to the power
        supply lead BEFORE THE POWER SUPPLY IS POWERED. Otherwise charging
        the capacitor on the PCB creates large voltages that will typically
        destroy the arduino.
        2) The Katara PCB capacitor holds significant power at 35V and should be
        specifically drained using an appropriate load (like a solenoid) to avoid
        electric shock before manipulating the PCB or making connections etc.
        3) The Katara Shield PCB is designed to use all 70 I/O pins that are
        available on the Arduino Mega2560. However in practice some of these pins
        are affected by the Katara PCB and some are affected by the Arduino power
        on sequence so we decided to remove these pins both physically by bending
        them down on the Katara PCB (so they don't connect) and also avoiding
        them in our code. They are: pins, 0 to 1 and pins 13 to 21.
        4) The Arduino will reset it I/O pins to 0V upon power up. However by
        using the dsrdtr=True command we have set the Arduino to not reboot
        upon making a serial port connection and therefore maintain its pin
        voltages as previously set.
    '''
    def __init__(self, which_port, board_id=None,
                 verbose=True, verbose_port=True):
        self.verbose = verbose
        self.verbose_port = verbose_port
        ### Explanation of serial comms options ###
        ##
        ## dsrdtr=True prevents ardunio reboot upon open serial port
        ## and stops logic pins being reset.
        ##
        ## .2s timeout prevents port.readline() from hanging when connecting
        ## to a previously initialized arduino. `PING` command is then used to
        ## check arduino's capability to respond.
        self.port_lock = threading.Lock()
        self.port = serial.Serial(port=which_port, baudrate=9600,
                                  dsrdtr=True, timeout=1)
        msg = self._read()
        if msg == '':
            msg = self._send('PING')
            assert msg == 'OK', "Unexpected response: %s" % msg
        else:
            assert msg == 'Katara is ready', "Unexpected response: %s" % msg
        logger.debug('Katara: getting board ID...')
        self.set_board_verbosity(False)
        self.board_id = int(self._send('ID'))
        if board_id is not None:
            assert self.board_id == board_id,(
                "Unexpected board ID: %d" % self.board_id)
        logger.debug('Katara: board ID is %d'% self.board_id)
        self.pins_used = self._get_pins_used()
        self.set_board_verbosity(True)


    def _get_pins_used(self):
        logger.debug('Katara: Getting pins used...')
        response = self._send('PINS?')
        if not (response.startswith('Unknown') or response.startswith('NO')):
            self.pins_used = [int(p) for p in response.split(',')]
        else: ## must be old firmware
            logger.warning('Firmware unable to provide correct pins...using defaults')
            self.pins_used = DEFAULT_PINS
        logger.debug(f'   {self.pins_used}')
        return self.pins_used

    def set_board_verbosity(self, board_verbosity=True):
        logger.debug('Katara: setting board verbosity: %s'% board_verbosity)
        if board_verbosity:
            msg = self._send('VERBOSE 1')
            assert  msg == 'Arduino verbosity set to high'
        else:
            msg = self._send('VERBOSE 0')
            assert msg == 'OK'
        self.board_verbosity = board_verbosity
        logger.debug('Katara: set board verbosity: %s'% board_verbosity)
        return None

    def set_high(self, pin_number, force=True):
        assert 1 < pin_number < 13 or 21 < pin_number < 70,(
            'Pin number %d not allowed' % pin_number)
        logger.debug('Katara: setting pin %d HIGH' % pin_number)
        msg = self._send('ON %02d' % pin_number)
        logger.debug(' Katara: set pin %d HIGH' % pin_number)
        return None

    def set_low(self, pin_number, force=True):
        assert 1 < pin_number < 13 or 21 < pin_number < 70,(
            'Pin number %d not allowed' % pin_number)
        logger.debug('Katara: setting pin %d LOW' % pin_number)
        msg = self._send('OFF %02d' % pin_number)
        logger.debug(' Katara: set pin %d LOW' % pin_number)
        return None

    def pin_status(self, pin_number):
        assert 1 < pin_number < 13 or 21 < pin_number < 70,(
            'Pin number %d not allowed' % pin_number)
        logger.debug('Katara: checking status of pin %d'%pin_number)
        msg = self._send('STATUS %02d' % pin_number)
        if self.board_verbosity:
            pin_status = int(msg.split('=')[-1])
        else:
            pin_status = int(msg)
        logger.debug(' Katara: pin%d is %s'% (
            pin_number, {0:'LOW',1:'HIGH'}[pin_status]))
        return pin_status

    def check_pins(self, pins_to_check=None):
        if pins_to_check is None:
            pins_to_check = list(range(2, 13))+list(range(22, 70))
        verbose, self.verbose = self.verbose, False
        logger.debug(' Katara: checking pin states...')
        pin_states = {pin:self.pin_status(pin) for pin in pins_to_check}
        self.verbose = verbose
        logger.debug('Done!')
        for pin, state in pin_states.items():
            logger.debug('    Pin: %2d  State: %d'% (pin, state))
        return pin_states

    def _send(self, msg):
        with self.port_lock:
            msg = bytes(msg+'\r\n', 'ascii')
            self.port.write(msg)
            logger.debug('  Katara -> %s'% msg)
            return self._read()

    def _read(self):
        msg = self.port.readline()
        logger.debug('  Katara <- %s' % msg)
        msg = msg.strip().decode('ascii')
        return msg

    def close(self):
        self.port.close()


class SutterAO(object):
    ''' 
    '''
    def __init__(self, which_port,
                 verbose=True, verbose_port=True):
        self.verbose = verbose
        self.verbose_port = verbose_port
        ### Explanation of serial comms options ###
        ##
        ## dsrdtr=True prevents ardunio reboot upon open serial port
        ## and stops logic pins being reset.
        ##
        ## .2s timeout prevents port.readline() from hanging when connecting
        ## to a previously initialized arduino. `PING` command is then used to
        ## check arduino's capability to respond.
        self.port = serial.Serial(port=which_port, baudrate=9600,
                                  dsrdtr=True, timeout=1)
        msg = self._read()
        if msg == '':
            msg = self._send('PING')
            assert msg == 'OK', "Unexpected response: %s" % msg
        else:
            assert msg == 'OK', "Unexpected response: %s" % msg
        self.set_board_verbosity(False)
        self.board_id = self._send('ID')
        assert self.board_id == 'sutter_ao',(
            "Unexpected board ID: %s" % self.board_id)
        logger.debug('SutterAO: board ID is %s'% self.board_id)
        self.set_board_verbosity(True)

    def set_board_verbosity(self, board_verbosity=True):
        logger.debug('SutterAO: setting board verbosity: %s'% board_verbosity)
        if board_verbosity:
            msg = self._send('VERBOSE 1')
            assert  msg == 'Arduino verbosity set to high'
        else:
            msg = self._send('VERBOSE 0')
            assert msg == 'OK'
        self.board_verbosity = board_verbosity
        logger.debug('SutterAO: set board verbosity: %s'% board_verbosity)
        return None

    def set_intensity(self, intensity=0):
        assert 0 <= intensity <= 255, (
            'Intensity %d our of range {0..255}' % intensity)
        logger.debug('SutterAO: setting pin to %d' % intensity)
        msg = self._send('AO %03d' % intensity)
        logger.debug(' SutterAO: set pin to %d' % intensity)
        return None

    def get_intenisty(self):
        raise NotImplementedError

    def _send(self, msg):
        msg = bytes(msg+'\r\n', 'ascii')
        self.port.write(msg)
        logger.debug('  SutterAO -> %s'% msg)
        return self._read()

    def _read(self):
        msg = self.port.readline()
        logger.debug('  SutterAO  <- %s' % msg)
        msg = msg.strip().decode('ascii')
        return msg

    def close(self):    
        self.port.close()

class CombinedPnuematicController(katara):
    def __init__(self, which_port, verbose=True):
        # dsrdtr needs to be false on windows, True on linux
        is_windows = platform.system() == 'Windows'
        self.port = serial.Serial(
            port=which_port, 
            baudrate=9600,
            timeout=.2,
            dsrdtr=not is_windows
        )
        self.port_lock = threading.Lock()
        self.verbose = verbose
        msg = self._read()
        if msg == '':
            msg = self._send('PING')
            assert msg == 'OK', "Unexpected response: %s" % msg
            logger.debug('Connected to an already initialized board')
        else:
            assert msg == 'Calico AODO is ready', "Unexpected response: %s" % msg
            logger.debug('Connecting to a recently restarted board.')
        self.pins_used = list(range(0, 8))

    def _send(self, msg):
        with self.port_lock:
            logger.debug('  CombinedPnuematicController -> %s'% msg)
            msg = bytes(msg+'\r\n', 'ascii')
            self.port.write(msg)
            return self._read()

    def _read(self):
        msg = self.port.readline()
        msg = msg.strip().decode('ascii')
        logger.debug('  CombinedPnuematicController <- %s' % msg)
        return msg

    def set_high(self, pin_number):
        logger.debug('Pnuematic Controller: setting pin %d HIGH' % pin_number)
        msg = self._send(f'DO {pin_number:d} 1')
        assert not msg.startswith('Invalid'), 'Error setting pin %d HIGH' % pin_number
        logger.debug(' Pnuematic Controller: set pin %d HIGH' % pin_number)
        return None

    def set_low(self, pin_number, force=True):
        logger.debug('Pnuematic Controller: setting pin %d LOW' % pin_number)
        msg = self._send(f'DO {pin_number:d} 0')
        assert not msg.startswith('Invalid'), 'Error setting pin %d LOW' % pin_number
        logger.debug(' Pnuematic Controller: set pin %d HIGH' % pin_number)
        return None

    def pin_status(self, pin_number):
        logger.debug('Pnuematic Controller: checking status of pin %d'%pin_number)
        msg = self._send(f'DO {pin_number:d} ?')
        assert not msg.startswith('Invalid'), 'Error checking pin %d' % pin_number
        _, pin, status = msg.split()
        assert int(pin) == pin_number, 'Unexpected pin number: %d' % int(pin)
        return int(status)

    def set_ao(self, ao_pin, ao_voltage):
        logger.debug('Pnuematic Controller: setting AO pin %d to %f' % (ao_pin, ao_voltage))
        msg = self._send(f'AO {ao_pin:d} {ao_voltage:.3f}')
        assert not msg.startswith('Invalid'), 'Error setting AO pin %d to %f' % (ao_pin, ao_voltage)
        logger.debug(' Pnuematic Controller: set AO pin %d to %f' % (ao_pin, ao_voltage))
        return None

    def get_ao(self, ao_pin):
        logger.debug('Pnuematic Controller: getting AO pin %d' % ao_pin)
        msg = self._send(f'AO {ao_pin:d} ?')
        assert not msg.startswith('Invalid'), 'Error getting AO pin %d' % ao_pin
        _, pin, voltage = msg.split()
        assert int(pin) == ao_pin, 'Unexpected pin number: %d' % int(pin)
        return float(voltage)
    

if __name__ == '__main__':
    import numpy as np
    which_port = '/dev/cu.usbmodem1101'
    CombinedPnuematicController = CombinedPnuematicController(which_port, verbose=True)
    # for pin in range(0,8):
    #     CombinedPnuematicController.set_high(pin)
    #     print(CombinedPnuematicController.pin_status(pin))
    # for pin in range(0,8):
    #     CombinedPnuematicController.set_low(pin)
    #     print(CombinedPnuematicController.pin_status(pin))
    # print('Disconnecting from arduino...')
    # for v in np.linspace(0, 10, 11):
    #     CombinedPnuematicController.set_ao(0, v)
    #     print(CombinedPnuematicController.get_ao(0))
    # CombinedPnuematicController.set_ao(0, 0)
    # for v in np.linspace(10, 0, 11):
    #     CombinedPnuematicController.set_ao(1, v)
    #     print(CombinedPnuematicController.get_ao(1))
    # CombinedPnuematicController.set_ao(1, 0)
    # time.sleep(5)
    # print('Reconnecting to arduino...')
    # katara2 = katara(which_port, board_id=1, verbose_port=False)
    # katara2.check_pins()
    # for pin in range(7,13):
    #     katara2.set_low(pin)
    # katara2.set_low(2)
    # katara2.set_low(3)
    # katara2.close()
