import threading

from .. import arduino
from .mocked_interfaces import mocked_arduino_serial
from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()

class katara(arduino.katara):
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
        self.port = mocked_arduino_serial.MockedArduino()
        self.port_lock = threading.Lock()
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


class CombinedPnuematicController(arduino.CombinedPnuematicController):
    def __init__(self, which_port=None, verbose=True):
        self.port = mocked_arduino_serial.MockedArduino()
        self.port_lock = threading.Lock()
        self.verbose = verbose
        msg = self._read()
        if msg == '':
            msg = self._send('PING')
            assert msg == 'OK', "Unexpected response: %s" % msg
        else:
            assert msg == 'Calico AODO is ready', "Unexpected response: %s" % msg
        self.pins_used = list(range(0, 8))


if __name__ == '__main__':
    import time
    which_port = '/dev/cu.usbmodem141201'
    katara1 = katara(which_port, board_id=1, verbose_port=False)
    for pin in range(7,13):
        katara1.set_high(pin)
    katara1.set_high(2)
    katara1.set_high(3)
    print('Disconnecting from arduino...')
    katara1.close()
    # time.sleep(5)
    # print('Reconnecting to arduino...')
    # katara2 = katara(which_port, board_id=1, verbose_port=False)
    # katara2.check_pins()
    # for pin in range(7,13):
    #     katara2.set_low(pin)
    # katara2.set_low(2)
    # katara2.set_low(3)
    # katara2.close()


