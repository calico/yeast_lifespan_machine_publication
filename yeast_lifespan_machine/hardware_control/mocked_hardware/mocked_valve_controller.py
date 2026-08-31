from .. import valve_controller
from . import mocked_arduino as arduino

class MicrofluidicValveController(valve_controller.MicrofluidicValveController):
    def __init__(self, which_port=None, board_id=None, verbose=True,
                 verbose_port=True, valve_names={}, type='katara',
                 pins_used=None):
        '''Mocked valve controller.

        Builds a mocked arduino board (a katara, or a combined pneumatic
        controller when ``type == 'combined'``) and defers the rest of the
        setup to the real MicrofluidicValveController, which accepts a
        pre-built ``board``.

        - which_port -- str; name of serial port to use
        - board_id -- int; Specify if you want to enforce which arduino board
            the controller has inside. Defaults to None (does not enforce)
        - verbose / verbose_port -- passed to the mocked board.
        - valve_names -- {valve_name(str): valve_id(int)}; optional map of
            user-specified names for each valve.
        - type -- 'katara' | 'combined'; which mocked board to build.
        - pins_used -- [int, ...]; list of pins used, indexed by valve_id.
        '''
        if type == 'combined':
            board = arduino.CombinedPnuematicController(
                which_port=which_port, verbose=verbose)
        elif type == 'katara':
            board = arduino.katara(which_port=which_port,
                                   board_id=board_id,
                                   verbose=verbose,
                                   verbose_port=verbose_port)
        else:
            raise ValueError('Unknown type of valve controller')
        super().__init__(board=board, valve_names=valve_names,
                         pins_used=pins_used, verbose=verbose)


if __name__ == '__main__':
    import time
    valve_controller = MicrofluidicValveController(
        which_port='/dev/cu.usbmodem141201',
        board_id=None, ## Do not check board id
        verbose=False,
        verbose_port=False,
        # pins_used=[2, 3, 4, 5, 6, 7, 8, 9],
        valve_names={'media': 0})
    print('Opening valves')
    valve_controller.set_valve('media', 'OPEN')
    valve_controller.set_valve(2, 'OPEN')
    print('Waiting...')
    time.sleep(1)
    print('Closing valves')
    valve_controller.set_valve(0, 'CLOSED')
    valve_controller.set_valve(2, 'CLOSED')
    for i in range(3):
        for v in range(3):
            valve_controller.set_valve(v, 'OPEN')
            time.sleep(.1)
            valve_controller.set_valve(v, 'CLOSED')
    valve_controller.close()