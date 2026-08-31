from . import arduino
from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()

class MicrofluidicValveController(object):
    def __init__(self, board=None, which_port=None, board_id=None, verbose=True,
                 verbose_port=True, valve_names={}, type='katara',
                 pins_used=None):
        '''
        - which_port -- str; name of serial port to use
        - board_id -- int; Specify if you want to enforce which arduino board
            the controller has inside. Defaults to None (does not enforce)
        - verbose -- True|False; Passed to katara.
        - verbose_port -- True|False; Passed to katara. True will print all
            bytes sent/recieved on serial port.
        - valve_names -- {valve_name(str): valve_id(int)}; Map of user specified
            names for each valve. These are optional, but can make it easier to
            refer to each valve depending on their intended use. `valve_id`
            must have a pin specified in `pins_used`.
        - pins_used -- [int, int, ...]; List of pins used on arduino/katara
            to drive solenoid valves. valve_ids are used as an index for this
            list. The length of this list should match the number of valves in
            the controller box. Pins 0, 1, 13-21 are normally not used (see
            katara documentation.)
        '''
        self.verbose = verbose
        if board is not None:
            self.board = board
        elif type == 'katara':
            try:
                self.board = arduino.katara(which_port=which_port,
                                            board_id=board_id,
                                            verbose=verbose,
                                            verbose_port=verbose_port)
            except AssertionError:
                logger.error('Unexpected communication with arduino/katara')
                logger.error('Is the board flashed with the correct firmware? -- '+
                    'See arduino/katara documentation')
                logger.error('Did you specify the correct serial port?')
                raise
        elif type == 'combined':
            try:
                self.board = arduino.CombinedPnuematicController(
                    which_port=which_port, verbose=verbose)
            except AssertionError:
                logger.error('Unexpected communication with arduino/katara')
                logger.error('Is the board flashed with the correct firmware? -- '+
                    'See arduino/katara documentation')
                logger.error('Did you specify the correct serial port?')
                raise
        else:
            raise ValueError('Unknown type of valve controller')
        if pins_used is not None:
            self.pins_used = pins_used
        else:
            self.pins_used = self.board.pins_used
        for k, v in valve_names.items():
            assert isinstance(k, str), \
                    'Illegal valve name: %s \n' % k + \
                    'Only strings are allowed for valve names'
            assert isinstance(v, int) and v in list(range(len(self.pins_used))), \
                    'Illegal specified pin (%s)' % v + \
                    'Please use a valve number (int) in range of the # of'+\
                    'valves specified (`pins_used`).'
        self.valve_names = valve_names
        self.valve_states = [
            ('OPEN' if self.board.pin_status(pin) == 1 else 'CLOSED')
            for pin in self.pins_used]
        return None

    def set_valve(self, valve, state):
        '''
        Open and close valves
        arguments:
        - valve -- int | str; if int then provide index of valve you want to
            change [0-len(pins_used)]. If str, must be a key in self.valve_names.
        - state -- 'OPEN' | 'CLOSED'. str to define valve states
        '''
        if self.verbose:
            logger.info('Setting valve %s to %s' % (valve, state))
        valve_id = self.valve_names.get(valve, valve) ## if name provided
        pin = self.pins_used[valve_id]
        if self.valve_states[valve_id] == state:
            return state
        if state == 'CLOSED':
            self.board.set_low(pin)
        elif state == 'OPEN':
            self.board.set_high(pin)
        else:
            raise ValueError('Only CLOSED/OPEN are allowed for valve status')
        self.valve_states[valve_id] = ('OPEN' if self.board.pin_status(pin) == 1
                                       else 'CLOSED')
        assert self.valve_states[valve_id] == state, 'Unable to set %s to %s'% (
            valve, state)
        return None

    def close(self):
        self.board.close()
        return None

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
