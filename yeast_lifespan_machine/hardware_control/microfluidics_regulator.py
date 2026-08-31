import json
import warnings

import numpy as np

from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()

try:
    from . import ni ## https://github.com/AndrewGYork/tools/blob/master/ni.py
except Exception:
    ni = None
    warnings.warn('Unable to import ni.py')
try:
    from . import arduino ##
except OSError:
    arduino = None
    warnings.warn('Unable to import arduino')

class MicrofluidicsRegulator(object):
    def __init__(self, ni_card_name='Dev1', max_psi=30.0, verbose=True,
                 temp_pressure_path=None):
        '''
        - ni_card_name -- str; This must match the card name. This can be
            found (or set) using niMAX.
        - max_psi -- float; The max pressure that the regulator can supply.
            This can be found looking up the exact model number of the
            Hoerbringer regulator. The first regulator bought for use at calico
            was a 30 PSI regulator.
        - verbose -- Boolean; Set to true to see print statements from the
            regulator.
        '''
        self.verbose = verbose
        if self.verbose:
            logger.print('Initializing regulator...')
        self._temp_pressure_path = temp_pressure_path
        if self._temp_pressure_path is None:
            self._temp_pressure_path = '_pressures.json'

        self.max_psi = max_psi
        self.ni_card = ni.Analog_Out(
            rate=1e3,
            num_channels=2,
            verbose=verbose,
            daq_type='6001',
            board_name=ni_card_name)
        self._volts = np.zeros((100, 2)) ## 100 was an arbitrary choice
        self._load_previous_pressures()
        self.set_pressure(*self.pressures_psi)
        if self.verbose:
            logger.print('Done initizalizing regulator')
        return None

    def _load_previous_pressures(self):
        logger.print('Will load previous pressures')
        try:
            with open(self._temp_pressure_path, 'r') as tmp:
                self.pressures_psi = json.load(tmp)
            assert len(self.pressures_psi) == 2
            for cn, psi in enumerate(self.pressures_psi):
                if psi is None:
                    continue
            logger.print('Did load pressures')
        except (FileNotFoundError, AssertionError):
            if self.verbose:
                logger.warning('Unable to load pressures, will set to 0')
            self.pressures_psi = [0, 0]
    def _save_pressures(self):
        with open(self._temp_pressure_path, 'w') as tmp:
            json.dump(self.pressures_psi, tmp)

    def set_pressure(self, channel_0_psi=None, channel_1_psi=None):
        '''
        Used to set the pressure (PSI) of the regulor.
        - channel_0_psi -- float; Pressure to set the regulator to. Default
            value is `None` and pressure for this channel is not changed.
        - channel_1_psi -- float; Pressure to set the regulator to. Default
            value is `None` and pressure for this channel is not changed.
        '''
        if channel_0_psi is not None:
            if self.verbose:
                logger.info('Setting regulator channel 0 pressure to %.2f'
                      % channel_0_psi)
            self._volts[:, 0] = self._psi_to_volts(channel_0_psi)
            self.pressures_psi[0] = channel_0_psi
        if channel_1_psi is not None:
            if self.verbose:
                logger.info('Setting regulator channel 1 pressure to %.2f'
                      % channel_1_psi)
            self._volts[:, 1] = self._psi_to_volts(channel_1_psi)
            self.pressures_psi[1] = channel_1_psi
        self.ni_card.play_voltages(
            voltages=self._volts, block=False, force_final_zeros=False)
        self._save_pressures()

    def _psi_to_volts(self, psi):
        assert 0 <= psi <= self.max_psi, 'Please use a pressure in range!'
        return (psi/self.max_psi)*10

    def close(self):
        if self.verbose:
            logger.print('Shutting down regulator.')
        self._volts[:, :] = 0
        self.ni_card.play_voltages(voltages=self._volts, block=False)
        self.ni_card.close()

class ArduinoMicrofluidicsRegulator(MicrofluidicsRegulator):
    def __init__(self, board=None, which_port=None, max_psi=30.0, 
                 verbose=True, temp_pressure_path=None):
        if board is not None:
            self.board = board
        else:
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
                self._board_created = True
        self.verbose = verbose
        if self.verbose:
            logger.print('Initializing regulator...')
        self._temp_pressure_path = temp_pressure_path
        if self._temp_pressure_path is None:
            self._temp_pressure_path = '_pressures.json'
        self.max_psi = max_psi
        self._load_previous_pressures()
        self.set_pressure(*self.pressures_psi)
        if self.verbose:
            logger.print('Done initizalizing regulator')
        return None

    def set_pressure(self, channel_0_psi=None, channel_1_psi=None):
        '''
        Used to set the pressure (PSI) of the regulor.
        - channel_0_psi -- float; Pressure to set the regulator to. Default
            value is `None` and pressure for this channel is not changed.
        - channel_1_psi -- float; Pressure to set the regulator to. Default
            value is `None` and pressure for this channel is not changed.
        '''
        if channel_0_psi is not None:
            if self.verbose:
                logger.info('Setting regulator channel 0 pressure to %.2f'
                      % channel_0_psi)
            self.pressures_psi[0] = channel_0_psi
            self.board.set_ao(0, self._psi_to_volts(channel_0_psi))
        if channel_1_psi is not None:
            if self.verbose:
                logger.info('Setting regulator channel 1 pressure to %.2f'
                      % channel_1_psi)
            self.pressures_psi[1] = channel_1_psi
            self.board.set_ao(1, self._psi_to_volts(channel_1_psi))
        self._save_pressures()

    def close(self):
        if self.verbose:
            logger.print('Shutting down regulator.')
        self.board.set_ao(0, self._psi_to_volts(0))
        self.board.set_ao(1, self._psi_to_volts(0))
        if self._board_created:
            self.board.close()

if __name__ == '__main__':
    import time
    regulator  = MicrofluidicsRegulator()
    for psi in np.linspace(0, regulator.max_psi, 100):
        regulator.set_pressure(channel_0_psi=psi)
        print('%.2f PSI' % psi)
        input('Waiting for you to hit enter')
    regulator.close()
