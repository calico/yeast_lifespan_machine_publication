import ctypes
import json
import sys
import time

from . import Elveflow64

try:
    from yeast_lifespan_machine.utils.logging import LifespanLogger
    logger = LifespanLogger()
except ImportError:
    import multiprocessing as mp
    logger = mp.get_logger()

class MuxFlowSwitches(object):
    def __init__(self, device_name='Dev1', n_valves=16, verbose=True,
                 temp_state_file_path=None, valve_names={}):
        self.verbose = verbose
        self.n_valves = n_valves
        self.valve_names = valve_names
        self.device_name = device_name
        self._temp_state_file_path = temp_state_file_path
        if self._temp_state_file_path is None:
            self._temp_state_file_path = '_mux_state.json'
        self._initialize_mux()
        self._load_previous_state()
        return None

    def _initialize_mux(self):
        self.device_name_bytes = self.device_name.encode('ascii')
        self.mux_id = ctypes.c_int32(0)
        error = Elveflow64.MUX_Initialization(self.device_name_bytes, self.mux_id)
        assert error == 0, 'Error code %s' % error

    def _load_previous_state(self):
        try:
            with open(self._temp_state_file_path, 'r') as tmp:
                self.valve_states = json.load(tmp)
            assert len(self.valve_states) == self.n_valves
        except (FileNotFoundError, ValueError, AssertionError):
            if self.verbose:
                logger.warning(
                    'No state file found at %s' % self._temp_state_file_path)
            self.valve_states = ['CLOSED' for v in  range(self.n_valves)]
        self._set_valves()

    def _set_valves(self):
        valve_states = (ctypes.c_int32*self.n_valves)
        valve_states = valve_states(
            *[1 if v=='OPEN' else 0 for v in self.valve_states])
        n_valves = ctypes.c_int32(self.n_valves)
        error = Elveflow64.MUX_Set_all_valves(self.mux_id, valve_states, n_valves)
        assert error == 0, 'Error code %s' % error
        with open(self._temp_state_file_path, 'w') as tmp:
            json.dump(self.valve_states, tmp)
        return None

    def set_valve(self, valve, state, blocking=True):
        '''Used to open/close a single valve at a time'''
        assert state in ['OPEN', 'CLOSED'], 'Only CLOSED/OPEN are allowed for valve state'
        if isinstance(valve, str):
            assert valve in self.valve_names, '%s are only defined valve name' % self.valve_names
            valve_id = self.valve_names[valve]
        elif isinstance(valve, int):
            assert 0 <= valve < self.n_valves, 'There are only %d valves' % self.n_valves
            valve_id = valve
        else:
            raise ValueError('Valves can only be indexed by defined name or `valve_id<int>``')
        if self.valve_states[valve_id] == state:
            return None
        self.valve_states[valve_id] = state
        if blocking:
            self._set_valves()
        return None

    def close(self):
        if self.verbose:
            logger.info('Will close MUX Controller...')
        Elveflow64.MUX_Destructor(self.mux_id)
        if self.verbose:
            logger.info('  Did close MUX Controller!')

class Ob1PressureController(object):
    def __init__(self, device_name='01B1717E', regulator_types = [2, 2, 0, 0],
                 verbose=True, temp_pressure_path=None, calibration_path=None):
        ''' regulator_types | list of 4 integers that define the type of
                regulator installed on the OB1.
            Regulator Type Definitions:
                Z_regulator_type_none 0
                Z_regulator _type__0_200_mbar 1
                Z_regulator _type__0_2000_mbar 2
                Z_regulator _type__0_8000_mbar 3
                Z_regulator _type_m1000_1000_mbar 4
        '''

        self.device_name = device_name
        self.verbose = verbose
        self.regulator_types = regulator_types
        self._temp_pressure_path = temp_pressure_path
        if self._temp_pressure_path is None:
            self._temp_pressure_path = '_ob1_pressures.json'
        self._calibration_path = calibration_path
        if self._calibration_path is None:
            self._calibration_path = '_ob1_calibration.json'
        self._initialize_ob1()

        return None

    def _load_previous_pressures(self):
        logger.info('Will load previous pressures')
        try:
            with open(self._temp_pressure_path, 'r') as tmp:
                self.pressures_psi = json.load(tmp)
            assert len(self.pressures_psi) == 4
            for cn, psi in enumerate(self.pressures_psi):
                if psi is None:
                    continue
                ## Make sure loaded pressures are not crazy
                self.pressures_psi[cn] = max(
                    self.psi_limits[self.regulator_types[cn]][0],
                    self.pressures_psi[cn])
                self.pressures_psi[cn] = min(
                    self.psi_limits[self.regulator_types[cn]][1],
                    self.pressures_psi[cn])
            logger.info('Did load pressures')
        except (FileNotFoundError, AssertionError):
            if self.verbose:
                logger.info('Unable to load pressures, will set to 0')
            self.pressures_psi = [
                0 if self.regulator_types[cn]!=0 else None for cn in range(4)]
    def _save_pressures(self):
        with open(self._temp_pressure_path, 'w') as tmp:
            json.dump(self.pressures_psi, tmp)

    def _load_previous_calibration(self):
        logger.info('Will load previous calibration')
        calibration_array =  ctypes.c_double*1000
        try:
            with open(self._calibration_path, 'r') as tmp:
                calibration_list = json.load(tmp)
            if self.verbose:
                logger.warning('Calibration Array:')
            self.calibration = calibration_array(*calibration_list)
            logger.warning('Calibration was loaded from %s' % self._calibration_path)
        except FileNotFoundError:
            if self.verbose:
                logger.warning('Unable to load calibration, will use default.')
            calibration_list = [0 for i in range(1000)]
            self.calibration = calibration_array(*calibration_list)
            error = Elveflow64.Elveflow_Calibration_Default(self.calibration, 1000)
            assert error == 0, 'Error code %s' % error
        return None

    def _initialize_ob1(self):
        self.ob1_id = ctypes.c_int32(0)
        device_name_bytes = self.device_name.encode('ascii')
        ## PSI limits are a property of the regulator (see SDK manual)
        self.psi_limits = {
            0: (self.mbar2psi(0), self.mbar2psi(0)),
            1: (self.mbar2psi(0), self.mbar2psi(200)),
            2: (self.mbar2psi(0), self.mbar2psi(2000)),
            3: (self.mbar2psi(0), self.mbar2psi(8000)),
            4: (self.mbar2psi(-1000), self.mbar2psi(1000))}
        error = Elveflow64.OB1_Initialization(
            device_name_bytes,
            self.regulator_types[0],
            self.regulator_types[1],
            self.regulator_types[2],
            self.regulator_types[3],
            self.ob1_id)
        assert error == 0, 'Error code %s' % error
        self._load_previous_calibration()
        self._load_previous_pressures()
        self.set_pressure(*self.pressures_psi)
        self.max_psi = max([self.psi_limits[self.regulator_types[cn]][1] for cn in range(4)])
        return None

    def calibrate(self):
        ''' Run calibration routine. Make sure all regulators are capped!'''
        error = Elveflow64.OB1_Calib(self.ob1_id, self.calibration, 1000)
        assert error == 0, 'Error code %s' % error
        with open(self._calibration_path, 'w') as tmp:
            json.dump([float(c) for c in self.calibration], tmp)



    def set_pressure(self, channel_0_psi=None, channel_1_psi=None,
                     channel_2_psi=None, channel_3_psi=None):
        to_set = locals()
        to_set.pop('self')
        for cn, (channel_name, psi) in enumerate(sorted(to_set.items())):
            if psi is not None:
                channel = ctypes.c_int32(cn+1)
                pressure = ctypes.c_double(
                    self.psi2mbar(
                        psi,
                        cn=cn,
                        enforce_range=True))
                error = Elveflow64.OB1_Set_Press(
                    self.ob1_id,
                    channel,
                    pressure,
                    self.calibration,
                    1000)
                assert error == 0, 'Error code %s' % error
                self.pressures_psi[cn] = psi
                if self.verbose:
                    logger.info('Set pressure of %d to %.2f' % (cn+1, psi))
        self._save_pressures()

    def get_pressure(self, cn, measure=True):
        channel = ctypes.c_int32(cn + 1)
        pressure = ctypes.c_double()
        measure = ctypes.c_int32(measure)
        error = Elveflow64.OB1_Get_Press(
            self.ob1_id,
            channel,
            measure, ## Just because
            self.calibration,
            pressure,
            1000) ## Just because
        assert error == 0, 'Error code %s' % error
        self.pressures_psi[cn] = self.mbar2psi(pressure.value)
        if self.verbose:
            logger.info('Pressure of c%d is %.2f' % (cn+1, self.pressures_psi[cn]))
        return pressure.value


    def psi2mbar(self, psi, cn=0, enforce_range=False):
        if enforce_range:
            min_allowed, max_allowed = self.psi_limits[self.regulator_types[cn]]
            assert min_allowed <= psi <= max_allowed, \
                '%.2f PSI is outside of allowable range (%.2f, %.2f) \
                for regulator type %d' % (psi, min_allowed, max_allowed,
                                          self.regulator_types[cn])
        return psi * 68.9476

    def mbar2psi(self, mbar):
        return float(mbar) / 68.9476

    def close(self):
        if self.verbose:
            logger.info('Will close OB1')
        error = Elveflow64.OB1_Destructor(self.ob1_id)
        assert error == 0, 'Error code %s' % error

if __name__ == '__main__':
    import time
    ob1 = Ob1PressureController()
    ob1.set_pressure(*[0, 5, None, None])
    ob1.get_pressure(1, measure=True)
    time.sleep(5)
    ob1.get_pressure(1, measure=True)
    ob1.set_pressure(*[0, 0, None, None])
    ob1.close()
    import time

    # mux = MuxFlowSwitches()
    # for i in range(16):
    #     mux.set_valve(i, 'OPEN', blocking=True)
    # time.sleep(3)
    # for i in range(16):
    #     mux.set_valve(i, 'CLOSED', blocking=True)
    # mux.close()
    # print('Valve one should still be open')
    # mux = MuxFlowSwitches()
    # mux._set_valves()
    # import time
    # time.sleep(5)
    # for i in range(16):
    #     mux.set_valve(i, 'CLOSED')
    # mux.close()


    # device_name = b'01B1717E'
    # r1, r2, r3, r4 = 1, 1, 0, 0
    # ob1_id = ctypes.c_int32(0)
    # Elveflow64.OB1_Initialization(device_name, r1, r2, r3, r4, ob1_id)
    #
    # calibration = ctypes.c_double*1000
    # calibration = calibration()
    #
    # error = Elveflow64.Elveflow_Calibration_Default(calibration, 1000)
    # # Elveflow64.OB1_Calib(ob1_id, calibration, 1000)
    # # for c in calibration:
    # #     print(c)
    #
    # ## Get pressures
    # channel = ctypes.c_int32(1)
    # pressure = ctypes.c_double()
    # Elveflow64.OB1_Get_Press(ob1_id, channel, 1, calibration, pressure, 1000)
    # print(pressure)
    #
    # ## Set pressures
    # channel = ctypes.c_int32(1)
    # pressure = ctypes.c_double(1000)
    # Elveflow64.OB1_Set_Press(ob1_id, channel, pressure, calibration, 1000)
    # print(pressure)
    #
    # ## Get pressures
    # channel = ctypes.c_int32(1)
    # pressure = ctypes.c_double()
    # Elveflow64.OB1_Get_Press(ob1_id, channel, 1, calibration, pressure, 1000)
    # print(pressure)
    #
    # ## Set pressures
    # channel = ctypes.c_int32(1)
    # pressure = ctypes.c_double(0)
    # Elveflow64.OB1_Set_Press(ob1_id, channel, pressure, calibration, 1000)
    # print(pressure)
    #
    # ## Get pressures
    # channel = ctypes.c_int32(1)
    # pressure = ctypes.c_double()
    # Elveflow64.OB1_Get_Press(ob1_id, channel, 1, calibration, pressure, 1000)
    # print(pressure)
