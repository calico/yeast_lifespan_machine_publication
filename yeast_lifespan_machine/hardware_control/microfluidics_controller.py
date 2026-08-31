import json
import warnings
import time

from ..utils import concurrency_tools as ct
from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()

try:
    from .valve_controller import MicrofluidicValveController
except:
    valve_controller = None
    warnings.warn(
        'Unable to import `valve_controller` or `microfluidics_regulator`.'
        ' This might be because you dont have the correct depenencies.'
        ' This might be because you are on a Mac and cant run ni.py'
        ' You can still create a dummy version of the controller')
try:
    from .microfluidics_regulator import MicrofluidicsRegulator, ArduinoMicrofluidicsRegulator
except:
    raise
    microfluidics_regulator = None
    warnings.warn(
        'Unable to import `valve_controller` or `microfluidics_regulator`.'
        ' This might be because you dont have the correct depenencies.'
        ' This might be because you are on a Mac and cant run ni.py'
        ' You can still create a dummy version of the controller')

class DummyValveController(object):
    def __init__(self, valve_names={}):
        self.valve_states = [
            'OPEN', 'OPEN', 'OPEN', 'OPEN', 'OPEN', 'OPEN', 'OPEN', 'OPEN']
        self.valve_names = valve_names
        self.pins_used = list(range(8))

    def set_valve(self, valve, state):
        valve_id = self.valve_names.get(valve, valve) ## if name provided
        self.valve_states[valve_id] = state
        logger.info('valve %s-%d set to %s' % (valve, valve_id, state))

    def close(self):
        pass

class DummyMicrofluidicsRegulator(object):
    def __init__(self):
        self.pressures_psi = [0, 0]
        self.max_psi = 30
    def set_pressure(self, channel_0_psi=None, channel_1_psi=None):
        if channel_0_psi is not None:
            logger.info('Channel0 pressure set to %.2f'%channel_0_psi)
            self.pressures_psi[0] = channel_0_psi
        if channel_1_psi is not None:
            logger.info('Channel1 pressure set to %.2f'%channel_1_psi)
            self.pressures_psi[1] = channel_1_psi
    def close(self):
        pass

class DefaultMicroFluidicsConfiguration:
        type='calico-combined'
        valve_controller_port = '/dev/cu.usbmodem1101'
        valve_names = '{"Media":0, "Cells":1, "Waste":2}'
        valve_named_states = '''{
            "Prime": {
                "Media":"CLOSED",
                "Cells":"OPEN",
                "Waste":"CLOSED"},
            "Load": {
                "Media":"OPEN",
                "Cells":"CLOSED",
                "Waste":"CLOSED"},
            "Run": {
                 "Media":"CLOSED",
                 "Cells":"OPEN",
                 "Waste":"CLOSED"},
            "NoFlow": {
                "Media":"OPEN",
                "Cells":"OPEN",
                "Waste":"OPEN"},
            "WashLoadingPort": {
                "Media":"CLOSED",
                "Cells":"CLOSED",
                "Waste":"CLOSED"}}'''
        regulator_named_states = '''{
            "Prime_Cells_Stage_1": [
                2,
                0
            ],
            "Prime_Cells_Stage_2": [
                5,
                0
            ],
            "Prime_Media_Lines": [
                null,
                1.5
            ],
            "Run": [
                0,
                6
            ]
        }'''
        regulator_port = '/dev/ttyUSB2'
        regulator_max_psi = 30.0
        regulator_n_channels = 2

class DefaultElveflowConfiguration:
        type='elveflow'
        mux_device_name = 'MUX'
        valve_names = '{"Media":0, "Cells":1, "Waste":2}'
        valve_named_states = '''{
            "Prime": {
                "Media":"CLOSED",
                "Cells":"OPEN",
                "Waste":"CLOSED"},
            "Load": {
                "Media":"OPEN",
                "Cells":"CLOSED",
                "Waste":"CLOSED"},
            "Run": {
                 "Media":"CLOSED",
                 "Cells":"OPEN",
                 "Waste":"CLOSED"},
            "NoFlow": {
                "Media":"OPEN",
                "Cells":"OPEN",
                "Waste":"OPEN"},
            "WashLoadingPort": {
                "Media":"CLOSED",
                "Cells":"CLOSED",
                "Waste":"CLOSED"}}'''
        ob1_device_name = 'OB1'
        ob1_regulator_types = [2, 2, 2, 2]
        regulator_n_channels = 4



class MicrofluidicController(object):
    def __init__(self,
                 config=DefaultMicroFluidicsConfiguration(),
                 demo_valve_controller=False,
                 demo_regulator=False):
        self.config = config
        if demo_valve_controller:
            self.dummy_valve_controller = True
            self.valve_controller =  DummyValveController(
                valve_names=json.loads(getattr(self.config, 'valve_names', '{}')))
        else:
            self.dummy_valve_controller = False
            if self.config.type == 'calico':
                self.valve_controller = MicrofluidicValveController(
                    which_port=getattr(self.config, 'valve_controller_port'),
                    valve_names=json.loads(getattr(self.config, 'valve_names', '{}')),
                )
            elif self.config.type == 'calico-combined':
                self.valve_controller = MicrofluidicValveController(
                    which_port=getattr(self.config, 'valve_controller_port'),
                    valve_names=json.loads(getattr(self.config, 'valve_names', '{}')),
                    type='combined'
                )
            elif self.config.type == 'elveflow':
                try:
                    from yeast_lifespan_machine.hardware_control import elveflow
                except:
                    elveflow = None
                    logger.warning('Unable to import `elveflow`')
                    logger.warning('Have you installed the labview runtime engine?')
                self.valve_controller = elveflow.MuxFlowSwitches(
                    device_name = getattr(self.config, 'valve_controller_port',
                                          'Dev1'),
                    valve_names=json.loads(getattr(self.config, 'valve_names', '{}')))
        if demo_regulator:
            self.dummy_regulator = True
            self.regulator = DummyMicrofluidicsRegulator()
        else:
            self.dummy_regulator = False
            if self.config.type == 'calico':
                self.regulator = MicrofluidicsRegulator(
                    ni_card_name=getattr(self.config, 'regulator_port'),
                    max_psi=getattr(self.config, 'regulator_max_psi'),)
            elif self.config.type == 'calico-combined':
                self.regulator = ArduinoMicrofluidicsRegulator(
                    board=self.valve_controller.board,
                    max_psi=getattr(self.config, 'regulator_max_psi'),)
            elif self.config.type == 'elveflow':
                try:
                    from yeast_lifespan_machine.hardware_control import elveflow
                except:
                    elveflow = None
                    logger.warning('Unable to import `elveflow`')
                    logger.warning('Have you installed the labview runtime engine?')
                logger.debug(getattr(self.config, 'regulator_port','01B1717E'))
                logger.debug(json.loads(
                    self.config.additional_configuration)[
                        'regulator_max_psi'])
                self.regulator = elveflow.Ob1PressureController(
                    device_name = getattr(self.config, 'regulator_port','01B1717E'),
                    regulator_types = json.loads(
                        self.config.additional_configuration)[
                            'regulator_max_psi'])
        named_valve_states = getattr(self.config, 'valve_named_states', '{}')
        self.named_valve_states = json.loads(named_valve_states)
        named_regulator_states = getattr(self.config, 'regulator_named_states', '{}')
        self.named_regulator_states = json.loads(named_regulator_states)
        return None

    def set_valve_configuration(self, named_state):
        assert named_state in self.named_valve_states, \
            '%s are only known valve configurations' % self.named_valve_states
        state_to_apply = self.named_valve_states[named_state]
        ## Prior to doing ANYTHING, make sure that the controller knows about
        ## these valve names/states.
        if self.config.type == 'calico':
            assert set(state_to_apply.keys()) <= set(
                range(len(self.valve_controller.pins_used))).union(
                    set(self.valve_controller.valve_names.keys())), (
                        'One or more illegal valve specification. Valve names'
                        ' defined in valve_controller.valve_names or pin_ids are '
                        'allowed.')
        assert set(state_to_apply.values()) <= {'CLOSED', 'OPEN'}, \
                'Invalid valve state in %s (only use OPEN/CLOSED)' % set(
                    state_to_apply.values())
        logger.debug(state_to_apply)
        for valve, state in state_to_apply.items():
            if (self.config.type == 'calico') or (self.config.type == 'calico-combined'):
                self.valve_controller.set_valve(valve, state)
            elif self.config.type == 'elveflow':
                self.valve_controller.set_valve(valve, state, blocking=False)
        if self.config.type == 'elveflow':
            self.valve_controller._set_valves()

    def start_run_duty_cycle(self, states, durations):
        self.run_valve_cycle = True
        self.valve_cycle_time = sum(durations) + .05 * len(states)
        self.valve_cycle_thread = ct.ResultThread(
            target=self._continue_run_duty_cycle,
            kwargs=dict(
                states=states,
                durations=durations
            )
        ).start()

    def stop_run_duty_cycle(self):
        self.run_valve_cycle = False
        if hasattr(self, 'valve_cycle_thread'):
            logger.info('Waiting for valve cycle to finish')
            logger.info('This may take up to %.2f seconds' % self.valve_cycle_time)
            self.valve_cycle_thread.get_result(timeout=self.valve_cycle_time)
            
    def _continue_run_duty_cycle(self, states, durations):
        while True:
            for state, duration in zip(states, durations):
                self.set_valve_configuration(state)
                time.sleep(duration)
                if not self.run_valve_cycle:
                    return


    def set_regulator_configuration(self, named_state):
        assert named_state in self.named_regulator_states, \
            '%s are only known valve configurations' % self.named_regulator_states
        self.regulator.set_pressure(*self.named_regulator_states[named_state])
            
    def close(self):
        self.valve_controller.close()
        self.regulator.close()

if __name__ == '__main__':
    import time
    config = DefaultMicroFluidicsConfiguration()
    controller=MicrofluidicController(
        config=DefaultMicroFluidicsConfiguration,
        demo_valve_controller=False,
        demo_regulator=False)
    controller.start_run_duty_cycle()
    time.sleep(3)
    controller.stop_run_duty_cycle()
    controller.close()
