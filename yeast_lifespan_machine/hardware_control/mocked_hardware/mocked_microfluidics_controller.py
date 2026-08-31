from .mocked_valve_controller import MicrofluidicValveController
from .mocked_microfluidics_regulator import MicrofluidicsRegulator

from .. import microfluidics_controller

microfluidics_controller.MicrofluidicValveController = MicrofluidicValveController
microfluidics_controller.MicrofluidicsRegulator = MicrofluidicsRegulator

class MicrofluidicController(microfluidics_controller.MicrofluidicController):
    pass

class DefaultMicroFluidicsConfiguration(microfluidics_controller.DefaultMicroFluidicsConfiguration):
    pass

if __name__ == '__main__':
    import time
    controller=MicrofluidicController(
        config=microfluidics_controller.DefaultMicroFluidicsConfiguration,
        demo_valve_controller=False,
        demo_regulator=False)
    controller.set_valve_configuration('NoFlow')
    time.sleep(3)
    controller.set_valve_configuration('WashLoadingPort')
    controller.close()
