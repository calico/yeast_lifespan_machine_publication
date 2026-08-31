import atexit
import threading
from .. import prior
from .mocked_interfaces import mocked_prior_serial
from ..prior import OutOfRange
from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()


class PureFocus850(prior.PureFocus850):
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
        self.port = mocked_prior_serial.MockedPureFocusSerialPort()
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

if __name__ == '__main__':
    import numpy as np 
    autofocus = PureFocus850(which_port='COM4', verbose=True, very_verbose=True)
    print('#'*80)
    print('Testing autofocus')
    print('#'*80)

    autofocus.set_laser_power(100)
    autofocus.set_laser_power(0)

    autofocus.set_pinhole(750, 200)
    autofocus.get_pinhole()

    sens = autofocus.get_sensor_values()
    import matplotlib.pyplot as plt
    plt.plot(sens)
    plt.show()

    autofocus.close()


    # input('Hit enter to try to lock')
    # autofocus.set_piezo_range_um(400)
    # autofocus.get_piezo_range_um()
    # autofocus.set_servo_enable(True)                    # enable autofocus
    # autofocus.set_digipot_mode('Offset')                # set digipot for user
    # input('\nRe-test stability (enter to continue)\n')  # is it working? (test)
    # if not autofocus.get_focus_flag():                  # has it found focus?
    #     print('\n***WARNING***: focus flag=FALSE\n')

    # autofocus.set_piezo_voltage(5)
    # relative_move_microns = np.linspace(-5, 5, 3)
    # stack = autofocus.stack_generator(relative_move_microns)
    # for i in range(len(relative_move_microns)):
    #     input(f'Press enter to move to next slice {i}')
    #     next(stack)
    # input('Return to zero')
    # next(stack)
    # print('Done with stack.')


