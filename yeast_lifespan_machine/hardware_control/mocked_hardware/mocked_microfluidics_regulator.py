from .mocked_interfaces import mocked_ni_api
from .. import microfluidics_regulator
from .. import ni
ni.api = mocked_ni_api.MockedNiApi()


class MicrofluidicsRegulator(microfluidics_regulator.MicrofluidicsRegulator):
    pass


if __name__ == '__main__':
    import time
    import numpy as np
    regulator  = MicrofluidicsRegulator()
    for psi in np.linspace(0, regulator.max_psi, 100):
        regulator.set_pressure(channel_0_psi=psi)
        print('%.2f PSI' % psi)
        input('Waiting for you to hit enter')
    regulator.close()