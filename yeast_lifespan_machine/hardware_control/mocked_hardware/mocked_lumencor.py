from .. import lumencor
from .mocked_interfaces import mocked_lumencor_serial


class SpectraX(lumencor.SpectraX):
    def _init_port(self, which_port):
        self.port = mocked_lumencor_serial.MockedSpectraXSerialPort()

if __name__ == '__main__':
    leds = ('395/25', '440/20', '470/24', '510/25', '550/15', '640/30')
    spx = SpectraX(
        which_port='COM5', led_names=leds, verbose=True)

    for led in spx.leds:
        spx.set_enable(True, led)
        for p in range(0, 20):
            spx.set_power(p, led)
        spx.set_enable(False, led)   

    spx.close()