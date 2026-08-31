from .mocked_interfaces import mocked_ni_api
from .. import ni

ni.api = mocked_ni_api.MockedNiApi()

class Analog_Out(ni.Analog_Out):
    pass

if __name__ == '__main__':
    import numpy as np
    ## Test basic functionality of the Analog_Out object
    # daq = Analog_Out(
    #     rate=1e3,
    #     num_channels=2,
    #     verbose=True,
    #     daq_type='6001', # Change this if you want to test another card
    #     board_name='Dev1')
    # try:
    #     daq.play_voltages()
    #     v = np.ones((1000, daq.num_channels), dtype=np.float64)
    #     v[:, :] = np.sin(np.linspace(0, np.pi, v.shape[0]
    #                                  )).reshape(v.shape[0], 1)
    #     daq.play_voltages(v)
    #     daq.verbose=False
    #     for i in range(10):
    #         daq.play_voltages()
    # finally:
    #     daq.verbose = True
    #     daq.close()

## This block tests an AO/DO play of 9401/9263 cards in a cDAQ-9174 chassis.

    ## 6733 test block
    # rate = 2e4
    # do_type = '6733_digital'
    # do_name = 'Dev1'
    # do_nchannels = 8
    # do_clock = '/Dev1/ao/SampleClock'
    # do = Analog_Out(
    #     num_channels=do_nchannels,
    #     rate=rate,
    #     daq_type=do_type,
    #     board_name=do_name,
    #     clock_name=do_clock,
    #     verbose=False)
    # ao_type = '6733'
    # ao_name = 'Dev1'
    # ao_nchannels = 8
    # ao = Analog_Out(
    #     num_channels=ao_nchannels,
    #     rate=rate,
    #     daq_type=ao_type,
    #     board_name=ao_name,
    #     verbose=False)

    ## 6738 test block
    rate = 2e4
    do_type = '6738_digital'
    do_name = 'Dev1'
    do_nchannels = 2
    do_clock = '/Dev1/ao/SampleClock'
    do = Analog_Out(
        num_channels=do_nchannels,
        rate=rate,
        daq_type=do_type,
        board_name=do_name,
        clock_name=do_clock,
        verbose=True)
    ao_type = '6738'
    ao_name = 'Dev1'
    ao_nchannels = 8
    ao = Analog_Out(
        num_channels=ao_nchannels,
        rate=rate,
        daq_type=ao_type,
        board_name=ao_name,
        verbose=True)
    digits = np.zeros((do.s2p(1), do_nchannels), np.dtype(np.uint8))
    volts = np.zeros((ao.s2p(1), ao_nchannels), np.dtype(np.float64))
    digits[do.s2p(.25):do.s2p(.75), :] = 1
    volts[ao.s2p(.25):ao.s2p(.75), :] = 10
    do.play_voltages(digits, block=False)
    ao.play_voltages(volts, block=True)
    do.close()
    ao.close()