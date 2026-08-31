import numpy as np
from . import pco_panda42
from yeast_lifespan_machine.hardware_control import ni

from yeast_lifespan_machine.utils import concurrency_tools as ct
import time

##
## TTL settings
## 
camera_ttl_card = 'do'
camera_ttl_line = 0

## 
## Create AO cards
##
class Config:
    pass
config = Config()

ao_type = getattr(config, 'ao_card_type', '9263')
ao_name = getattr(config, 'ao_card_name', 'cDAQ1Mod1')
ao_rate = getattr(config, 'ao_card_rate', 2e4)
ao_nchannels = getattr(config, 'ao_nchannels', 2)
do_type = getattr(config, 'do_card_type', '9401')
do_name = getattr(config, 'do_card_name', 'cDAQ1Mod2')
do_rate = getattr(config, 'do_card_rate', 2e4)
do_nchannels = getattr(config, 'do_nchannels', 2)
do_clock = getattr(config, 'do_card_clock_name', '/cDAQ1/ao/SampleClock')
do = ni.Analog_Out(
    num_channels=do_nchannels,
    rate=do_rate,
    daq_type=do_type,
    board_name=do_name,
    clock_name=do_clock,
    verbose=False)
ao = ni.Analog_Out(
    num_channels=ao_nchannels,
    rate=ao_rate,
    daq_type=ao_type,
    board_name=ao_name,
    verbose=False)

##
## Create camera
## 

camera = pco_panda42.Camera(verbose=False)
frames = 1
camera.apply_settings(frames, 100, timestamp='off')
exposures_us = [int((5e-3) * 1e6), int(240e-3 * 1e6)]
for i in range(1000):
    print(f'Loop {i}')
    print('   Will set exposure')

    camera._set_exposure_time_us(exposures_us[i%2])
    print(f'      Did set exposure to {exposures_us[i%2]}')
    ##
    ## Calculate voltages
    ##
    print('   Will calculate voltages')
    tl_ttl_length_s = 1e-3
    jitter_time_s = 1000e-6
    rolling_time_s = camera.rolling_time_us * 1e-6
    exposure_time_s = camera.exposure_us * 1e-6
    voltage_shape = (
        ao.s2p(
            jitter_time_s +
            rolling_time_s +
            exposure_time_s),
        do.num_channels)
    digits = np.zeros(voltage_shape, dtype=np.uint8)
    voltages = np.zeros((digits.shape[0], ao.num_channels))
    camera_array = digits if camera_ttl_card == 'do' else voltages
    camera_array[
        ao.s2p(jitter_time_s):ao.s2p(rolling_time_s+jitter_time_s),
        camera_ttl_line
    ] = 1
    print('      Did calculate voltages')
    ##
    ## Take images
    ## 
    
    img = np.zeros((1, 2048, 2048), dtype='uint16')
    record_times = []
    play_times = []
    for i2 in range(3):
        t0 = time.perf_counter()
        print('   Will play voltages')
        do.play_voltages(digits, block=False) 
        ao.play_voltages(voltages, block=False) # race condition!
        print('      Did start voltages')
        print('   Will record to memory')
        t1 = time.perf_counter()
        camera.record_to_memory( # -> waits for trigger
            allocated_memory=img, software_trigger=False)
        t2 = time.perf_counter()
        print('      Did record to memory')
        record_times.append(t2-t1)
        play_times.append(t1-t0)
    for r in record_times:
        print(f'   Record took {r:.03f}')
    for r in play_times:
        print(f'   Play took {r:.03f}')
    # img = np.zeros((1, 2048, 2048), dtype='uint16')
    # for i2 in range(3):
    #     print('   Will play voltages')
    #     th = ct.ResultThread(
    #         target=camera.record_to_memory,
    #         kwargs=dict(allocated_memory=img, software_trigger=False)
    #     ).start()
    #     do.play_voltages(digits, block=False) 
    #     ao.play_voltages(voltages, block=True) # race condition!
    #     th.join()

camera.close()
ao.close()
