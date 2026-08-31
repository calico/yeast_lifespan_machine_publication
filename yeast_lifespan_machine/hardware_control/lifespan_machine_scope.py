import datetime
import json
import os
import time
import warnings
import queue

import numpy as np

# Use the vendored tifffile (has imsave; the pip package removed it in recent
# releases). Matches how the rest of the repo imports it (utils.image_store etc.).
from ..utils import tifffile

from ..utils import concurrency_tools as ct
from ..utils import napari_in_subprocess
from ..utils import stack_utils
from . import display

MOCKED_ALL = bool(os.getenv('MOCK_YLM_HARDWARE', False))
MOCKED_NI = bool(os.getenv('MOCK_YLM_NI', False))
MOCKED_ASI = bool(os.getenv('MOCK_YLM_ASI', False))
MOCKED_PCO = bool(os.getenv('MOCK_YLM_PCO', False))
MOCKED_PRIOR = bool(os.getenv('MOCK_YLM_PRIOR', False))
MOCKED_OKO = bool(os.getenv('MOCK_YLM_OKO', False))
MOCKED_DISPLAY = bool(os.getenv('MOCK_YLM_DISPLAY', False))
MOCKED_SUTTER = bool(os.getenv('MOCK_YLM_SUTTER', False))
MOCKED_SPECTRA_X = bool(os.getenv('MOCK_YLM_SPECTRA_X', False))

# This runs at import time, before any logging handler/level is configured, so
# it stays a bare print (routing it through the logger would suppress it).
print('  Mocked hardware flags: ' + ', '.join(
    f'{name}={value}' for name, value in (
        ('ALL', MOCKED_ALL),
        ('NI', MOCKED_NI),
        ('ASI', MOCKED_ASI),
        ('PCO', MOCKED_PCO),
        ('PRIOR', MOCKED_PRIOR),
        ('OKO', MOCKED_OKO),
        ('DISPLAY', MOCKED_DISPLAY),
        ('SUTTER', MOCKED_SUTTER),
        ('SPECTRA_X', MOCKED_SPECTRA_X),
    )
))

### Need to make these the real modules 
if MOCKED_ALL or MOCKED_NI:
    from yeast_lifespan_machine.hardware_control.mocked_hardware import mocked_ni as ni
else:
    from yeast_lifespan_machine.hardware_control import ni
if MOCKED_ALL or MOCKED_ASI:
    from yeast_lifespan_machine.hardware_control.mocked_hardware import mocked_asi as asi
else:
    from yeast_lifespan_machine.hardware_control import asi
if MOCKED_ALL or MOCKED_PCO:
    from yeast_lifespan_machine.hardware_control.mocked_hardware import mocked_pco as pco
else:
    from yeast_lifespan_machine.hardware_control import pco
if MOCKED_ALL or MOCKED_PRIOR:
    from yeast_lifespan_machine.hardware_control.mocked_hardware import mocked_prior as prior
else:
    from yeast_lifespan_machine.hardware_control import prior
if MOCKED_ALL or MOCKED_OKO:
    from yeast_lifespan_machine.hardware_control.mocked_hardware import mocked_oko as oko
else:
    from yeast_lifespan_machine.hardware_control import oko
if MOCKED_ALL or MOCKED_SUTTER:
    from yeast_lifespan_machine.hardware_control.mocked_hardware import mocked_sutter as sutter
else:
    from yeast_lifespan_machine.hardware_control import sutter
if MOCKED_ALL or MOCKED_SPECTRA_X:
    from yeast_lifespan_machine.hardware_control.mocked_hardware import mocked_lumencor as lumencor
else:
    from yeast_lifespan_machine.hardware_control import lumencor

from yeast_lifespan_machine.utils.logging import LifespanLogger

try:
    import yeast_lifespan_machine as ylm
except:
    ylm = None

logger = LifespanLogger()

class SnapState():
    ''' Mutable namespace to communicate between threads. ''' 
    pass

##
## Yeast Lifespan Machine Microscope
## 
class LifespanMachineMicroscope:
    ''' Yeast Lifespan Machine Scope '''
    def __init__(self, config):
        self.configuration = config
        self.additional_configuration =  json.loads(
            getattr(self.configuration, 'additional_configuration', '{}'))
        self.fetch_channels()
        self.current_imaging_channel = None
        self._init_attribs()
        self._init_hardware()
        self._finish_all_tasks()

    def apply_settings(**kwargs):
        pass

    def fetch_channels(self):
        ylm.db.models.db.close_old_connections()
        self.channels = {i.name:i for i in self.configuration.imagingchannel_set.all()}

    def set_imaging_channel(self, imaging_channel_name='BF', blocking=True):
        def task(custody):
            custody.switch_from(None, to=self.camera)
            if self.cancel_pending_tasks:
                custody.switch_from(self.camera, to=None)
                logger.debug('Change imaging channel was cancelled.')
                return InterruptedTask()
            if imaging_channel_name == self.current_imaging_channel:
                custody.switch_from(self.camera, to=None)
                logger.debug('Imaging channel was already set.')
                return None
            assert imaging_channel_name in self.channels,\
                f'Unknown channel {imaging_channel_name}'
            self.set_led_intensity(self.channels[imaging_channel_name])
            self.set_fw(self.channels[imaging_channel_name])
            logger.debug('Will change imaging channel.')
            self.adjust_camera_exposure(self.channels[imaging_channel_name])
            logger.debug('Will calculate voltages...')
            if imaging_channel_name == 'BF' or 'BF' in imaging_channel_name:
                logger.debug('Calculating BF voltages...')
                voltages, digits = self.calculate_voltages_bf(
                    self.channels[imaging_channel_name])
            else:
                image_type = self.channels[imaging_channel_name].type.type
                if image_type == 'fluorescent':
                    logger.debug('Calculating fluorescent voltages...')
                    voltages, digits = self.calculate_voltages_fluorescent(
                        self.channels[imaging_channel_name])
                else:
                    raise UserWarning(f'Unkown image type {image_type}')
            logger.debug('Did calculate voltages')
            self.current_imaging_channel = imaging_channel_name
            custody.switch_from(self.camera, to=None)
            logger.debug('Did change imaging channel.')
            return (voltages, digits)
        th = ct.CustodyThread(target=task, first_resource=self.camera).start()
        self.task_queue.put(th)
        if blocking:
            th.get_result()
        return (th, None)

    def set_led_intensity(self, channel):
        led_channel  = json.loads(channel.settings).get('led', None)
        led_intensity = json.loads(channel.settings).get('led_intensity', 100)
        if led_channel is not None and led_channel.startswith('spectrax'):
            self.led.set_intensity(**{led_channel.replace('spectrax_', ''): led_intensity})

    def set_fw(self, channel):
        if self.fw is None:
            return 
        filter_name = json.loads(channel.settings).get('filter_name', "100%")
        fw_pos = self.additional_configuration['filter_wheel']['filters'].index(filter_name)
        logger.debug(f'Moving Filter Wheel to {fw_pos} for {filter_name}')
        self.fw.move(fw_pos, speed=5, block=True)
        time.sleep(1) ## add a delay because filter wheel was lying and/or was shaking the scope
        logger.debug('Did move Filter Wheel')

    def snap3(self, blocking=False, **kwargs):
        DEFAULT_IMAGE_SHAPE = (1, 2048, 2048)
        def task(custody):
            # Get access to the camera
            custody.switch_from(None, to=self.camera)
            if self.cancel_pending_tasks:
                custody.switch_from(self.camera, to=None)
                return InterruptedTask()
            logger.debug('Will start acqusition')
            logger.debug('Will allocate memory')   
            image_buffer = ct.SharedNDArray(DEFAULT_IMAGE_SHAPE, dtype='uint16')
            self.do.play_voltages(self.snap_digits, block=False)
            self.ao.play_voltages(self.snap_voltages, block=False)
            try:
                self.camera.record_to_memory(
                    1,
                    out=image_buffer, 
                    first_trigger_timeout_seconds=self.camera.first_trigger_timeout_seconds
                )
            except:
                raise AcquisitionError()
            logger.debug('Did wait for camera')
            logger.debug('Will start saving thread')
            if 'file_name' in kwargs:
                metadata = kwargs.get('metadata', {})
                metadata.update(timestamp=datetime.datetime.now().strftime('%Y%m%d.%Hh%Mm%Ss'))
                self.queue_save_tif(
                    kwargs.get('file_name'), 
                    image_buffer, 
                    metadata=metadata
                )
            logger.debug('Did start saving thread')
            logger.debug('Will display image')
            self.display.show_image(image_buffer)
            logger.debug('Did display image')
            custody.switch_from(self.camera, to=None)
            return image_buffer
        th = ct.CustodyThread(
            target=task,
            first_resource=self.camera
        ).start()
        self.task_queue.put(th)
        res = th.get_result() if blocking else None
        return (th, res)
    
    def display_buffer(self, buffer):
        def task(custody):
            custody.switch_from(None, to=self.camera)
            if self.cancel_pending_tasks:
                custody.switch_from(self.camera, to=None)
                return InterruptedTask()
            logger.debug('Will display image')
            self.display.show_image(buffer)
            logger.debug('Did display image')
            custody.switch_from(self.camera, to=None)
        th = ct.CustodyThread(
            target=task,
            first_resource=self.camera
        ).start()
        self.task_queue.put(th)
        return th
    
    def schedule_task(self, callable, args=(), kwargs=None, resource=None, blocking=False):
        if kwargs is None:
            kwargs = {}
        def task(custody):
            custody.switch_from(None, to=resource)
            if self.cancel_pending_tasks:
                custody.switch_from(resource, to=None)
                return InterruptedTask()
            res = callable(*args, **kwargs)
            custody.switch_from(resource, to=None)
            return res
        th = ct.CustodyThread(
            target=task,
            first_resource=resource
        ).start()
        self.task_queue.put(th)
        res = th.get_result() if blocking else None
        return (th, res)
        
    def calculate_voltages_bf(self, imaging_channel):
        settings = json.loads(imaging_channel.settings)
        tl_ttl_length_s = 1e-3
        jitter_time_s = 100e-6
        light_on_s = settings["light_on_s"]
        rolling_time_s = self.camera.rolling_time_microseconds * 1e-6
        exposure_time_s = self.camera.exposure_time_microseconds * 1e-6
        logger.debug('ExposureTime:%f'%exposure_time_s)
        logger.debug('RollingTime:%f'%rolling_time_s)
        logger.debug('LightOnTime:%f'%light_on_s)

        assert exposure_time_s > rolling_time_s, '%s, %s' %(
            exposure_time_s, rolling_time_s)
        assert light_on_s < (exposure_time_s - rolling_time_s), \
            'light_on_s%f < (exposure_time_s%f - rolling_time_s%f)' % (
                light_on_s, exposure_time_s, rolling_time_s)
        voltage_shape = (
            self.ao.s2p(jitter_time_s +
                       rolling_time_s +
                       exposure_time_s),
            self.do.num_channels)
        digits = np.zeros(voltage_shape, dtype=np.uint8)
        voltages = np.zeros((digits.shape[0], self.ao.num_channels))
        ## Trigger camera
        ## TODO clean this up
        camera_ttl_params = getattr(
            self.configuration, 'camera_ttl', "('do', 0)")[1:-1]
        camera_ttl_params = (camera_ttl_params.split(',')[0][1:-1],
                             int(camera_ttl_params.split(',')[1]))
        camera_array = digits if camera_ttl_params[0]=='do' else voltages
        camera_array[
            self.ao.s2p(jitter_time_s):self.ao.s2p(rolling_time_s+jitter_time_s),
            camera_ttl_params[1]] = 1
        ## Turn light on
        ## Trigger camera
        tl_ttl_params = getattr(self.configuration, 'tl_ttl', "('do', 1)")[1:-1]
        tl_ttl_params = (tl_ttl_params.split(',')[0][1:-1],
                         int(tl_ttl_params.split(',')[1]))
        tl_array = digits if tl_ttl_params[0]=='do' else voltages
        tl_array[
            self.ao.s2p(rolling_time_s+jitter_time_s):
            self.ao.s2p(rolling_time_s + jitter_time_s + tl_ttl_length_s),
                       tl_ttl_params[1]] = 1
        ## Turn light off
        tl_array[
            self.ao.s2p(rolling_time_s+jitter_time_s+light_on_s):
            self.ao.s2p(rolling_time_s + jitter_time_s + light_on_s +
                       tl_ttl_length_s), tl_ttl_params[1]] = 1
        self.snap_voltages = voltages
        self.snap_digits = digits
        return (voltages, digits)

    def calculate_voltages_fluorescent(self, imaging_channel):
        settings = json.loads(imaging_channel.settings)
        light_on_s = settings['light_on_s']
        led = settings['led']
        led_intensity = settings['led_intensity']
        jitter_time_s=100e-6
        rolling_time_s = self.camera.rolling_time_microseconds * 1e-6
        exposure_time_s = self.camera.exposure_time_microseconds * 1e-6
        logger.debug('ExposureTime:%f'%exposure_time_s)
        logger.debug('RollingTime:%f'%rolling_time_s)
        logger.debug('LightOnTime:%f'%light_on_s)

        assert exposure_time_s > rolling_time_s, f'{exposure_time_s}, {rolling_time_s}'
        assert light_on_s < (exposure_time_s - rolling_time_s), \
            'light_on_s%f < (exposure_time_s%f - rolling_time_s%f)' % (
                light_on_s, exposure_time_s, rolling_time_s)
        voltage_shape = (
            self.ao.s2p(jitter_time_s +
                       rolling_time_s +
                       exposure_time_s),
            self.do.num_channels)
        digits = np.zeros(voltage_shape, dtype=np.uint8)
        voltages = np.zeros((digits.shape[0], self.ao.num_channels))
        ## Trigger camera
        camera_ttl_params = getattr(
            self.configuration, 'camera_ttl', "('do', 0)")[1:-1]
        camera_ttl_params = (camera_ttl_params.split(',')[0][1:-1],
                             int(camera_ttl_params.split(',')[1]))
        camera_array = digits if camera_ttl_params[0]=='do' else voltages
        camera_array[
            self.ao.s2p(jitter_time_s):self.ao.s2p(rolling_time_s+jitter_time_s),
            camera_ttl_params[1]] = 1
        ## Turn the light on
        led_card, led_card_channel = self.additional_configuration['LEDs'][led]
        fluo_params = ( ### ao/do, _channel, _volts
            led_card,
            led_card_channel,
            self.led_intensity_to_volts(led_intensity)
            if not settings.get('led', '').startswith('spectrax_')
            else 5.0
        )
        fluo_array =  digits if fluo_params[0]=='do' else voltages
        fluo_array[
            self.ao.s2p(rolling_time_s+jitter_time_s):\
                self.ao.s2p(rolling_time_s+jitter_time_s+light_on_s),
            fluo_params[1]] = fluo_params[2]
        self.snap_digits = digits
        self.snap_voltages = voltages
        return (voltages, digits)

    def led_intensity_to_volts(self, intensity=100): #TODO create a simple hardware driver for the thorlabs led driver
        assert 0<=intensity<=100
        MAX_VOLTS = 5
        return intensity/100 * MAX_VOLTS

    def adjust_camera_exposure(self, imaging_channel):
        logger.debug('Will change camera exposure')
        settings = json.loads(imaging_channel.settings)
        light_on_s = settings["light_on_s"]
        rolling_time_s = self.camera.rolling_time_microseconds * 1e-6
        exposure_time_s = self.camera.exposure_time_microseconds * 1e-6
        required_exposure_time_s = rolling_time_s + light_on_s + 1e-3
        if (required_exposure_time_s > exposure_time_s) or abs(exposure_time_s-required_exposure_time_s) > 5e-3:
            # If required exposure is longer than currently set OR
            # much shorter (5ms) than set:
            logger.info(f'Warning! {imaging_channel.name} has a required exposure '
                           f'time of {required_exposure_time_s:.03f} seconds. Changing'
                           f' camera exposure from {exposure_time_s:.03f} to '
                           f'{required_exposure_time_s:.03f}.')
            logger.debug('Will call camera DLL')
            self.camera._set_exposure_time(required_exposure_time_s*1e6)
            # print('     using old method')
            # self.camera.apply_settings(exposure_us=required_exposure_time_s*1e6)
            logger.debug('Did call camera DLL')
            logger.info(f'Changed camera exposure time')
        logger.debug('Did change camera exposure')

    
    def queue_save_tif(self, path, data, metadata=None): 
        self.save_queue.put(
            ct.ResultThread(
                target=self.to_tif,
                args=(path, data),
                kwargs={'metadata': metadata}
            ).start()
        )


    def to_tif(self, path, data, metadata=None):
        if metadata is None:
            metadata = {}
        metadata.update(
            dict(
                intrument=self.name,
                pixel_size=self.pixel_size,
                magnfication=self.mag,
                camera_roation=self.camera_rotation
            )
        )
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            tifffile.imsave(
                path,
                data,
                metadata=metadata
            )
        except:
            raise FileSavingException(path=path, data=data, metadata=metadata)
        return path


    def _init_attribs(self):
        self.task_queue = queue.Queue()
        self.save_queue = queue.Queue()
        self.blocking_threads = queue.Queue()

        self.live_mode = False
        self.record_mode = False
        self.cancel_pending_tasks = False
        self.pixel_size = float(self.configuration.pixel_size)
        self.camera_rotation = int(self.configuration.camera_rotation)
        self.mag = int(self.configuration.mag)
        self.name = str(self.configuration.name)

        ## Find camera sensor size
        buffer_shape = getattr(
            self.configuration, 'idp_buffer_shape', "1, 2048, 2048")
        parsed_buffer_shape = tuple((int(i) for i in buffer_shape.split(',')))
        self.camera_sensor_shape = parsed_buffer_shape[-2:]

    def _finish_all_tasks(self, timeout=None, raise_exceptions=True, release_custody=False):
        if release_custody:
            self.scope.unblock_tasks()
        while not self.task_queue.empty():
            t0 = time.perf_counter()
            th = self.task_queue.get(timeout)
            try:
                logger.debug(f'Will try to finish task ({th.name})')
                res = th.get_result()
                t1 = time.perf_counter()
                logger.debug(f'    Finishing a task ({th.name}) took {t1-t0} second')
            except TimeoutError:
                raise
            except Exception as e:
                if hasattr(th, 'custody') and release_custody:
                    th.custody.release()
                elif hasattr(th, 'custody') and not release_custody:
                    logger.warning(
                        f'Warning {th.name} crashed could potentially have (or gain) '
                        f'blocking custody of {th.custody.target_resource}. '
                    )
                self.blocking_threads.put(th)
                if raise_exceptions:
                    raise e


    def finish_a_task(self, th_to_finish, timeout=None):
        tasks = []
        while not self.task_queue.empty():
            tasks.append(self.task_queue.get())
        for th in tasks:
            if th is not th_to_finish:
                self.task_queue.put(th)
        return th_to_finish.get_result(timeout=timeout)

    def _finish_saving(self):
        """ Check on saving status
        
        Returns: (
            [saving_thread_result, ...],
            <int> number of threads still saving,
            [exceptions_that_occured_in_save, ...]
        )

        """
        finished = []
        not_finished = []
        exceptions = []

        while not self.save_queue.empty():
            th_save = self.save_queue.get()
            if th_save.is_alive():
                not_finished.append(th_save)
            else:
                try:
                    finished.append(th_save.get_result())
                except Exception as e:
                    exceptions.append(e)
        for th in not_finished:
            self.save_queue.put(th)
        return (finished, len(not_finished), exceptions)
            

    def _init_hardware(self):
        self.task_queue.put(ct.ResultThread(target=self._init_ao_card).start())
        self.task_queue.put(ct.ResultThread(target=self._init_camera).start())
        self.task_queue.put(ct.ResultThread(target=self._init_display).start())
        self.task_queue.put(ct.ResultThread(target=self._init_hardware_autofocus).start())
        self.task_queue.put(ct.ResultThread(target=self._init_image_calculator).start()) # do image math outside of main process?
        self.task_queue.put(ct.ResultThread(target=self._init_environment_control).start()) # do image math outside of main process?

        self.task_queue.put(ct.ResultThread(target=self._init_fw).start())
        self.task_queue.put(ct.ResultThread(target=self._init_led).start())

        self._init_asi()
        self.task_queue.put(ct.ResultThread(target=self._init_stage).start())
        self.task_queue.put(ct.ResultThread(target=self._init_tl).start())

    def _init_stage(self):
        logger.print('Initializing Stage')
        if not hasattr(self, '_ms2000'):
            self._init_asi()
        self.stage = asi.XYZStage(ms2000_obj=self._ms2000, verbose=False)
        logger.print('Done Initializing Stage')

    def _init_tl(self):
        logger.print('Initializing Transmitted Light')
        if not hasattr(self, '_ms2000'):
            self._init_asi()
        self.tl = asi.TransmittedLight(ms2000_obj=self._ms2000, verbose=False)
        self.tl.set_state('off') #TODO this helps to sync the transmitted light state, we should add this in periodically but need to figure out where.
        self.tl.set_state('external')
        logger.print('Done Initializing Transmitted Light')

    def _init_asi(self,):
        logger.print('Initializing ASI Controller')
        asi_port = getattr(
            self.configuration, 'com_ports_asi', 'COM4')
        self._ms2000 = asi.MS2000(which_port=asi_port, verbose=False)
        logger.print('Done Initializing ASI Controller')

    def _init_ao_card(self,):
        logger.print('Initializing AO Card')
        ao_type = getattr(self.configuration, 'ao_card_type', '9263')
        ao_name = getattr(self.configuration, 'ao_card_name', 'cDAQ1Mod1')
        ao_rate = getattr(self.configuration, 'ao_card_rate', 2e4)
        ao_nchannels = getattr(self.configuration, 'ao_nchannels', 4)
        do_type = getattr(self.configuration, 'do_card_type', '9401')
        do_name = getattr(self.configuration, 'do_card_name', 'cDAQ1Mod2')
        do_rate = getattr(self.configuration, 'do_card_rate', 2e4)
        do_nchannels = getattr(self.configuration, 'do_nchannels', 2)
        do_clock = getattr(
            self.configuration, 'do_card_clock_name', '/cDAQ1/ao/SampleClock')

        self.do = ni.Analog_Out(
            num_channels=do_nchannels,
            rate=do_rate,
            daq_type=do_type,
            board_name=do_name,
            clock_name=do_clock,
            verbose=False)
        self.ao = ni.Analog_Out(
            num_channels=ao_nchannels,
            rate=ao_rate,
            daq_type=ao_type,
            board_name=ao_name,
            verbose=False)
        logger.print('Done Initializing AO Card')

    def _init_camera(self,):
        logger.print('Initializing Camera')
        self.camera = ct.ObjectInSubprocess(pco.Camera, verbose=False)
        self.camera.apply_settings(
            exposure_time_microseconds=getattr(
                self.configuration, 'idp_exposure_time_microsecond', 60*1e3),
            trigger='external_trigger'
            )
        self.camera.first_trigger_timeout_seconds = 1
        self.camera.preframes = 0
        self.camera._default_num_buffers = 1
        self.camera.arm()
        logger.print('Done Initializing Camera')

    def _init_environment_control(self):
        heater_configs = self.additional_configuration.get('heater')
        if heater_configs is not None:
            if heater_configs.get('type')=='oko':
                logger.print('Initializing Environment Control')
                self.heater =  oko.OkoTouch(
                    expected_number_of_modules=heater_configs.get(
                        'expected_number_of_modules', 1),
                    db_path = os.path.dirname(oko.__file__))
                self.heater.get_current_setpoint('TEMP')
                self.temp_last_acquired = datetime.datetime.now() - datetime.timedelta(minutes=60)
                self.get_temperature()
                logger.print('Done Initializing Environment Control')
        else:
            self.heater = None

    def _init_display(self,):
        logger.print('Initializing Display')
        if MOCKED_DISPLAY:
            self.display = ct.ObjectInSubprocess(display.MockedDisplay)
        else:
            self.display = napari_in_subprocess.display(display.Display)
        logger.print('Done Initializing Display')

    def _init_fw(self):
        """ Initialize the filter wheel. """
        fw_config = self.additional_configuration.get('filter_wheel')
        if fw_config is not None:
            if fw_config.get('type') == 'sutter':
                logger.print('Initializing Filter Wheel')
                self.fw = sutter.Controller(
                    which_port=fw_config.get('which_port', 'COM3'),
                    verbose=True)
                logger.print('Done Initializing Filter Wheel')
            else:
                raise UserWarning(f'Unknown filter wheel type {fw_config.get("type")}')
        else:
            self.fw = None

    def _init_led(self):
        """ Initialize the LED controller. """
        led_config = self.additional_configuration.get('led_driver')
        if led_config is not None:
            if led_config.get('type') == 'spectra_x':
                logger.print('Initializing LED Controller')
                self.led = lumencor.SpectraX(
                    which_port=led_config.get('which_port', 'COM3'),
                    verbose=True)
                self.led.set_intensity(
                    red=100, green=100, cyan=100, uv=100, blue=100, teal=100
                )
                logger.print('Done Initializing LED Controller')
            else:
                raise UserWarning(f'Unknown LED type {led_config.get("type")}')
        else:
            self.led = None

    def restart_display(self):
        logger.debug('Will restart display')
        self.display.close()
        self._init_display()
        logger.debug('Did restart display')

    def synchronize_camera_buffers(self, blocking=True):
        """ Synchonize the camera buffers with the code. """
        def task(custody):
            custody.switch_from(None, to=self.camera)
            logger.debug('Will sync camera buffers.')
            if self.cancel_pending_tasks:
                custody.switch_from(self.camera, to=None)
                logger.debug('Sync camera buffers was cancelled.')
                return InterruptedTask()
            self.camera.arm()
            logger.debug('Did sync camera buffers.')
            custody.switch_from(self.camera, to=None)
        th = ct.CustodyThread(target=task, first_resource=self.camera).start()
        self.task_queue.put(th)
        if blocking:
            th.get_result()
        return (th, None)
    
    def synchronize_tl_state(self, blocking=True):
        """ Synchonize the transmitted light state with the code."""
        def task(custody):
            custody.switch_from(None, to=self.camera)
            logger.debug('Will sync TL state.')
            if self.cancel_pending_tasks:
                custody.switch_from(self.camera, to=None)
                logger.debug('Sync TL state was cancelled.')
                return InterruptedTask()
            self.tl.set_state('off')
            self.tl.set_state('external')
            logger.debug('Did sync TL state.')
            custody.switch_from(self.camera, to=None)
        th = ct.CustodyThread(target=task, first_resource=self.camera).start()
        self.task_queue.put(th)
        if blocking:
            th.get_result()
        return (th, None)

    def _init_hardware_autofocus(self,):
        hw_autofocus_config = self.additional_configuration.get('hw_autofocus')
        if hw_autofocus_config is not None:
            if hw_autofocus_config.get('type') == 'purefocus850':
                logger.print('Initializing Hardware Autofocus')
                port = hw_autofocus_config.get('which_port')
                self.hw_autofocus = prior.PureFocus850(port, verbose=False)
                piezo_range = hw_autofocus_config.get('piezo_range', 400)
                self.hw_autofocus.set_piezo_range_um(piezo_range)
                logger.print('Done Initializing Hardware Autofocus')
        else:
            self.hw_autofocus = None

    def _init_image_calculator(self,):
        logger.debug('Will initialize image calculator subprocesses')
        self.focus_index_finder = ct.ObjectInSubprocess(stack_utils.FocusFinder, verbose=False)
        self.swaf_focus_index_finder = ct.ObjectInSubprocess(stack_utils.FocusFinder, verbose=False)
        logger.debug('Did initialize image calculator subprocesses')

    def autofocus(self, *args, kind=None, blocking=False, **kwargs):
        assert kind in ['hardware', 'software', None]
        def task(custody):
            custody.switch_from(None, to=self.camera)
            if self.cancel_pending_tasks:
                custody.switch_from(self.camera, to=None)
                return InterruptedTask()
            logger.debug('Will start autofocus')
            if kind is None and self.hw_autofocus is not None:
                af = self._hardware_autofocus(*args, **kwargs)
            elif kind is None and self.hw_autofocus is None:
                af = self._software_autofocus(*args, **kwargs)
            elif kind == 'hardware':
                af = self._hardware_autofocus(*args, **kwargs)
            elif kind == 'software':
                af = self._software_autofocus(*args, **kwargs)
            logger.debug('Did complete autofocus')
            custody.switch_from(self.camera, to=None)
            custody.af = af
            return af 
        th = ct.CustodyThread(
            target=task,
            first_resource=self.camera
        ).start()
        self.task_queue.put(th)
        if blocking:
            th.get_result()
        return (th, getattr(th.custody, 'af', None))
        
    def _hardware_autofocus(self, n_attempts=5):
        logger.debug('Will start hardware autofocus')
        self.hw_autofocus.set_servo_enable(True)
        ## Check if focused
        for i in range(n_attempts):
            if self.hw_autofocus.get_focus_flag():
                logger.debug(f'Did complete hardware autofocus after {i+1} polls')
                return 1
            else:
                time.sleep(0.5)
        logger.debug(f'Was unable to complete autofuocus after {i+1} polls')
        raise UnableToFocus('Unable to focus the hardware autofocus system!')

    def _software_autofocus(self, stack_width=10, num_steps=11):
        logger.debug('Will start software autofocus')
        z_positions = np.linspace(-stack_width/2, stack_width/2, num_steps)
        if self.hw_autofocus is not None:
            z_stack_moves = self.hw_autofocus.stack_generator(z_positions)
        else:
            z_stack_moves = self.stage.stack_generator(z_positions)
        img_stack = ct.SharedNDArray((len(z_positions), *self.camera_sensor_shape), dtype='uint16')
        img_stack.fill(0)
        self.display.show_image(img_stack)
        self.display.set_displayed_index(0, 0)
        for img_idx, img_slice in enumerate(img_stack):
            next(z_stack_moves)
            th = ct.ResultThread(
                target=self.camera.record_to_memory, 
                args=(1,), # num images
                kwargs=dict(
                    out=img_slice[None, :, :], 
                    first_trigger_timeout_seconds=self.camera.first_trigger_timeout_seconds
                )
            ).start()
            self.do.play_voltages(self.snap_digits, block=False)
            self.ao.play_voltages(self.snap_voltages, block=True)
            th.get_result()
            self.display.update_image_slice(img_slice, slice(img_idx, img_idx+1))
            self.display.set_displayed_index(0, img_idx)
        next(z_stack_moves) ## recenter
        self.display.show_image(img_stack)
        focus_idx = self.swaf_focus_index_finder.find_best_focus(img_stack)
        self.display.set_displayed_index(0, focus_idx)
        focus_um_rel = z_positions[focus_idx]
        if self.hw_autofocus is not None:
            self.hw_autofocus.move_relative(focus_um_rel)
        else:
            self.stage.move(z_um=self.stage.get_position()['z']+focus_um_rel)
        logger.debug('Did complete software autofocus')

    def unblock_tasks(self):
        while not self.blocking_threads.empty():
            th = self.blocking_threads.get()
            th.custody.release()

    def close(self):
        logger.print('Shutting down')
        self._finish_all_tasks()
        self._ms2000.close()
        self.camera.close()
        self.ao.close()
        self.do.close()
        if hasattr(self, 'led') and self.led is not None:
            self.led.close()
        if hasattr(self, 'fw') and self.fw is not None:
            self.fw.close()
        self.display.close()
        if hasattr(self, 'heater') and self.heater is not None:
            self.heater.close()
        if hasattr(self, 'hw_autofocus') and self.hw_autofocus is not None:
            self.hw_autofocus.close()
        logger.print('Did shut down')

    def start_live(self):
        logger.print('Start live mode...')
        self.live_mode = True
        self.live_thread = ct.ResultThread(
            target=self._continue_live_mode
        ).start()

    def stop_live(self):
        self.live_mode = False
        if hasattr(self, 'live_thread'):
            # Wait for the live loop to finish its in-flight snap and exit. A 1s
            # cap here (the old value) returns while the live thread may still be
            # mid record_to_memory: it keeps camera custody, so a timelapse
            # started right after (act_start_run calls stop_live first) becomes a
            # SECOND camera user, desyncing the camera subprocess pipe and hanging
            # acquisition. A snap is ms-fast once the (mocked) camera is warm, so a
            # generous cap is effectively never hit; if it is, log rather than
            # leave a dangling camera task silently.
            try:
                self.live_thread.get_result(timeout=60)
            except TimeoutError:
                logger.warning('Live-mode thread did not stop within 60s.')

    def _continue_live_mode(self):
        snap_thread = None
        while True:
            if snap_thread is not None:
                self.finish_a_task(snap_thread)
            if not self.live_mode:
                return
            snap_thread, _ = self.snap3()

    def start_record(self, directory):
        logger.print('Start record mode...')
        self.record_mode = True
        os.makedirs(directory, exist_ok=True)
        self.record_thread = ct.ResultThread(
            target=self._continue_record_mode,
            kwargs=dict(directory=directory)
        ).start()

    def stop_record(self):
        self.record_mode = False
        if hasattr(self, 'record_thread'):
            # See stop_live: a 1s cap can return while the record loop is still
            # mid-snap, leaving a second camera user that desyncs the camera
            # subprocess. Wait for the loop to finish its in-flight snap and exit.
            try:
                self.record_thread.get_result(timeout=60)
            except TimeoutError:
                logger.warning('Record-mode thread did not stop within 60s.')

    def _continue_record_mode(self, directory):
        snap_thread = None
        while True:
            if snap_thread is not None:
                self.finish_a_task(snap_thread)
                while not self.save_queue.empty():
                    self._finish_saving()
            if not self.record_mode:
                return
            ts = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
            img_path = os.path.join(directory, f'{ts}.tif')
            snap_thread, _ = self.snap3(file_name=img_path)


    def move_stage(self, x=None, y=None, z=None, blocking=True, block_on_thread=False):
        def task(custody):
            custody.switch_from(None, to=self.camera)
            if self.cancel_pending_tasks:
                custody.switch_from(self.camera, to=None)
                return InterruptedTask()
            logger.debug(f'Will move stage to x={x},y={y},z={z}')
            self.stage.move(x_um=x, y_um=y, z_um=z, blocking=blocking)
            custody.switch_from(self.camera, to=None)
            logger.debug('Did move stage')
            return dict(x=x, y=y, z=z)
        th = ct.CustodyThread(
            target=task,
            first_resource=self.camera
        ).start()
        self.task_queue.put(th)
        if block_on_thread:
            th.get_result()
        return (th, None)


    def get_stage_position(self, blocking=True):
        def task(custody):
            custody.switch_from(None, to=self.camera)
            if self.cancel_pending_tasks:
                custody.switch_from(self.camera, to=None)
                return InterruptedTask()
            logger.debug('Will get stage position')
            loc = self.stage.get_position()
            logger.debug('Did get stage position')
            custody.switch_from(self.camera, to=None)
            return loc
        th = ct.CustodyThread(
            target=task,
            first_resource=self.camera
        ).start()
        self.task_queue.put(th)
        if blocking:
            return th.get_result()
        else:
            return th
        
    def create_z_stack(self, z_positions, kind=None):
        assert kind in ['z-drive', 'piezo', None]
        def task(custody):
            custody.switch_from(None, to=self.camera)
            if self.cancel_pending_tasks:
                custody.switch_from(self.camera, to=None)
                return InterruptedTask()
            logger.debug('Will create z-stack')
            if kind is None and self.hw_autofocus is not None:
                self._z_stack = self.hw_autofocus.stack_generator(z_positions)
            elif kind is None and self.hw_autofocus is None:
                self._z_stack = self.stage.stack_generator(z_positions)
            elif kind == 'hardware':
                self._z_stack = self.hw_autofocus.stack_generator(z_positions)
            elif kind == 'software':
                self._z_stack = self.stage.stack_generator(z_positions)
            logger.debug('Did create z-stack')
            custody.switch_from(self.camera, to=None)
        th = ct.CustodyThread(
            target=task,
            first_resource=self.camera
        ).start()
        self.task_queue.put(th)

    def move_to_next_z_slice(self):
        def task(custody):
            custody.switch_from(None, to=self.camera)
            if self.cancel_pending_tasks:
                custody.switch_from(self.camera, to=None)
                return InterruptedTask()
            logger.debug('Will move to next z-slice')
            next(self._z_stack)
            logger.debug('Did move to next z-slice')
            custody.switch_from(self.camera, to=None)
        th = ct.CustodyThread(
            target=task,
            first_resource=self.camera
        ).start()
        self.task_queue.put(th)
        return th

    def plot_voltages(self, volts=None, digits=None):
        import matplotlib.pyplot as plt
        if volts is None:
            volts = self.snap_voltages
        if digits is None:
            digits = self.snap_digits

        fig, axes = plt.subplots(figsize=(6, 3), dpi=250, nrows=2)
        vax, dax = axes.ravel() 

        for idx in range(volts.shape[1]):
            vax.plot(volts[:, idx]+(idx*11), label=f'ao{idx}')
        for idx in range(digits.shape[1]):
            dax.plot(digits[:, idx]+(idx*1.1), label=f'do{idx}')
            
        dax.legend(fontsize='x-small')
        vax.legend(fontsize='x-small')

        vax.set_yticks(
            [c*11 for c in range(volts.shape[1])],
            ['' for c in range(volts.shape[1])]
        )
        dax.set_yticks(
            [c*1.1 for c in range(digits.shape[1])],
            ['' for c in range(digits.shape[1])]
        )
        vax.set_ylim(-5, volts.shape[1]*11)
        dax.set_ylim(-1, digits.shape[1]*1.1)

        vax.grid('on')
        dax.grid('on')

        vax.set_xticks(
            [p for p in vax.get_xticks()[1:-1]],
            ['' for p in vax.get_xticks()[1:-1]]
        )
        dax.set_xticks(
            [p for p in dax.get_xticks()[1:-1]],
            [self.do.p2s(p) for p in dax.get_xticks()[1:-1]]
        )
        dax.set_xlabel('Seconds')
        plt.tight_layout()
        plt.show()

##
## Custom Exceptions
## 

class AcquisitionError(Exception):
    def __init__(self, value=''):
        self.value = value
    def __str__(self):
        return repr(self.value)
    
class UnableToFocus(Exception):
    def __init__(self, value=''):
        self.value = value
    def __str__(self):
        return repr(self.value)
    
class FileSavingException(Exception):
    def __init__(self, path=None, data=None, metadata=None):
        self.data = data
        self.path = path
        self.metadata = metadata

class InterruptedTask:
    '''What a scope task should return if it was cancelled.'''
    pass

##
## Utils
## 
def get_scope_config_from_database(scope_name):
    if ylm is None:
        raise IOError('Was never able to initialize the databse...')
    config = ylm.db.models.Scope.objects.get(name=scope_name)
    return config

##
## For testing
##

class FastDisplay:
    def show_image(self, *args, **kwargs):
        pass

    def update_image_slice(self, *args, **kwargs):
        pass
        
    def reset_contrast(self, *args, **kwargs):
        pass

    def set_displayed_index(self, *args, **kwargs):
        pass

    def close(self, *args, **kwargs):
        pass

class FastScope(LifespanMachineMicroscope):
    def _init_display(self):
        self.display = ct.ObjectInSubprocess(FastDisplay)

class Config:
    pixel_size = 6.45/40
    mag = 40
    # The mocked camera renders the device DXF directly in stage-axis orientation
    # (mocked_dxf_scene, MOCK_YLM_CAMERA_ROTATION=0), and the mock reference image
    # is itself such a render. Channel-marker registration rotates the reference
    # by camera_rotation//90, so this must be 0 to compare like-with-like;
    # otherwise every marker refinement gets a spurious ~90-degree-mismatch shift.
    camera_rotation = 0
    name = 'TestConfig'

class MockedImageType:
    def __init__(self, type):
        self.type = type

class MockedImagingChannelSet:
    def __init__(self, channels):
        self.channels = channels
    def all(self):
        return self.channels
    
class MockedImagingChannel:
    def __init__(self, name, type, settings):
        self.name = name
        self.type = MockedImageType(type)
        self.settings = settings

mocked_config = Config()

mocked_config.imagingchannel_set = MockedImagingChannelSet(
    [
        MockedImagingChannel(
            'BF', 'BF', json.dumps({'light_on_s': 0.005})
        ),
        MockedImagingChannel(
            'mNeon', 
            'fluorescent', 
            json.dumps(
                {
                    'light_on_s': 0.100,
                    'led': '488',
                    'led_intensity': 100
                }
            )
        )
    ]
)
mocked_config.additional_configuration = json.dumps(
    {
        'LEDs':{
            '488': ('ao', 1)
        }
    }
)

if __name__ == '__main__':
    ylm.db.connect()
    config = get_scope_config_from_database(scope_name = 'YLM3-Blue')
    ## manipulating config
    additional_config = json.loads(config.additional_configuration)
    additional_config['filter_wheel'] = {
        'type': 'sutter', 
        'which_port':'COM2',
        'filters': [
            'block', #0 
            '100%', #1
            'pol', #2
            'block', #3
            'block', #4
            'FF01-440/521/607/730', #5
            '705/72', #6
            '605/52', #7
            '525/50', #8
            '460/50', #9
        ]
    }
    additional_config['led_driver'] = {
        'type': 'spectra_x',
        'which_port': 'COM6'
    }
    additional_config['LEDs']

    config.additional_configuration = json.dumps(additional_config, indent=2)
    print(
        config.additional_configuration
    )
    scope =  LifespanMachineMicroscope(config)
    print(scope.additional_configuration)
    scope.set_imaging_channel('BF')

    print('Scope succesfully opened')
    input('Hit Enter to Close scope...')
    scope.set_imaging_channel('gfp_200')
    input('snap')
    scope.snap3()
    input('Hit Enter to Close scope...')
    scope.close()


    ## Check voltages
    # import matplotlib.pyplot as plt
    # plt.plot(scope.snap_digits)
    # plt.plot(scope.snap_voltages)
    # plt.show()
    # DEFAULT_IMAGE_SHAPE = (1, 2048, 2048)
    # image_buffer = ct.SharedNDArray(DEFAULT_IMAGE_SHAPE, dtype='uint16')
    # image_buffer.fill(0)
    # scope.display.show_image(image_buffer)
    # t1 = time.perf_counter()
    # for i in range(10):
    #     input('Enter to take next image')
    #     image = scope.snap(file_name=f"{i}.tif")
    #     scope.display.show_image(image)
    # scope._finish_saving()
    # t2 = time.perf_counter()
    # print(f'Snap time:{t2-t1}')

    # t1 = time.perf_counter()
    # for i in range(10):
    #     image = scope.snap2()
    # scope._finish_all_tasks()
    # t2 = time.perf_counter()
    # print(f'Snap2, 10 exposures took:{t2-t1}')

    # t1 = time.perf_counter()
    # for i in range(10):
    #     image = scope.snap3()
    # scope._finish_all_tasks()
    # t2 = time.perf_counter()
    # print(f'Snap3, 10 exposures took:{t2-t1}')
    # while True:
    #     try:
    #         img = scope.snap()
    #         scope.display.show_image(img)
    #         print('Did snap')
    # #     except KeyboardInterrupt:
    # #         break
    # # print('hwafc', scope.hw_autofocus)
    # # print(scope.additional_configuration)
    # # input('Enter to autofocus')
    # # scope._software_autofocus()
    # # input('Enter to hardware autofocus')
    # # scope._hardware_autofocus()
    # # input('Hit enter to close scope')

    # # t1 = time.perf_counter()
    # # for i in range(10):
    # #     image = scope.snap2()
    # # scope._finish_all_tasks()
    # # t2 = time.perf_counter()
    # # print(f'Snap2, 10 exposures took:{t2-t1}')
    # scope.set_imaging_channel('mNeon')
    # scope.snap2()
    # scope._finish_all_tasks()
    # scope.set_imaging_channel('BF')
    # scope.snap2()
    # scope._finish_all_tasks()
    # input('Enter to start live mode...')
    # scope.start_live()
    # input('Enter to change channel')
    # scope.set_imaging_channel('mNeon')

    # input('Enter to change channel')
    # scope.set_imaging_channel('BF')

    # input('Enter to change channel')
    # scope.set_imaging_channel('mCherry')

    # input('Enter to change channel')
    # scope.set_imaging_channel('BF')


    # input('Enter to stop live mode...')
    # scope.stop_live()
    # input('Enter to close scope')
