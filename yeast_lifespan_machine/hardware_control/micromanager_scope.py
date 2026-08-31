import json
import multiprocessing as mp
import os
import queue as Q
import sys
import time
import warnings

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude

import yeast_lifespan_machine.utils.np_tif
from yeast_lifespan_machine.utils import np_tif
from yeast_lifespan_machine.acquisition import image_data_pipeline
from yeast_lifespan_machine.acquisition.image_data_pipeline import info
from yeast_lifespan_machine.acquisition.idp_sanity_checker import DataPipelineSanityCheck
from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()

try:
    from yeast_lifespan_machine.hardware_control import pco
except:
    warnings.warn(
        'Unable to import something. Are these files available in PYTHONPATH'
        '? \n Are you on a mac and just trying to run the dummy?')

class UnableToFocus(Exception):
    ''' Do something for interesting here'''
    def __init__(self,*args,**kwargs):
        Exception.__init__(self,*args,**kwargs)

class ConfigError(Exception):
    def __init__(self,*args,**kwargs):
        Exception.__init__(self,*args,**kwargs)

# default_configuration = {
#     'idp_params':{'num_buffers':1,
#                   'buffer_shape':(1, 2048, 2060),
#                   # 'camera_child_process':'dummy',
#                   'camera_child_process':'pco_camera_child_process',
#                   'exposure_time_microseconds':40*1e3,
#                   'display_flip_lr':True},
#     'is_mmanager':True,
#     'tl_ttl':('do', 1),
#     'camera_ttl':('do', 1),
#     'verbose':False,
#     'pixel_size':.3225,
#     'mag':20,
#     'name':'TestConfiguration',
#     'logging_path':'logs'}

class DefaultScopeConfiguration:
    name = 'DefaultConfig'
    # com_ports_asi = 'COM4'
    idp_num_buffers = 50
    idp_buffer_shape = '1, 2048, 2060'
    idp_camera_child_process = 'pco_camera_child_process'
    idp_exposure_time_microsecond = 200*1e3
    idp_display_flip_lr = False
    idp_display_flip_ud = True
    # ao_card_name = 'cDAQ1Mod1'
    # ao_card_type = '9263'
    # ao_card_rate = 2e4
    # do_card_name = 'cDAQ1Mod2'
    # do_card_type = '9401'
    # do_card_rate = 2e4
    # do_card_clock_name = '/cDAQ1/ao/SampleClock'
    # tl_ttl ="('do', 1)"
    # camera_ttl = "('do', 0)"
    verbose = True
    pixel_size = 0.16125
    mag = 40
    camera_rotation = 0
    y_mirrored = 1 # -1 if mirrored
    logging_path = r'E:\MMLogs'
    type = 'micro-manager'
    local_storage_path = r'E:\Data'
    network_storage_mount_point = r'Y:'
    path_to_micromanager_config = r'D:\MicroscopeControl\MM_Configurations\DMi8Leica_Dev4_noCamera_noPecon.cfg'

class DummyScopeConfiguration:
    name = 'Dummy'
    # com_ports_asi = 'COM4'
    idp_num_buffers = 5
    idp_buffer_shape = '1, 2048, 2060'
    idp_camera_child_process = 'dummy'
    idp_exposure_time_microsecond = 40*1e3
    idp_display_flip_lr = True
    # ao_card_name = 'cDAQ1Mod1'
    # ao_card_type = '9263'
    # ao_card_rate = 2e4
    # do_card_name = 'cDAQ1Mod2'
    # do_card_type = '9401'
    # do_card_rate = 2e4
    # do_card_clock_name = '/cDAQ1/ao/SampleClock'
    # tl_ttl ="('do', 1)"
    # camera_ttl = "('do', 0)"
    verbose = True
    pixel_size = 0.16125
    mag = 40
    logging_path = r'/path/to/ylm_tests/MMLogs'
    type = 'micro-manager'
    local_storage_path = r'D:\Data'
    camera_rotation = 90
    network_storage_mount_point = r'/path/to/ylm_tests/Data'
    path_to_micromanager_config = r'/path/to/mmanager/ImageJ/MMConfig_demo.cfg'


class AcquisitionError(Exception):
    def __init__(self, value):
        self.value = value
    def __str__(self):
        return repr(self.value)

class LifespanMachineMicroscope(object):
    def __init__(self, configuration=DefaultScopeConfiguration()):
        '''Configuration is a class (default defined above)'''

        self.type = 'micromanager_ylm'
        self.configuration = configuration
        additional_config_params = json.loads(
            getattr(self.configuration, 'additional_configuration', '{}'))
        mmdir = additional_config_params.get(
            'micromanager_directory',
            r'C:\Program Files\Micro-Manager-2.0beta (20160818Build)')
        sys.path.append(mmdir)
        import MMCorePy
        global MMCorePy
        self.mmc = MMCorePy.CMMCore()
        self.is_dummy = False # switch is this is a dummy scope, default real
        ## Initialize IDP
        self.verbose = getattr(self.configuration,'verbose', False)
        self.name = getattr(self.configuration,'name', 'Unnamed')
        self.type = getattr(self.configuration,'type', 'micro-manager')
        self.afc_offset = None
        self.logging_path = getattr(self.configuration,'log_path', r'D:\MMLogs')
        if not os.path.exists(self.logging_path):
            os.mkdir(self.logging_path)
        camera_child_process = getattr(
            self.configuration, 'idp_camera_child_process', 'dummy')
        if camera_child_process == 'pco_camera_child_process':
            camera_child_process = pco.pco_camera_child_process
        elif camera_child_process == 'dummy':
            camera_child_process = \
                image_data_pipeline.dummy_camera_child_process
            self.is_dummy = True
        buffer_shape = getattr(
            self.configuration, 'idp_buffer_shape', "1, 2048, 2048")
        parsed_buffer_shape = tuple((int(i) for i in buffer_shape.split(',')))
        self.idp = image_data_pipeline.Image_Data_Pipeline(
            num_buffers=getattr(self.configuration, 'idp_num_buffers', 1),
            buffer_shape=parsed_buffer_shape,
            camera_child_process=camera_child_process)
        self.idp.apply_camera_settings(
            exposure_time_microseconds=getattr(
                self.configuration, 'idp_exposure_time_microsecond', 60*1e3),
            trigger='external_trigger',
            preframes=0)

        self.idp.camera.commands.send(
            ('set_first_trigger_timeout_seconds',
             {'first_trigger_timeout_seconds': 1}))
        self.idp.camera.commands.recv()
        # Custom IDP processes and rewiring queues
        self.idp.sanity_checker = DataPipelineSanityCheck(
            data_buffers=self.idp.data_buffers,
            buffer_shape=self.idp.buffer_shape,
            input_queue=self.idp.file_saving.output_queue)
        self.idp._children.append(self.idp.sanity_checker.child)
        self.idp.display.commands.send(
            ('set_orientation',
             {'flip_lr': getattr(self.configuration,
                                 'idp_display_flip_lr', False),
              'flip_ud': getattr(self.configuration,
                                  'idp_display_flip_ud', False)}))
        self.idp.display.commands.recv()
        self.idp.final_output_queue = self.idp.sanity_checker.output_queue

        ## IDP settings
        self.stage = self ## hack to give the same api as other
        self.mag = getattr(self.configuration, 'mag', 20)
        self.pixel_size = getattr(self.configuration, 'pixel_size', .3225)
        self.camera_rotation = getattr(self.configuration,'camera_rotation', 0)
        self.micromanager_config = additional_config_params.get(
            'micromanager_config')

        with open('_micromanager_config.cfg', 'w') as cfg:
            cfg.write(self.micromanager_config)
        self.serial_command_definitions = additional_config_params.get(
            'serial_commands')
        self.default_bf_group = additional_config_params.get(
            'default_bf_group', ('ImagingChannel', 'DIC'))
        self.channel_group_name = additional_config_params.get(
            'channel_group_name', 'ImagingChannel'
        )
        DEFAULT_SYNCED_DEVICES = [
            'IL-Turret', 'DIC Turret', 'TL-Shutter', 'IL-Shutter',
            'Transmitted Light']
        synced_devices = additional_config_params.get(
            'synced_devices', DEFAULT_SYNCED_DEVICES)
        self.connect(path_to_config='_micromanager_config.cfg',
                     synchro_devices=synced_devices)
        return None

    def synchronize_camera_buffers(self):
        '''
        Make sure buffers/triggers are synchronized between camera and code.

        Sometimes a camera's buffers can become out of sync with the number
        of permission slips and triggers that were thought to be sent. This can
        be resolved by arming/disarming the camera, a side effect of applying
        any setting.
        '''
        self.idp.apply_camera_settings() ## Reapply current settings.


    def snap(self, image_name=None, return_image=False):
        '''Snap an image'''
        ## Load permission slips, wait if none are available.
        if len(self.idp.idle_data_buffers) == 0:
            while self.idp.collect_permission_slips() == 0:
                time.sleep(0.001)
        ## Wait for things to settle
        self.wait_for_devices()
        buffer_used = self.idp.idle_data_buffers[0]
        self.mmc.logMessage('Will trigger camera...')
        if not self.is_dummy:
            self.idp.camera.commands.send(('force_trigger', {}))
            self.idp.camera.commands.recv()
        self.mmc.logMessage('Did trigger camera.')
        if image_name is not None:
            self.idp.load_permission_slips(
                num_slips=1,
                file_saving_info=[{'filename': image_name}])
        else:
            self.idp.load_permission_slips(num_slips=1)
        while not self.idp.camera.input_queue.empty():
            time.sleep(0.001)
        self.mmc.logMessage('Camera took permission_slip.')
        ## Block until image is taken
        if not self.is_dummy:
            time.sleep(self.idp.camera.get_setting('exposure_time_microseconds')/1e6)
        self.mmc.logMessage('Camera should have completed exposure.')
        if return_image:
            while True:
                try:
                    permission_slip = self.idp.final_output_queue.get_nowait()
                except Q.Empty:
                    time.sleep(0.001)
                    continue
                if permission_slip['which_buffer'] == buffer_used:
                    break
                else: ## not your permission_slip, put back with idle buffers
                    self.idp.idle_data_buffers.append(
                        permission_slip['which_buffer'])
                    info("Buffer %i idle"%(self.idp.idle_data_buffers[-1]))
            with self.idp.data_buffers[buffer_used].get_lock():
                a = np.frombuffer(
                    self.idp.data_buffers[buffer_used].get_obj(),
                    dtype=np.uint16)[:self.idp.buffer_size].reshape(
                        self.idp.buffer_shape)
                img = a.copy()
            sanity_check = permission_slip['sanity_check']
            self.idp.idle_data_buffers.append(permission_slip['which_buffer'])
            info("Buffer %i idle"%(self.idp.idle_data_buffers[-1]))
            if not sanity_check:
                raise AcquisitionError(
                    'Buffer %d failed sanity checker.' % buffer_used)
            self.mmc.logMessage('Did acquire image.')
            return img
        else:
            self.mmc.logMessage('Did acquire image.')
            return buffer_used

    def _set_synchs(self,synchro_devices=[]):
        self.synchro_devices=synchro_devices
        if self.synchro_devices:
            for device in self.synchro_devices:
                try:
                    self.mmc.assignImageSynchro(device)
                except:
                    pass

    def _enable_mm_logging(self, log_file_name=None, log_file_path=None):
        if log_file_path is None:
            log_file_path = self.logging_path
        if log_file_name is None:
            log_file_name = time.ctime().replace(":","").replace(" ","")+".log"
        log_file_full_path = os.path.normpath(os.path.join(
            log_file_path, log_file_name))
        self.mmc.setPrimaryLogFile(log_file_full_path)
        self.mmc.enableDebugLog(True)

    def connect(self,
                path_to_config="",
                path_to_micromanager="",
                connection_attempts=5,
                synchro_devices=[]):
        """
        This connects to a microscope.
        args:
            -path_to_config
            -path_to_micromanager : absolute path to find MMCorePy
            -synchro_devices: [list of device labels to be synched with acquisition
        returns:
            -None
        """
        self.verbose=True
        self.logging=True
        for i in range(connection_attempts):
            logger.print("Attempting to connect...")
            if path_to_config: ## use the new config that was provided
                self.path_to_config = path_to_config
                if self.verbose==True:
                    logger.print("Path to config set to: %s" % path_to_config)
            self.synchro_devices=synchro_devices
            self.mmc.loadSystemConfiguration(self.path_to_config)
            logger.print('   ...was able to load configuration')
            if self.verbose==True:
                logger.print(
                    "   ...Loaded Configuration: %s" % self.path_to_config)
            if self.logging:
                logger.print("   ...Enabling logging")
                self._enable_mm_logging()
            ## Add synchonized devices
            logger.print("    ...Setting syncrhonized devices")
            self._set_synchs(synchro_devices)
            logger.print("    ...Setting timeout")
            self.mmc.setProperty("Core","TimeoutMs",5000)
            logger.print("    Success!")
            logger.print("    ...Applying Startup Group/Preset")
            try:
                self.set_group('System', 'Startup')
                logger.print("    Success!")
            except:
                logger.print('    Failed!')
            return 0

    def wait_for_devices(self, n_attempts=3):
        for i in range(n_attempts):
            try:
                return self._wait_for_devices()
            except:
                if i+1 == n_attempts:
                    raise
                else:
                    continue


    def _wait_for_devices(self, i=0):
        self.mmc.logMessage(f'Will wait for devices -- attempt: {i}')
        devices_to_wait_for = list(self.synchro_devices)
        devices_to_wait_for.append(self.mmc.getXYStageDevice())
        devices_to_wait_for.append(self.mmc.getAutoFocusDevice())
        devices_to_wait_for.append(self.mmc.getFocusDevice())
        while devices_to_wait_for:
            to_check = devices_to_wait_for.pop(0)
            if self.mmc.deviceBusy(to_check):
                devices_to_wait_for.append(to_check)
                self.mmc.logMessage('Device -%s- is still busy' % to_check)
                try:
                    self.mmc.waitForDevice(to_check)
                except Exception as e:
                    self.mmc.logMessage('Timed out waiting for device (%s)' % to_check)
                    time.sleep(.001)
                    raise
            else:
                self.mmc.logMessage('Device -%s- is no longer busy' % to_check)

    def _finish_moving(self, devices=['AFC', 'XY', 'Z']):
        devices_to_wait_for = []
        if 'XY' in devices:
            devices_to_wait_for.append(self.mmc.getXYStageDevice())
        if 'Z' in devices:
            devices_to_wait_for.append(self.mmc.getFocusDevice())
        if 'AFC' in devices:
            devices_to_wait_for.append(self.mmc.getAutoFocusDevice())
        while devices_to_wait_for:
            to_check = devices_to_wait_for.pop(0)
            if self.mmc.deviceBusy(to_check):
                try:
                    self.mmc.waitForDevice(to_check)
                except:
                    devices_to_wait_for.append(to_check)
                    self.mmc.logMessage(
                        'Timed out waiting for device (%s)' % to_check
                    )
                    time.sleep(0.001)



    def autofocus(self, focus_range_um=100, nsteps=51, iterations=1, crop=None,
              dec_factor=1, debug=False, crop_mags=True, n_attempts=3,
              debug_path='auto_focus', blocking=True):
        if self.afc_offset is None:
            self.afc_offset = self.stage.get_position()['afc']
        af_generator = self._autofocus_generator(n_attempts=n_attempts)
        if blocking:
            for i in af_generator:
                pass
            return None
        else:
            return af_generator

    def _autofocus_generator(self, n_attempts):
        yield .5
        for i in range(n_attempts):
            try:
                self._move_to_offset(offset = self.afc_offset)
                return None
            except UnableToFocus: #TODO catcher specific exception
                if i > 1:
                    ## Toggle afc on and off
                    self._afc_on()
                    self._afc_off()
                yield .5
            except GeneratorExit:
                return None
        self.mmc.logMessage('Unable to lock AFC after %d attempts' % n_attempts)
        self.mmc.logMessage('Will raise UnableToFocus error')
        raise UnableToFocus('Unable to focus after %d attempts' % n_attempts)

    def _set_afc_offset(self, afc_value=None):
        if afc_value is None:
            self.afc_offset = self.stage.get_position()['afc']
        else:
            self.afc_offset = afc_value
        return None

    def close(self):
        self.idp.close()
        self.disconnect()
        return None

    def _afc_on(self):
        autofocus_device = self.mmc.getAutoFocusDevice()
        self.mmc.waitForDevice(autofocus_device)
        self.mmc.logMessage('Will turn on AFC')
        self.mmc.enableContinuousFocus(True)
        self.mmc.waitForDevice(autofocus_device)
        self.mmc.logMessage('Did turn on AFC')

    def _afc_off(self):
        autofocus_device = self.mmc.getAutoFocusDevice()
        self.mmc.waitForDevice(autofocus_device)
        self.mmc.logMessage('Will turn off AFC')
        self.mmc.enableContinuousFocus(False)
        self.mmc.waitForDevice(autofocus_device)
        self.mmc.logMessage('Did turn off AFC')

    def _move_to_offset(self,offset,attempts=30, post_focus_delay=.3,
                        attempt_delay=.3, timed=False, leave_held=False):
        """
        Function to focus on a specific afc offset
        args:
            -offset -- float - afc offset to set afc offset to
            -attemtps -- int - number of to wait while trying to move to offset
            -post_focus_delay -- float - seconds to wait after the scope has
            said that it is focused. This seems to be required because the stage
            reports that it is locked before actually being locked. This delay
            likely need to be optimized
            -attempt_delay -- float -- seconds to wait between each time to ask
            the scope if it has locked on the target AFC offset
        returns:
            True if the scope was able to lock on desired offset
            False if the scope was not able to lock.
        """
        if self.verbose:
            t0=time.time()
        self.mmc.logMessage('Attempting AFC focus')
        self._afc_on()
        self.mmc.setAutoFocusOffset(offset)
        for focus_attempt in range(0, attempts):
            if self.mmc.isContinuousFocusLocked():
                time.sleep(post_focus_delay)
                if self.verbose:
                    deltaT = time.time()-t0
                    self.mmc.logMessage(
                        'Focused after %d attempts and %.f seconds' % (
                            focus_attempt, deltaT))
                    logger.print("Focused after %s attempts and %.2f seconds" %
                          (focus_attempt, deltaT))
                if leave_held is True:
                    self.mmc.logMessage('Leaving AFC enabled after focus lock')
                    self._afc_on()
                elif leave_held is False:
                    self.mmc.logMessage('Turning off AFC focus lock')
                    self._afc_off()
                self.mmc.logMessage(
                    'Retrieving XYZ position after lock...')
                current_loc = self.get_position()
                z_location = current_loc['z']
                x_location = current_loc['x']
                y_location = current_loc['y']
                self.mmc.logMessage(
                    'Current Positions x%f y%f z%f' % (
                        x_location,
                        y_location,
                        z_location))
                return (x_location, y_location, z_location)
            time.sleep(attempt_delay)
        logger.warning("Warning! Was not able to focus to offset: %s" % offset)
        self.mmc.logMessage(
            'Warning! Unable to focus to offset %s! Will raise AFC error' % (
                offset))
        raise UnableToFocus

    def reconnect(self, attempts=5, delay=5):
        for i in range(attempts):
            try:
                del self.mmc
                self.mmc = MMCorePy.CMMCore()
                if self.logging:
                    self._enable_mm_logging()
                self.mmc.loadSystemConfiguration(self.path_to_config)
                self._set_synchs(self.synchro_devices)
                self.mmc.setProperty("Core", "TimeoutMs", 5000)
                return None
            except:
                logger.warning("Failed to reconnect for the _%s_ time" % i)
                time.sleep(delay)
                if i == (attempts-1):
                    raise ConnectionError()


    def disconnect(self):
        """
        Simply disconnects the microscope and all devices.
        """
        try:
            self.mmc.unloadAllDevices()
            if self.verbose:
                logger.print("Disconnected")
        except:
            raise ConnectionError

    def _property_changer(self, device_label, prop, value,
                         blocking=False, attempts=2):
        for attempt in range(attempts):
            if device_label == 'ObjectiveTurret':
                old_timeout = self.mmc.getProperty("Core", "TimeoutMs")
                self.mmc.setProperty("Core", "TimeoutMs", 5000)
            try:
                self.mmc.setProperty(device_label, prop, value)
                if self.verbose:
                    logger.print("Setting %s - %s to %s" % (
                        device_label, prop, value))
                if blocking:
                    if self.verbose:t0=time.time()
                    self.mmc.waitForDevice(device_label)
                    if device_label == 'ObjectiveTurret':
                        time.sleep(2.5)
                        self.mmc.setProperty(
                            "Core", "TimeoutMs", old_timeout)
                    logger.print("    Done!")
                    if self.verbose:
                        t1 = time.time()
                        deltaT = t1-t0
                        logger.print("Waited %s seconds for device %s" % (
                            deltaT, device_label))
                break
            except:
                logger.warning(">Unable to change '%s' on '%s' to '%s'" % (
                    prop, device_label, value))
                try:
                    self.mmc.getDeviceName(device_label)
                except:
                    logger.warning("> No device with label %s" % device_label)
                    return None
                info = ""
                if self.mmc.hasPropertyLimits(device_label, prop):
                    low = self.mmc.getPropertyLowerLimit(device_label, prop)
                    up = self.mmc.getPropertyUpperLimit(device_label, prop)
                    prop_type = self.get_prop_type(device_label, prop)
                    if prop_type is float:
                        info += " in range: %s - %s" % (low, up)
                    elif prop_type is int:
                        info += " in steps between %s and %s" % (low, up)
                    else:
                        raise ValueError(
                            "Unexpected property type '%s'" % prop_type)
                available_vals = ', '.join(self.mmc.getAllowedPropertyValues(
                    device_label, prop))
                if available_vals:
                    info += " from {%s}" % available_vals
                logger.warning("Please choose a value",info)
                logger.warning("'%s' on '%s' is still set to '%s'" % (
                    prop,device_label,self.mmc.getProperty(
                        device_label,prop)))
                logger.warning("Will attempt to change property %d more times" % (
                    attempts-attempt))
                if device_label == 'ObjectiveTurret':
                    self.mmc.setProperty("Core","TimeoutMs",old_timeout)

    def set_group(self, group_name, preset, modifiers=(), n_attempts=3):
        """
        This is a of applying a group settings that were defined in the
        configuration that was loaded when the microscope was connected
        args:
            -group_name : this must match group defined in the micromanager config
            -preset: this must match a preset defined in the micromanager config
            -exposure: if exposure (in ms) is provided, the exposure in the preset is overridden
            -modifiers: [(device_label,prop,value)]
            -n_attempts: number of times to try to apply the config before failing
        """
        for i in range(n_attempts):
            try:
                return self._set_group_attempt(group_name, preset, modifiers, i)
            except:
                if i+1 == n_attempts:
                    raise
                else:
                    continue

    def _set_group_attempt(
        self, group_name, preset, modifiers=(), attempt_idx=0
    ):
        try:
            self.mmc.logMessage(
                f'Setting group-{group_name} preset-{preset} '
                f'attempt:{attempt_idx}'
            )
            self.mmc.setConfig(group_name,preset)
        except MMCorePy.CMMError as e:
            if e.getSpecificCode() == 20:
                raise ConfigError(
                    "This group/preset (%s/%s) does not exist" % (
                        group_name,preset))
            else:
                raise ## Other error
        self.mmc.logMessage(
                'Applying special settings...')
        for modifier in modifiers:
            device_label, prop, value= modifier
            message = 'Setting %s-%s to %s' % (device_label, prop, value)
            logger.info(message)
            self.mmc.logMessage(message)
            logger.info("Waiting for devices to settle...")
            ## Only waiting here because using `modifiers` will not be be
            ## performant anyway. So lets just make sure everything gets
            ## settled correctly.
            for device in self.synchro_devices:
                self.mmc.waitForDevice(device)
            device_label, prop, value = modifier
            try:
                self.property_changer(
                    device_label, prop, value, blocking=True)
            except:
                raise
        self._wait_for_devices()
        self.mmc.logMessage(
            'Group setting have been applied')

    # The following methods are of a stage type object
    def move(self, x_um=None, y_um=None, z_um=None, blocking=True, afc=None,
             move_to_offset=False):
        #TODO -- make print statements mirror the asi move method
        '''Meant to mirror asi.move method'''
        stage = self.mmc.getXYStageDevice()
        focus = self.mmc.getFocusDevice()
        if z_um is not None:
            self._finish_moving()
            self.mmc.logMessage(
                'Will move stage to x%s y%s z%s' % (x_um, y_um, z_um))
            if x_um is not None:
                self.mmc.setXYPosition(stage, x_um, y_um)
            self.mmc.setPosition(focus, z_um)
            if self.verbose:
                logger.print("Set stage to x%s y%s z%s" % (x_um, y_um, z_um))
        else:
            self._finish_moving(devices=['XY'])
            self.mmc.logMessage(
                'Will move stage to x%f Y%f' % (x_um, y_um))
            self.mmc.setXYPosition(stage, x_um, y_um)
            if self.verbose:
                logger.print("Set stage to x%s y%s" % (x_um, y_um))
        if blocking:
            self._finish_moving()
        else:
            if self.verbose:
                logger.info("Stage is still moving, but moving on")
        if move_to_offset and afc is not None:
            self._move_to_offset(offset=afc)

    def get_position(self):
        focus_device = self.mmc.getFocusDevice()
        xy_stage_device = self.mmc.getXYStageDevice()
        z_location = self.mmc.getPosition(focus_device)
        x_location = self.mmc.getXPosition(xy_stage_device)
        y_location = self.mmc.getYPosition(xy_stage_device)
        current_offset = self.mmc.getAutoFocusOffset()
        self.pos_um = {'x':x_location,
                       'y':y_location,
                       'z':z_location,
                       'afc':current_offset}
        return self.pos_um

    def get_prop_type(self, devlabel, prop):
        """
        The returns the property type that can be set to a device on the micrscope

        Input:
            -devlabel: device label specified in config file
            -prop: device property
        Returns:
            -type of value (Undef,string,float,int)
        """
        t = self.mmc.getPropertyType(devlabel, prop)
        if t == 0:  # Undef probably
            return None
        elif t == 1:  # String
            return str
        elif t == 2:  # Float
            return float
        elif t == 3:  # Integer
            return int
        else:
            raise ValueError("Unexpected property type '%s'" % t)




if __name__ == '__main__':
    # # import json
    # # with open('ylm1_configuration.json', 'r') as tmp:
    # #     configuration = json.load(tmp)
    # import pprint
    # import ylm_db_connection
    # config_dict = ylm_db_connection.Scope.retrieve_config(
    #     scope_name='YLM5-Black').return_formatted_config_dict()
    #
    # pprint.pprint(config_dict)
    # import multiprocessing as mp
    # import logging
    # logger = mp.log_to_stderr()
    # logger.setLevel(logging.INFO)
    # try:
    #     ylm = LifespanMachineMicroscope(configuration=config_dict)
    #     while True:
    #         input('Enter to snap')
    #         ylm.snap()
    # except:
    #     raise
    # finally:
    #     ylm.close()

    import time
    ylm = LifespanMachineMicroscope(configuration=DummyScopeConfiguration())
    # ylm.mmc.setSerialPortCommand("COM15", "HIN 1 0 2 0", "\n");
    for i in range(10):
        ylm.stage.get_position()
        print(ylm.stage.pos_um)
        ylm.stage.move(
            x_um=ylm.stage.pos_um['x']+5,
            y_um=ylm.stage.pos_um['y']+5,
            z_um=ylm.stage.pos_um['z']+1)
        # if i%2 == 0:
        #     ylm.set_group('ImagingChannel', 'DIC')
        # else:
        #     ylm.set_group('ImagingChannel', 'Cyan100_5SpX_em525')
        ylm.snap()
    # ylm.mmc.setSerialPortCommand("COM15", "HIN 1 1 2 1", "\n");
    ylm.close()
