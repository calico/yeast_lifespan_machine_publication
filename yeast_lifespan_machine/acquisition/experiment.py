import datetime
import json
import multiprocessing as mp
import os
import sys
import queue
import time
import warnings
from functools import wraps
import threading
import pickle
import shutil
import psutil
import traceback
import subprocess
import shlex

from django import db
from django.utils import timezone
import numpy as np
from tqdm import tqdm

MOCKED = bool(os.getenv('MOCK_YLM_HARDWARE', False))
MOCKED_MICROFLUIDICS = bool(os.getenv('MOCK_MICROFLUIDICS', False))
if MOCKED_MICROFLUIDICS or MOCKED:
    from yeast_lifespan_machine.hardware_control.mocked_hardware import mocked_microfluidics_controller as microfluidics_controller
else:
    from yeast_lifespan_machine.hardware_control import microfluidics_controller
    

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.hardware_control import lifespan_machine_scope
from yeast_lifespan_machine.analysis.processor_pipeline import data_access
from yeast_lifespan_machine.acquisition import positions
from yeast_lifespan_machine.utils.logging import LifespanLogger
from yeast_lifespan_machine.utils import concurrency_tools as ct
from yeast_lifespan_machine.utils import network_transfer
from yeast_lifespan_machine.utils import file_transfer_util
from yeast_lifespan_machine.acquisition import message_posting


logger = LifespanLogger()

PROGRESS_SKIPPED_UNSCHEDULED = 255
PROGRESS_IMAGED = 1
PROGRESS_NOT_IMAGED = 2
PROGRESS_INCOMPLETE = 0 

CHAT_FREQUENCY = 8

class YlmExperiment:
    """ Class for running a YLM experiment"""
    def __init__(self, scope=None, config=None, microfluidics_controller=None):
        self.configuration = config
        self.scope = scope
        self.microfluidics_controller = microfluidics_controller ## Need to initialize microfluidics controller, maybe this is something to add later though?
        self.verbose = True ## Need to add in error handling and logging
        self.running = False
         
        self.device = positions.MicrofluidicDevice(scope, num_channels=self.configuration.microfluidic_chip.n_channels)

        self._init_attribs()
        self._init_configuration()
        self._init_hardware()
        self._create_state_path()
    
    def _init_configuration(self):
        self._init_local_folders()
        self._init_remote_folders()
        ## Save these attributes locally
        self.image_types = self.configuration.img_types
        self.positions_per_mf_channel = len(positions.POSITION_OFFSETS[self.scope.mag])
        self.experiment_name = self.configuration.name
        self.img_to_bool = self.configuration.get_img_to_bool()
        self.num_p, self.num_z, self.num_c, self.num_t = self.img_to_bool.shape
        self.img_to_z_offset = self.configuration.get_img_to_z_offset()
        self.img_to_time_offset = self.configuration.get_img_to_time_offset()
        self.exp_order = 'TMPZC'
        self.progress = np.zeros(
            (
                self.num_t,
                self.device.num_channels,
                self.positions_per_mf_channel,
                self.num_z,
                self.num_c
            ),
            'uint8'
        )
        self.progress.fill(PROGRESS_INCOMPLETE)
        self.actions_to_skip = []
        ## Track exceptions
        ##   This probably is not the most memory efficient way of doing this. 
        ##   We expect this array to be mostly zeros, but it could be very easy to think 
        ##   about if we track exceptions this way...
        self.exception_counts = np.zeros(
            (
                len(EXCEPTIONS_TO_TRACK),
                self.num_t,
                self.device.num_channels,
                self.positions_per_mf_channel,
                self.num_z,
                self.num_c
            ),
            dtype='uint8'
        )
        if getattr(self.scope, 'hw_autofocus', None) is None and self.num_z > 2:
            self.best_focus_index = np.empty((self.num_t, self.num_p), dtype=object)
            self.best_focus_index.fill(None)
            self.focus_adjustments = np.zeros((self.num_t, self.num_p), dtype=float)
        assert self.img_to_bool.shape == self.img_to_z_offset.shape
        assert self.img_to_bool.shape == self.img_to_time_offset.shape
        assert self.positions_per_mf_channel*self.device.num_channels == self.num_p

    def update_config(self):
        if hasattr(self.configuration, 'refresh_from_db'):
            logger.print("Re-loading experiment configuration from database.")
            db.close_old_connections()
            self.configuration.refresh_from_db()
            logger.debug('  did refresh from db.')
        else:
            # This is probably a mocked config, nothing to do.
            logger.print("Configuration not from database, cannot update.")
        logger.debug('Will re-initialize experiment configuration.')
        self._init_configuration()
        logger.debug('  Did re-initialize experiment configuration.')
        
    def update_scope_config(self):
        if hasattr(self.scope, 'refresh_from_db'):
            logger.print("Re-loading scope configuration from database.")
            self.scope.refresh_from_db()
        if hasattr(self.scope, 'fetch_channels'):
            self.scope.fetch_channels()
        self._init_configuration()
        self._init_hardware()
        
    def _init_attribs(self):
        self.task_queue = queue.Queue()                         
        self.current_t_idx = 0
        self.current_mf_channel_idx = 0
        self.current_pos_idx = 0
        self.current_im_idx = 0
        self.current_z_idx = 0
        self.current_image_channel_name = ''
        self.current_state = {'unhandled_interventions':[], 'handled_interventions':[]}
        self.last_exception_idxs = None
        self.device_drift_flag = False
        self._init_message_poster()
        self.network_transfer_process = ct.ObjectInSubprocess(network_transfer.NetworkTransfer)

    def _init_local_folders(self, root_dir=None):
        if root_dir is None:
            # part of scope configuration
            root_dir = getattr(self.scope.configuration, 'local_storage_path') 
        root_dir = os.path.expanduser(root_dir)
        self.experiment_folder = os.path.join(root_dir, self.configuration.name)
        self.local_data_folder = os.path.join(self.experiment_folder, 'data')
        self.supporting_data_folder = os.path.join(self.experiment_folder, 'supporting_data')
        os.makedirs(self.experiment_folder, exist_ok=True)
        os.makedirs(self.local_data_folder, exist_ok=True)
        os.makedirs(self.supporting_data_folder, exist_ok=True)
        self.img_paths = data_access.ImagePaths(
            experiment_name=self.configuration.name,
            experiment_config=self.configuration,
            root_dir=root_dir
        )
        self.broadcast_file_path = os.path.join(self.supporting_data_folder,
            '%s-messages.txt' % self.configuration.name) # Not sure if we want this here or somewhere else
        
    def _create_state_path(self):
        for i in range(256):
            state_file_path = os.path.join(self.supporting_data_folder,
                f'{self.configuration.name}-state-v{i}.pkl')
            if not os.path.exists(state_file_path):
                self.state_file_path = state_file_path
                return state_file_path
        raise ValueError('Too many state files...')

    def _init_remote_folders(self, remote_root_dir=None):
        if remote_root_dir is None:
            # part of scope configuration
            remote_root_dir = getattr(self.scope.configuration, 'network_storage_mount_point') 
        remote_root_dir = os.path.expanduser(remote_root_dir)
        self.remote_data_folder = os.path.join(remote_root_dir, self.configuration.name, 'data')
        os.makedirs(self.remote_data_folder, exist_ok=True)

    def _init_message_poster(self):
        scope_webhook = getattr(self.scope.configuration, 'webhook_url', False)
        if scope_webhook and not isinstance(self.configuration, MockedExperimentConfig):
            thread_name = getattr(self.configuration, 'event_thread', '')
            if thread_name:
                thread_name = json.loads(thread_name)
            else:
                thread_name = None
            self.message_poster = message_posting.ExperimentMessagePoster(
                webhook_url=self.scope.configuration.webhook_url,
                thread_name=thread_name)
            if thread_name is None:
                self.message_poster.start_thread(msg=f'{self.configuration.name}')
                self.configuration.event_thread = json.dumps(
                    self.message_poster.thread_name)
                if hasattr(self.configuration, 'save'): #
                    self.configuration.save()
        else:
            self.message_poster = None

    def _init_hardware(self):
        ## init microfluidics hardware. 
        logger.print('Initializing Microfluidics Controller')
        try:
            microfluidicscontrollerconfig = self.scope.configuration.microfluidicscontrollerconfig
        except ylm.db.models.MicrofluidicsControllerConfig.DoesNotExist:
            microfluidicscontrollerconfig = None
        if hasattr(self, 'microfluidics_controller') and self.microfluidics_controller is not None:
            logger.debug(' Closing existing Microfluidics Controller')
            self.microfluidics_controller.close()
            logger.debug(' Done Closing existing Microfluidics Controller')
        if microfluidicscontrollerconfig is not None:
                self.microfluidics_controller = microfluidics_controller.MicrofluidicController(
                        microfluidicscontrollerconfig)
        else:
            self.microfluidics_controller = None
        logger.print('Done Initializing Microfluidics Controller')


## Need to add methods for file transfers

    def start_run(self):
        self.running = True
        self.run_thread = ct.ResultThread(
            target=self.continue_run
        ).start()

    def continue_run(self):
        while True:
            run_thread = ct.ResultThread(
                target=self.experiment_imaging_schedule
            ).start()
            try:
                run_thread.get_result()
            except Exception as e:
                try:
                    self._handle_exception(e)
                except ExperimentStopped:
                    logger.print('Experiment was stopped')
                    break
                except Exception as e:
                    raise
            else:
                break ## Experiment schedule completed without errors
            

    def stop_run(self):
        # Will cause run thread to exit BEFORE next before/after action
        self.running = False
        self.scope.cancel_pending_tasks = True 
        self.finish_scope_tasks(raise_exceptions=False, release_custody=True)
        # Will cause scope tasks to return ASAP (if coded correctly) if not waiting for resource
        self.scope.cancel_pending_tasks = False
        self.parse_completed_tasks_for_idx() ##add an attribute for number of times we tried to handle exception


    def _handle_unable_to_focus(self, exception, exception_idxs, exc_type_idx):
        # We were unable to focus
        first_exc = self.exception_counts[exc_type_idx, self.current_t_idx, :, self.current_pos_idx].sum() == 1
        second_exc = self.exception_counts[exc_type_idx, self.current_t_idx, :, self.current_pos_idx].sum() > 1
        self._skip_refine_channel_marker_location = True # 
        if first_exc:
            try:
                logger.warning(f'Unable to focus at pos {self.current_pos_idx}. Resetting the servo.')
                self.scope.hw_autofocus.set_servo_enable(False)
                self.scope.hw_autofocus.set_servo_enable(True)
            except:
                msg = f'Encountered an unhandled error: Unable to focus'
                logger.error(msg)
                self.broadcast(msg)
                raise exception
        if second_exc:
            ## Just record that it happened, but keep imaging
            logger.warning(f'Unable to focus at {exception_idxs}')
            logger.warning(f'Skipping autofocus before this position')
            self._skip_hw_autofocus = True
            
    def _handle_unable_to_focus_on_marker(self, exception, exception_idxs, exc_type_idx):
        RECENT_TIMEPOINT_WINDOW = 2
        ANY_MARKER_STOPPING_THRESHOLD = 12 ## This is a guess -- we should handle channels that aren't imaged and smaller microfluidic devices.

        exception_1_at_t = self.exception_counts[exc_type_idx, self.current_t_idx, self.current_mf_channel_idx].sum() == 1
        exception_2_at_t = self.exception_counts[exc_type_idx, self.current_t_idx, self.current_mf_channel_idx].sum() > 1
        all_markers_failing_recently = (self.exception_counts[
            exc_type_idx,
            max(0, self.current_t_idx-RECENT_TIMEPOINT_WINDOW):self.current_t_idx+1, 
            :
        ].min(axis=0) == 2).sum() >= ANY_MARKER_STOPPING_THRESHOLD

        if all_markers_failing_recently:
            msg = f'Encountered too many Unable to Focus at Marker errors. Experiment Stopping.'
            logger.error(msg)
            self.broadcast(msg)
            raise exception
        elif exception_2_at_t:
            logger.warning(f'Unable to focus at Ch{self.current_mf_channel_idx+1} marker. Experiment Continuing.')
            self._skip_refine_channel_marker_location = True
        elif exception_1_at_t:
            try:
                logger.warning(f'Unable to focus at Ch{self.current_mf_channel_idx+1} marker. Resetting the servo.')
                self.scope.hw_autofocus.set_servo_enable(False)
                self.scope.hw_autofocus.set_servo_enable(True)
                ## We could try to move to the last successful position for this marker??
                ## But not sure if that is a good idea
            except:
                msg = f'Encountered an unhandled error: Unable to focus'
                logger.error(msg)
                self.broadcast(msg)
                raise exception
        else:
            self.broadcast('Unexpected Unable to Focus on Marker error condition encountered. Experiment Continuing, but look into this.')

    def _handle_prior_outofrange(self, exception, exception_idxs, exc_type_idx):
        if self.exception_counts[exc_type_idx].sum() > 10: ## This has been happening too much
            msg = f'Encountered too many Prior Out of Range errors. Experiment Stopping.'
            logger.error(msg)
            self.broadcast(msg)
            raise exception
        elif self.exception_counts[exc_type_idx, self.current_t_idx, :, self.current_pos_idx].sum() == 1:
            try:
                logger.warning('Recentering the piezo')
                current_piezo_voltage = self.scope.hw_autofocus.get_piezo_voltage()
                direction = -1 if current_piezo_voltage > 5 else 1
                piezo_range = self.scope.hw_autofocus.get_piezo_range_um()
                self.scope.hw_autofocus.set_piezo_voltage(5)
                current_z = self.scope.stage.get_position()['z']
                self.scope.stage.move(z_um=current_z+piezo_range/2*direction)
                logger.debug(f'Moving asi z-drive to {current_z+piezo_range/2*direction}')
                logger.debug(f'Current-z: {current_z}, Piezo Range: {piezo_range}, Direction: {direction}')
                logger.debug('Did recenter the piezo')
            except:
                msg = f'Encountered an unhandled error: Prior out of range. Experiment Stopping.'
                logger.error(msg)
                self.broadcast(msg)
                raise exception
        else:
            msg = f'Encountered an error: Prior Out of Range. Experiment Stopping.'
            logger.error(msg)
            self.broadcast(msg)
            raise exception
        
    def _handle_acquisition_error(self, exception, exception_idxs, exc_type_idx):
        # Restart the camera
        try:
            logger.warning('Re-initializing the camera')
            self.scope._init_camera() # Do we want to do anything else here?
            msg = f'Encountered an error: Camera acquisition error. Experiment Continuing.'
            logger.warning(msg)
            self.broadcast(msg)
        except:
            msg = f'Encountered an unhandled error: Camera acquisition error'
            logger.error(msg)
            self.broadcast(msg)
            raise exception
        
    def _handle_file_save_error(self, exception, exception_idxs, exc_type_idx):
        if self.exception_counts[exc_type_idx].sum() > 5:
            if not hasattr(self, '_on_backup_local_dir'):
                self._on_backup_local_dir = True
                add_config = getattr(self.scope.configuration, 'additional_configuration', '{}')
                add_config = json.loads(add_config)
                new_local_dir = add_config.get('backup_local_storage_path', 'E:\\ylm_experiments')
                self._init_local_folders(new_local_dir)
                logger.warning('Changed local drive in attempt to solve file saving issue.')
                logger.log_to_file(
                    os.path.join(
                        self.experiment_folder,
                        f'{self.experiment_name}_{datetime.datetime.now().strftime("%Y%m%d_%H%M")}_log.txt'
                    )
                )
                logger.warning('Handle file save error encountered. Updated log location')
                msg = f'{self.experiment_name} encountered an error: File save error.\n'
                msg += f'Files will now be saved to {new_local_dir}.'
                self.broadcast(msg)

    def _handle_device_drift_error(self, exception, exception_idxs, exc_type_idx):
        # Stop the experiment, stage may be in an unsafe position
        try:
            self.stop_run()
            msg = f'{self.experiment_name} encountered an error: Device drift error.\n'
            msg += 'The acquisition will stop. Check stage positions before resuming!'
            logger.error(msg)
            self.broadcast(msg, high_priority=True)
            self.device_drift_flag = True
        except:
            msg = f'{self.experiment_name} encountered an unhandled error: Device drift error'
            logger.error(msg)
            self.broadcast(msg)
            raise exception
            
    def _handle_out_of_memory_error(self, exception, exception_idxs, exc_type_idx):
        try:
            self.scope.restart_display()
            msg = f'{self.experiment_name} encountered an error: Computer is out of memory!'
            logger.warning(msg)
            self.broadcast(msg, high_priority=True)
        except:
            msg = f'{self.experiment_name} encountered an unhandled error: Out of memory error'
            logger.error(msg)
            self.broadcast(msg)
            raise exception
            
    def _handle_network_transfer_error(self, exception, exception_idxs, exc_type_idx):
        # Connect to a new (local) drive and save there
        try:
            # TODO can we get this path from the configuration?
            self.backup_data_folder = os.path.join(f'D:/backup_network_save/{self.configuration.name}')
            os.makedirs(self.backup_data_folder, exist_ok=True)
            self.remote_data_folder = self.backup_data_folder
            logger.warning(f'Network error! Files will now be saved to {self.remote_data_folder}')
            msg = f'{self.experiment_name} encountered an error: Out of memory error\n'
            msg += f'Files will now be saved to {self.remote_data_folder}'
            self.broadcast(msg)
        except:
            msg = f'{self.experiment_name} encountered an unhandled error: Network transfer error'
            logger.error(msg)
            self.broadcast(msg)
            raise exception
        
    def _handle_experiment_stopped(self, exception, exception_idxs):
        logger.print(f'Experiment was stopped at {exception_idxs}')
        raise exception
    
    def _handle_database_communication_error(self, exception, exception_idxs):
        logger.warning(f'Unable to communicate with the database at {exception_idxs}')
        db.close_old_connections()

    def _handle_filter_wheel_error(self, exception, exception_idxs, exc_type_idx):
        if self.exception_counts[exc_type_idx].sum() > 10: ## This has been happening too much
            msg = f'Encountered too many Filter Wheel errors. Experiment Stopping.'
            logger.error(msg)
            self.broadcast(msg)
            raise exception
        elif self.exception_counts[exc_type_idx, self.current_t_idx, :, self.current_pos_idx].sum() == 1:
            try:
                logger.warning('Restarting the filter wheel')
                self.scope.filter_wheel.close()
                self.scope._init_fw()
                logger.debug('Did restart the filter wheel')
            except:
                msg = f'Encountered an unhandled error: Filter Wheel Out of Range. Experiment Stopping.'
                logger.error(msg)
                self.broadcast(msg)
                raise exception
        else:
            msg = f'Encountered an error: Filter Wheel Out of Range. '
            msg += 'Attempt to restart filter wheel failed. Experiment Stopping.'
            logger.error(msg)
            self.broadcast(msg)
            raise exception

    def _handle_exception(self, exception):
        logger.debug('Will try to parse for completed index because an exception occurred.')
        self.scope.cancel_pending_tasks = True 
        self.finish_scope_tasks(raise_exceptions=False, release_custody=True)
        # Will cause scope tasks to return ASAP (if coded correctly) if not waiting for resource
        self.scope.cancel_pending_tasks = False
        self.parse_completed_tasks_for_idx()
        exception_idxs = self.idxs
        if type(exception) in EXCEPTIONS_TO_TRACK:
            exc_type_idx = EXCEPTIONS_TO_TRACK.index(type(exception))
            self.exception_counts[(exc_type_idx,) + exception_idxs] += 1
        logger.warning(
            f'Encountered the following exception: {exception.__class__.__name__}'
            f' at {dict(zip((self.exp_order), self.idxs))}')
        logger.debug(f'This is exception {self.exception_counts.sum()}')
        logger.debug(f'The last exception was at {self.last_exception_idxs}')
        if isinstance(exception, lifespan_machine_scope.UnableToFocus):
            # Raised when a HARDWARE autofocus fails
            # Causes:
            #    - the hardware autofocus system does not return 'in_focus'
            #    - the system has lost the coverslip reflection signal?
            #    - other reflections (air in µfluidic channel) are interfering
            # Actions:
            #    1. Turn the hardware focus system servo on/off and try again
            #    2. If this except occurred again, just skip this position.
            #    TODO? image position without focusing?
            self._handle_unable_to_focus(exception, exception_idxs, exc_type_idx)
        elif isinstance(exception, positions.UnableToFocusOnMarker):
            # Raised when a hardware autofocus fails on marker positions
            # Causes:
            #    - the hardware autofocus system does not return 'in_focus'
            # Actions:
            #    - try again once:
            #           if it happens again:
            #               - broadcast that it happened
            #               - continue to just imaging the channel/positions
            #               - increment a counter
            #               - if the counter reaches a threshold, stop the experiment
            #    - if we succeed on this position or another position, reset the counter
            self._handle_unable_to_focus_on_marker(exception, exception_idxs, exc_type_idx)
        elif isinstance(exception, lifespan_machine_scope.prior.OutOfRange):
            # Raised when we try to move the piezo out of it's range
            # Causes:
            #   - the absolute z-position of the device has drifted.
            # Actions:
            #   - recenter the piezo and move the asi z-drive
            self._handle_prior_outofrange(exception, exception_idxs, exc_type_idx)
        elif isinstance(exception, FileSaveError):
            # Raised when we get an exception saving image files
            # Causes:
            #   - ran of drive space
            #   - other errors on target drive
            self._handle_file_save_error(exception, exception_idxs, exc_type_idx)
        elif isinstance(exception, positions.DeviceDriftError):
            # Raised when correcting a channel marker feature
            # Causes:
            #   -the coordinates of this feature have drifted significantly from the start.
            # Actions:
            #   Stop the experiment and wait for a human to do something.
            self._handle_device_drift_error(exception, exception_idxs, exc_type_idx)
        elif isinstance(exception, MemoryError):
            # Raised when trying to allocate an image buffer.
            # Causes:
            #   -napari/display memory leak has gotten out of control
            #   -images are accumulating in memory because they are not saving without throwing errors?
            # Actions:
            #   - We can restart the display process to free up memory
            # Known Unandled Scenarios:
            #   - If file saves are accumulating without throwing errors. 
            #     I don't know how to handle this right now. We could detect if
            #     this happened by the number of pending file saves starts to grow.
            self._handle_out_of_memory_error(exception, exception_idxs, exc_type_idx)
        elif isinstance(exception, NetworkTransferError): ##Checked
            # Raised `check_file_transfers` when ANY exception occurs during a network transfer
            # Causes:
            #   - instrument loses network access
            #   - NFS becomes runs out of space
            # Actions:
            #   - redirect transfers to another drive.  
            self._handle_network_transfer_error(exception, exception_idxs, exc_type_idx)
        elif isinstance(exception, lifespan_machine_scope.AcquisitionError):
            # Raised by exception during `camera.record_to_memory`
            # Causes:
            #   - the camera is in some error state, missed a trigger?
            # Actions:
            #   Restart the camera
            self._handle_acquisition_error(exception, exception_idxs, exc_type_idx)
        elif isinstance(exception, ExperimentStopped):
            # Raised when experiment is stopped by the user
            # Cause:
            #   - the pause experiment button on the gui is pressed
            # Actions:
            #   - this was done intentionally by the user, so we just want to log it
            self._handle_experiment_stopped(exception, exception_idxs)
        elif isinstance(exception, db.OperationalError):
            # Raised when we can't communicate with the database
            # Causes:
            #   - the database is down
            #   - the network is down
            # Actions:
            #   - close old connections
            self._handle_database_communication_error(exception, exception_idxs)
        elif isinstance(exception, lifespan_machine_scope.sutter.FilterWheelException):
            # Raised when the filter wheel fails to move
            # Causes:
            #   - configuration is invalid (will continue to fail)
            #   - hardware is in a bad state (might be fixed by restarting)
            # Actions:
            #   - log the error
            #   - attempt to restart the hardware
            #   - if it continues to happen, the experiment will stop 
            self._handle_filter_wheel_error(exception, exception_idxs, exc_type_idx)
        else:
            # Encounted an exception that we don't know how to handle.
            logger.exception(exception)
            self.broadcast(
                f'{self.experiment_name} encountered an unhandled exception ({exception.__class__.__name__}). The acquisition will now stop!',
                high_priority=True,
            )
            raise exception
        self.last_exception_idxs = exception_idxs
        
    def check_device_drift_flag(self):
        if self.device_drift_flag == True:
            return True
    
    def reconnect_to_db(self):
        try:
            self._init_remote_folders()
        except:
            pass

    def parse_completed_tasks_for_idx(self):
        ct, cm, cp, cz, cc = self.comp_idxs
        self.current_im_idx = 0 # we don't allow restarting in the middle of a stack
        self.current_z_idx = 0 
        self.current_pos_idx = cp
        self.current_mf_channel_idx = cm
        self.current_t_idx = ct
        logger.debug(f'Updated current indexes to {dict(zip((self.exp_order), self.idxs))}')

    def skip_current_position(self):
        logger.print(f'Skipping {dict(zip((self.exp_order[:3]), self.idxs[:3]))}')
        self.progress[self.idxs[:3]] = PROGRESS_SKIPPED_UNSCHEDULED
        logger.debug(f'Updating  progress index to:{dict(zip((self.exp_order), self.comp_idxs))}')
        self.parse_completed_tasks_for_idx()
        logger.debug(f'Next index is now:{dict(zip((self.exp_order), self.idxs))}')

    def experiment_imaging_schedule(self):
        self._before_experiment_actions()
        for t_idx in range(self.current_t_idx, self.num_t):
            self._before_timepoint_actions()
            for mf_channel_idx in range(self.current_mf_channel_idx, len(self.device.channels)):
                self._before_mf_channel_actions()
                for pos_idx in range(self.current_pos_idx, self.positions_per_mf_channel):
                    self._before_position_actions()
                    for z_idx in range(self.current_z_idx, self.num_z):
                        self._before_z_actions()
                        for im_idx in range(self.current_im_idx, self.num_c):
                            if self._before_channel_actions():
                                self._image()
                            else:
                                self._skip_image()
                            self._after_channel_actions()
                        self._after_z_actions()
                    self._after_position_actions() 
                self._after_mf_channel_actions()
            self._after_timepoint_actions()
        self._after_experiment_actions()

    def _check_continue(f):
        @wraps(f)
        def decorated(*args, **kwargs):
            self = args[0]
            if not self.running: 
                raise ExperimentStopped()
            idxs = self.idxs
            message = [
                        f'{f.__name__:^27}',
                        f't:{idxs[0]}',
                        f'microfluidic_channel:{idxs[1]+1:02d}',
                        f'channel_position:{idxs[2]}',
                        f'imaging_channel:{idxs[4]}',
                        f'z_slice:{idxs[3]}',
                        
                    ]
            logger.debug(
                ' - '.join(['## START']+message)
            )
            if f.__name__ in self.actions_to_skip:
                idx = self.actions_to_skip.index(f.__name__)
                self.actions_to_skip.pop(idx)
                logger.debug(
                    ' - '.join(['## Skipped  ']+message)
                )
                return None
            try:
                res = f(*args, **kwargs)
            except Exception as e:
                if f.__name__ == '_before_mf_channel_actions':
                    self.actions_to_skip += [
                        'before_experiment_actions',
                        '_before_timepoint_actions'
                    ]
                elif f.__name__ == '_before_positions_actions':
                    self.actions_to_skip += [
                        '_before_experiment_actions',
                        '_before_timepoint_actions',
                        '_before_mf_channel_actions'
                    ]
                raise e
            else:
                logger.debug(
                    ' - '.join(['## END  ']+message)
                )
                return res
        return decorated

    @property
    def idxs(self):
        return (
            self.current_t_idx,
            self.current_mf_channel_idx,
            self.current_pos_idx,
            self.current_z_idx,
            self.current_im_idx,
        )
    
    @property
    def comp_idxs(self):
        idxs = np.unravel_index(
            (self.progress == PROGRESS_INCOMPLETE).argmax(),
            self.progress.shape
        )
        idxs = tuple((int(i) for i in idxs))
        ## Returning a tuple of regular ints instead of int64s
        return idxs
    
    ##
    ## Other things to do:
    ##

    @_check_continue
    def _before_experiment_actions(self):
        version = self.get_git_version()
        logger.print(f'Current git version hash is: {version}')
        if (self.current_t_idx == 0 
            and self.current_mf_channel_idx == 0 
            and self.current_pos_idx == 0 
            and self.current_im_idx == 0 
            and self.current_z_idx == 0):
            # Use UTC to avoid DST issues on Windows
            self.start_time = datetime.datetime.now(datetime.timezone.utc)
            logger.print('Experiment Started')
            self.broadcast(f'Experiment Started')
        else:
            logger.print(f'Experiment Resumed at {dict(zip((self.exp_order), self.idxs))}')

    @_check_continue
    def _before_timepoint_actions(self):
        if all(i==0 for i in self.idxs[1:]):
            ## Wait until the right time to start the next timepoint
            min_to_wait = int(self.img_to_time_offset[:,:,:,self.current_t_idx].min())
            min_to_wait_delta = datetime.timedelta(minutes=min_to_wait)
            self.delay(min_to_wait_delta)
            ## Check database for microfluidics changes and execute them
            try:
                logger.debug('Will check database for microfluidics interventions')
                self.check_db_for_mf_intervention()
                logger.debug('Did check database for microfluidics interventions')
            except ExperimentStopped:
                raise
            except Exception as e:
                self.broadcast(f'Error checking database for microfluidics intervention: {e}')
            try:
                logger.debug('Will execute scheduled microfluidics changes')
                self.execute_microfluidics_change()
                logger.debug('Did execute scheduled microfluidics changes')
            except Exception as e:
                raise e

            ## TODO:
            # check for z corrections

            if getattr(self, '_skip_refine_channel_marker_location', False):
                self._skip_refine_channel_marker_location = False
                logger.info(f'Skipping refine channel marker location at {dict(zip((self.exp_order), self.idxs))}')
            else:
                logger.debug('Will refine channel marker location (origin)')
                self.device.origin.refine_channel_marker_location()
                logger.debug('Did refine channel marker location (origin)')
            self.log_timepoint(self.current_t_idx, 'STARTED')
        else:
            logger.debug('Relaunched thread after encountering an exception')

    @_check_continue
    def _before_mf_channel_actions(self):
        ## Refine channel marker location, go to marker
        try:
            logger.debug('Will check database for microfluidics interventions')
            self.check_db_for_mf_intervention()
            logger.debug('Did check database for microfluidics interventions')
        except ExperimentStopped:
            raise
        except Exception as e:
            self.broadcast(f'Error checking database for microfluidics intervention: {e}')
        if not self.get_imgs_in_channel():
            return
        logger.debug('Will synchronize camera buffers and TL state')
        self.scope.synchronize_camera_buffers()
        self.scope.synchronize_tl_state()
        logger.debug('Did synchronize camera buffers and TL state')
        if getattr(self, '_skip_refine_channel_marker_location', False):
            self._skip_refine_channel_marker_location = False
            logger.info(f'Skipping refine channel marker location at {dict(zip((self.exp_order), self.idxs))}')
            return
        if self.current_mf_channel_idx != 0 and self.current_pos_idx == 0:
            logger.debug(f'Will refine channel marker location (Ch{self.current_mf_channel_idx+1})')
            self.device.channels[self.current_mf_channel_idx].refine_channel_marker_location()
            logger.debug(f'Did refine channel marker location (Ch{self.current_mf_channel_idx+1})')
        

    @_check_continue
    def _before_position_actions(self):
        ## Need to move the stage to each of the imaging positions within the channel
        self._position_threads = np.empty((self.num_z, self.num_c), dtype=object)
        mf_channel = self.device.channels[self.current_mf_channel_idx]
        if not self.get_imgs_in_position():
            return
        logger.debug(f'Will move to imaging position {self.current_pos_idx}')
        mf_channel.imaging_positions[self.current_pos_idx].move_to()
        logger.debug(f'Did move to imaging position {self.current_pos_idx}')
        if getattr(self.scope, 'hw_autofocus', None) is not None:
            # We have a hardware autofocus, let's use it.
            if getattr(self, '_skip_hw_autofocus', False):
                self._skip_hw_autofocus = False
                logger.info(f'Skipping hardware autofocus at {dict(zip((self.exp_order), self.idxs))}')
            else:
                logger.debug('Will run hardware autofocus')
                self.scope.autofocus()
                logger.debug('Did run hardware autofocus')
        slicer = (
            self.get_position_idx(),
            slice(None, None),
            slice(None, None),
            self.current_t_idx
        )
        z_positions = self.img_to_z_offset[slicer].max(axis=1)
        z_bool = self.img_to_bool[slicer].max(axis=1)
        z_positions_to_image = z_positions[z_bool]
        if getattr(self.scope, 'hw_autofocus', None) is None and self.num_z > 2:
            self.update_focus_adjustments(p=self.get_position_idx())
            z_positions_to_image += self.focus_adjustments[
                self.current_t_idx, 
                self.get_position_idx()
            ]
        logger.debug('Will create z-stack for position')
        self.scope.create_z_stack(z_positions_to_image)
        logger.debug('Did create z-stack for position')

    @_check_continue
    def _before_z_actions(self):
        if not self.get_imgs_in_slices():
            return False
        self.scope.move_to_next_z_slice()
        return True

    @_check_continue
    def _before_channel_actions(self):
        try:
            image_channel_name = self.image_types[self.current_im_idx]
        except IndexError:
            raise IndexError(f'The current img idx {self.current_im_idx} is not specified in {self.image_types}')
        if not self.get_imgs_in_imaging_channel():
            return False
        self.scope.set_imaging_channel(image_channel_name, blocking=False)
        self.current_image_channel_name = image_channel_name
        return True

    @_check_continue
    def _image(self):
        img_path = self.create_image_path()
        pos_dir = os.path.dirname(img_path)
        if not os.path.exists(pos_dir):
            os.makedirs(pos_dir)
        th, _ = self.scope.snap3(file_name=img_path, md={'idxs': self.idxs})
        # Save info about where this image was from 
        th._idx = self.idxs
        self._position_threads[self.current_z_idx, self.current_im_idx] = th
        def update_progress():
            try:
                res = th.get_result()
            except:
                pass # exception will be handled elsewhere
            else:
                if not isinstance(res, lifespan_machine_scope.InterruptedTask):
                    self.progress[th._idx] = PROGRESS_IMAGED
                    logger.debug(f'Index {dict(zip((self.exp_order), th._idx))} marked IMAGED by {th.name}')
        ct.ResultThread(target=update_progress).start()
            

    @_check_continue
    def _skip_image(self):
        th, _ = self.scope.schedule_task(lambda: None, resource=self.scope.camera)
        th._idx = self.idxs
        self._position_threads[self.current_z_idx, self.current_im_idx] = th
        def update_progress():
            try:
                res = th.get_result()
            except:
                pass # exception will be handled elsewhere
            else:
                if not isinstance(res, lifespan_machine_scope.InterruptedTask):
                    self.progress[th._idx] = PROGRESS_NOT_IMAGED
                    logger.debug(f'Index {dict(zip((self.exp_order), th._idx))} marked NOT_IMAGED by {th.name}')
        ct.ResultThread(target=update_progress).start()

    @_check_continue
    def _after_channel_actions(self):
        self.current_im_idx += 1 #increment imaging channel counter

    
    @_check_continue
    def _after_z_actions(self):
        self.current_z_idx += 1 #increment z index counter
        self.current_im_idx = 0 # reset in the channel index counter

    @_check_continue
    def _after_position_actions(self):
        was_imaged = self.get_imgs_in_position()
        if was_imaged:
            if getattr(self.scope, 'hw_autofocus', None) is None and self.num_z > 2:
                logger.debug('Will find best focus index for stack')
                self.find_focus_idx(self.current_t_idx, self.get_position_idx())
                logger.debug('Did schedule best-focus-index finding for stack')
            logger.debug('Will move to next z-slice (recenter stack)')
            self.scope.move_to_next_z_slice()
            logger.debug('Did move to next z-slice (recenter stack)')
        self.current_pos_idx += 1 #increment position (per mf channel) counter
        self.current_z_idx = 0 # reset the z index counter

    @_check_continue
    def _after_mf_channel_actions(self):
        self.check_thread_count()
        self.finish_scope_tasks(raise_exceptions=True)
        self.check_file_saving()
        self.check_file_transfers()
        self.check_thread_count()
        self.check_memory_usage()
        self.current_mf_channel_idx += 1 #increment mf channel counter
        self.current_pos_idx = 0 # reset the position (per mf channel) counter
        self.save_state()

    @_check_continue
    def _after_timepoint_actions(self):
        self.finish_scope_tasks(raise_exceptions=True) # will raise an exception that can handled in stop run
        self.check_file_saving()
        post_chat = self.current_t_idx%CHAT_FREQUENCY == 0
        msg = f'Timepoint {self.current_t_idx} Completed.\n'
        # Summarize exceptions encountered since last message
        recent_exceptions = self.exception_counts[:, slice(max(0, self.current_t_idx-CHAT_FREQUENCY), self.current_t_idx+1)]
        exception_sums = recent_exceptions.sum(axis=tuple(range(1, recent_exceptions.ndim)))
        exception_summary = [
            f"{exc.__name__}: {count}" for exc, count in zip(EXCEPTIONS_TO_TRACK, exception_sums) if count > 0
        ]
        if exception_summary:
            msg += "Exceptions since last message: " + ", ".join(exception_summary)
        else:
            msg += "No exceptions encountered since last message."
        self.broadcast(msg, post_chat=post_chat)
        try:
            logger.debug('Will check database for microfluidics interventions')
            self.check_db_for_mf_intervention()
            logger.debug('Did check database for microfluidics interventions')
        except ExperimentStopped:
            raise
        except Exception as e:
            self.broadcast(f'Error checking database for microfluidics intervention: {e}')
        try:
            logger.debug('Will execute scheduled microfluidics changes')
            self.execute_microfluidics_change()
            logger.debug('Did execute scheduled microfluidics changes')
        except Exception as e:
            raise e
        self.current_t_idx += 1 # increment timepoint
        self.current_mf_channel_idx = 0 # reset the mf channel counter
        self.check_file_transfers()
        self.check_tasks()
        self.save_state()
        if (self.current_t_idx+1)%10 == 0:
            self.reconnect_to_db()

    @_check_continue
    def _after_experiment_actions(self):
        logger.print('Experiment Completed')
        self.broadcast('Experiment Completed')
        # Mark experiment acquired in the database
        logger.debug('Will mark experiment acquired in the database')
        self.configuration.acquired = True
        self.configuration.save()
        logger.debug('Did mark experiment acquired in the database')
        # Move status file to remote storage
        state_files = [
            os.path.join(self.supporting_data_folder, f) for f in os.listdir(self.supporting_data_folder)
            if f.startswith(f'{self.configuration.name}-state-v') and f.endswith('.pkl')
        ]
        # Sort by version number
        state_files.sort(key=lambda x: int(x.split('-v')[-1].split('.')[0]))
        pkl_src = state_files[-1]
        pkl_dst = os.path.join(os.path.dirname(self.remote_data_folder), os.path.basename(pkl_src))
        logger.debug(f'Will copy final state file to {pkl_dst}')
        shutil.copy(pkl_src, pkl_dst)
        logger.debug('Did copy final state file to remote storage')
        ## Copy any data from the backup folder to the remote data folder
        if hasattr(self, 'backup_data_folder'):
            ## We must have some files here because this folder exists...
            files = file_transfer_util.find_files(self.backup_data_folder)
            if files:
                logger.debug(f'Found {len(files)} files in backup folder {self.backup_data_folder}')
                if self.backup_data_folder != self.remote_data_folder:
                    logger.debug(f'Will move {len(files)} backup files to {self.remote_data_folder}')
                    file_transfer_util.move_files(files, self.backup_data_folder, self.remote_data_folder)
                    logger.debug('Did move backup files to remote storage')
                else:
                    self.broadcast(
                        "Can't move files to the network because we have not recovered the mount point yet!"
                        "Please make sure that you transfer these files to the network share before processing!"
                    )
            else:
                ## These files must have already been moved...
                logger.debug(f'No files found in backup folder {self.backup_data_folder}')


    def explore_device(self):
        device_map_path = os.path.join(self.experiment_folder, 'device.pkl')
        try:
            self.device = positions.loader(device_map_path, scope=self.scope)
        except:
            logger.info(f'Unable to load device map from {device_map_path}')
            loaded = False
        else:
            logger.print(
                f'Loaded device map from {device_map_path}.\n'
                f'Delete this file if you want to explore the device again.'
            )
            loaded = True
        if not loaded:
            self.scope.start_live()
            input('Hit enter to set origin')
            self.device.set_origin()
            input('Hit enter to set second reference')
            self.device.set_second_reference()
            self.device.start_explore()
            self.device.finish_explore()
            self.device.plot_channels()
            positions.plt.show()
            self.scope.stop_live()
            
    def delay(self, timedelta):
        # Calculate target in UTC
        target_time_utc = self.start_time + timedelta
        
        # Current time in UTC
        start_to_wait_utc = datetime.datetime.now(datetime.timezone.utc)
        
        # Use .total_seconds() for accuracy
        seconds_to_wait = (target_time_utc - start_to_wait_utc).total_seconds()
        
        min_to_wait = int(self.img_to_time_offset[:,:,:,self.current_t_idx].min())
        desc = f'Wait until t{self.current_t_idx}-{min_to_wait} minutes'
        
        logger.print(f'Will wait {seconds_to_wait:.2f} seconds before starting timepoint.')
        
        if seconds_to_wait > 0:
            with tqdm(total=int(seconds_to_wait), ncols=120, desc=desc) as pb:
                while target_time_utc > datetime.datetime.now(datetime.timezone.utc):
                    time.sleep(1)
                    if not self.running: 
                        raise ExperimentStopped()
                    
                    # Update progress bar using UTC delta
                    now_utc = datetime.datetime.now(datetime.timezone.utc)
                    seconds_waited = (now_utc - start_to_wait_utc).total_seconds()
                    pb.n = int(seconds_waited)
                    pb.refresh()

    def save_state(self):
        to_save = dict(
            start_time=getattr(self, 'start_time', None),
            focus_adjustments=getattr(self, 'focus_adjustments', None),
            best_focus_index=getattr(self, 'best_focus_index', None),
            progress=getattr(self, 'progress'),
            exception_count=getattr(self, 'exception_counts', None),
        )
        with open(self.state_file_path, 'wb') as fout:
            pickle.dump(to_save, fout)
        device_map_path = os.path.join(self.experiment_folder, 'device.pkl')
        self.device.save(device_map_path)
        

    def load_state(self, state_path=None):
        if state_path is None:
            ## Find the most recent state file
            state_files = [
                os.path.join(self.supporting_data_folder, f) for f in os.listdir(self.supporting_data_folder)
                if f.startswith(f'{self.configuration.name}-state-v') and f.endswith('.pkl')
            ]
            ## Sort by version number
            state_path = state_files.sort(key=lambda x: int(x.split('-v')[-1].split('.')[0]))
        logger.print(f'Loading state from {state_path}')
        try:
            with open(state_path, 'rb') as fin:
                state = pickle.load(fin)
        except (FileNotFoundError, pickle.UnpicklingError):
            raise ValueError('Unable to load state file')
        try:
            assert isinstance(state, dict)
            assert 'progress' in state
        except AssertionError:
            raise ValueError('Pickle file not the correct format')
            
        for k, v in state.items():
            ## Check if the progress array is the right shape
            if k == 'progress':
                if v.shape != self.progress.shape:
                    logger.error('Progress array is not the right shape. Will not load.')
                    raise ValueError('Progress array is not the right shape.')
            ## TODO: should we check anything else?
            logger.debug(f'Loading {k}')
            setattr(self, k, v)
        self.state_file_path = state_path
        self.parse_completed_tasks_for_idx() 

    def get_git_version(self):
        try:
            proc = subprocess.run(shlex.split("git rev-parse HEAD"), stdout=subprocess.PIPE)
            version = proc.stdout
        except Exception as e:
            logger.warning(e)
            logger.warning('Git not installed on this computer')
            version = 'unknown'
        return version


    def broadcast(self, message, high_priority=False, post_chat=True):
        """Broadcasts message to:
        - local file
        - database
        - google chat 
         """
        def _broadcast_to_file():
            with open(self.broadcast_file_path, 'a') as broadcasts:
                broadcasts.write('%s:| %s | %s\n' % (
                    datetime.datetime.now(), self.scope.configuration.name, message))
        def _broadcast_to_database():
            db.close_old_connections()
            try:
                logged_update = ylm.db.models.ExperimentStatusUpdate(
                    experiment = self.configuration,
                    status='', ## TODO what should be here now?
                    timestamp=timezone.now(),
                    message=message,
                    last_file_written=json.dumps(self.comp_idxs),
                )
                logged_update.save()
            except Exception as e: #TODO This should be more specific
                logger.warning('Unable to log message in database')
                tb = traceback.format_exception(e)
                for l in tb:
                    logger.debug(l.strip('\n'))
                        
        def _broadcast_to_chat():
            mention = 'all' if high_priority else None
            msg = f'{self.scope.configuration.name} | {self.configuration.name} | {message}'
            try:
                self.message_poster.post(msg, mention)
            except Exception as e:
                logger.warning(e)
                # self.log('Unable to post message to gchat')
        
        self.task_queue.put(ct.ResultThread(target=_broadcast_to_file).start())
        self.task_queue.put(ct.ResultThread(target=_broadcast_to_database).start())
        if post_chat and self.message_poster is not None:
            self.task_queue.put(ct.ResultThread(target=_broadcast_to_chat).start())

    def log_timepoint(self, t, info):
        status, delay_minutes = self.check_for_delay()
        TIMEPOINT_CHAT_INTERVAL = 8
        post_chat = True if any((status != 'OK', t%TIMEPOINT_CHAT_INTERVAL==0)) else False
        self.broadcast('Timepoint %d %s (%d minutes behind schedule)' % (
            t, info, delay_minutes), post_chat=post_chat)
        return None
    
    def check_for_delay(self):
        try:
            earliest_event = int(
                self.img_to_time_offset[:, :, :, self.current_t_idx].min()
            )
        except IndexError:
            return 'Unscheduled', 0
            
        timedelta = datetime.timedelta(minutes=earliest_event)
        # Calculate delay using UTC comparison
        current_time_utc = datetime.datetime.now(datetime.timezone.utc)
        delay = current_time_utc - (self.start_time + timedelta)
        
        if delay > datetime.timedelta(minutes=15):
            status = 'DELAYED'
            delay_minutes = int(delay.total_seconds() // 60)
        elif delay > datetime.timedelta(0):
            status = 'OK'
            delay_minutes = int(delay.total_seconds() // 60)
        else:
            status = 'OK'
            delay_minutes = 0

        return status, delay_minutes

    def check_file_saving(self):
        files_saved, num_pending, exceptions = self.scope._finish_saving()
        self.submit_for_file_transfer(files_saved)
        logger.info(f'There are {num_pending} file saves in progress.')
        logger.info(f'There are {len(files_saved)} files saved.')
        logger.info(f'There are {len(exceptions)} failed saves.')
        # TODO what happens if a file save thread hangs forever? Anything we can do?    
        for e in exceptions:
            assert isinstance(e, lifespan_machine_scope.FileSavingException)
            md = e.md
            data = e.data
            if 'idxs' in md:
                # Requeue saves for experiment images
                # We will not try to save images not from an experiment index. 
                path = self.create_image_path(*md.get('idxs'))
                self.scope.to_tif(path, data)
                self.scope.queue_save_tif(path, data, md=md)
        if exceptions:
            raise FileSaveError()
        
    def check_memory_usage(self):
        mem = psutil.virtual_memory()
        msg = f"System Memory: {mem.available/1e9:.03f}GB of {mem.total/1e9}GB available ({mem.percent:.02f}% used)"
        logger.info(msg)
        if 90 < mem.percent < 98:
            now = time.time()
            if not hasattr(self, '_last_memory_broadcast') or self._last_memory_broadcast is None:
                self._last_memory_broadcast = 0
            # Broadcast if first time or more than 1 hour since last broadcast
            if now - self._last_memory_broadcast > 3600 or self._last_memory_broadcast == 0:
                self.broadcast(msg, high_priority=True)
                self._last_memory_broadcast = now
        if mem.percent > 98:
            self.broadcast(msg, high_priority=True)

    def create_image_path(self, *idxs):
        t, m, p, z, c = idxs if idxs else self.idxs
        pos = p+m*self.positions_per_mf_channel
        return self.img_paths[pos, t, z, c]

    def finish_scope_tasks(self, timeout=None, raise_exceptions=True, release_custody=False):
        if release_custody:
            self.scope.unblock_tasks()
        while not self.scope.task_queue.empty():
            th = self.scope.task_queue.get()
            try:
                res = th.get_result(timeout)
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
                    self.scope.blocking_threads.put(th)
                if raise_exceptions:
                    logger.exception(e)
                    raise e
            

    def get_imgs_in_channel(self):
        pos_start = self.current_mf_channel_idx*self.positions_per_mf_channel
        pos_stop  = (
            self.current_mf_channel_idx*self.positions_per_mf_channel + 
            self.positions_per_mf_channel
        )
        return bool(self.img_to_bool[pos_start:pos_stop, :, :, self.current_t_idx].max())


    def get_imgs_in_position(self):
        return bool(self.img_to_bool[self.get_position_idx(), :, :, self.current_t_idx].max())
    

    def get_imgs_in_imaging_channel(self):
        return bool(
            self.img_to_bool[
                self.get_position_idx(), self.current_z_idx, self.current_im_idx, self.current_t_idx
            ].max()
        )
    

    def get_imgs_in_slices(self):
        return bool(
            self.img_to_bool[
                self.get_position_idx(), self.current_z_idx, :, self.current_t_idx
            ].max()
        )

    def get_position_idx(self):
        return self.current_pos_idx+self.current_mf_channel_idx*self.positions_per_mf_channel

    def submit_for_file_transfer(self, local_paths):
        logger.debug(f'Submitting {len(local_paths)} files for transfer')
        remote_paths = [s.replace(self.local_data_folder, self.remote_data_folder) for s in local_paths]
        self.network_transfer_process.transfer(local_paths, remote_paths)
        logger.debug(f'Submitted {len(local_paths)} files for transfer')

    def check_file_transfers(self):
        num_transferred, num_pending, exceptions = self.network_transfer_process.check_transfers()
        logger.info(f'There are {num_pending} file transfers in progress.')
        logger.info(f'There are {num_transferred} file transfers completed')
        logger.info(f'There are {len(exceptions)} failed transfers.')
        # TODO handle exceptions if we can? For now we are just going to raise them
        if exceptions:
            raise NetworkTransferError()
        
    def check_tasks(self):
        completed, pending, exceptions = [], [], []
        while not self.task_queue.empty():
            th = self.task_queue.get()
            if th.is_alive():
                pending.append(th)
            try:
                res = th.get_result()
            except Exception as e:
                exceptions.append(Exception(f'Error occured in {th.name}.'))
            else:
                completed.append(th)
        logger.info(f'There are {len(pending)} tasks pending.')
        logger.info(f'There are {len(completed)} tasks completed.')
        logger.info(f'There are {len(exceptions)} tasks that raised an exception.')

        for th in pending:
            self.task_queue.put(th)

        for e in exceptions:
            logger.exception(e)
        
    def find_focus_idx(self, cur_t, cur_p):
        """Find this best focus index of the stack and save this to the array
           
           This is a little bit of a mess.
           It brings in the complication of starting custody threads into this module.
           Can this be avoided? 
        """
        def _find_focus_idx(custody, th_array, cur_t, cur_p):
            # get a copy of these thread references and current index
            custody.switch_from(None, to=self.scope.focus_index_finder)
            zstack = ct.SharedNDArray(
                (th_array.shape[0], *self.scope.camera_sensor_shape),
                dtype='uint16'
            )
            try:
                bf_threads = th_array[:, 0]
                indexes = []
                for idx, th in enumerate(bf_threads):
                    # Get result to make sure it's done. Could raise an exception, but
                    # if that happens we will just give up here and let the exception 
                    # get raised/handled elsewhere. 
                    img = th.get_result(timeout=60)
                    if img is not None:
                        if isinstance(img, lifespan_machine_scope.InterruptedTask):
                            return None
                        assert isinstance(img, ct.SharedNDArray)
                        zstack[idx, :, :] = img.squeeze()
                        indexes.append(idx)
                focus_idx = self.scope.focus_index_finder.find_best_focus(zstack[indexes, :, :])
                self.best_focus_index[cur_t, cur_p] = indexes[focus_idx]
                logger.debug(f"t{cur_t}p{cur_p} best focus was estimated to be {indexes[focus_idx]}")
            except TimeoutError:
                logger.warning(f'Focus indexer timedout waiting for images!')
            except Exception as e:
                logger.warning(f'Focus indexer encountered an exception in snap threads!')
                raise e
            finally:
                custody.switch_from(self.scope.focus_index_finder, to=None)

        ct.CustodyThread(
            target=_find_focus_idx,
            first_resource=self.scope.focus_index_finder,
            kwargs=dict(
                th_array=self._position_threads.copy(),
                cur_t=cur_t,
                cur_p=cur_p
            )
        ).start()

    def update_focus_adjustments(self, p):
        if self.current_t_idx == 0:
            # The experiment just started, there is nothing to do. 
            return
        best_focus_indexes = self.best_focus_index[:, p]
        p, c, t = self.get_position_idx(), self.current_im_idx, self.current_t_idx
        zs = self.img_to_z_offset[p, :, c, t-1]
        if self.current_t_idx < 10:
            # We are early in the experiment, we should adjust quickly
            window = best_focus_indexes[t-1:t]
        else:
            # We are in the middle of the experiment. Let's not adjust fast    
            window = best_focus_indexes[t-2:t]
        if np.all(window==0):
            self.focus_adjustments[t:, p] += np.sign(zs[0])
            logger.debug(f'Making a z-adjustment for pos{p} to {self.focus_adjustments[t, p]}')
        elif np.all(window==(self.num_z-1)):
            self.focus_adjustments[t:, p]-= np.sign(zs[0])
            logger.debug(f'Making a z-adjustment for pos{p} to {self.focus_adjustments[t, p]}')
        else:
            pass # Nothing to do.
        # floor/ceil any large corrections.
        max_z = positions.DEVICE_DRIFT_TOLERANCES['z']
        self.focus_adjustments[self.focus_adjustments>max_z] = max_z
        self.focus_adjustments[self.focus_adjustments<-max_z] = -max_z 

    def check_thread_count(self):
        count = threading.active_count()
        logger.debug(f'There are {count} active threads.')

    def check_db_for_mf_intervention(self):
        db.close_old_connections()
        try:
            interventions = \
                self.configuration.intervention_set.all()
        except: ## TODO make more specific
            self.broadcast(
                'Unable to connect to database and retrieve any interventions')
        else:
            for i in interventions:
                if i.id in self.current_state['handled_interventions']:
                    continue
                if i.id in self.current_state['unhandled_interventions']:
                    continue
                else:
                    try:
                        self._handle_mf_intervention(i)
                    except ExperimentStopped:
                        raise
                    except Exception as e:
                        logger.warning(e)
                        self.broadcast(f'Unable to schedule microfluidics change: Intervention {i.id}')
        return None

    def _handle_mf_intervention(self, intervention):
        intervention_type = getattr(intervention, 'update_type', None)
        if intervention_type is None:
            self.broadcast(
                'Unknown intervention type. Unable to execute Intervention:%d'
                % intervention.id)
        elif intervention_type.name == 'change_valve':
            when, state = json.loads(intervention.data)
            self.schedule_valve_change(when, state)
            self.broadcast(
                'Valve change scheduled | Intervention: %d' % intervention.id)
            self.current_state['handled_interventions'].append(intervention.id)
        elif intervention_type.name == 'change_pressure':
            when, line, pressure_psi = json.loads(intervention.data)
            self.schedule_pressure_change(when, line, pressure_psi)
            self.broadcast(
                'Pressure change scheduled | Intervention: %d' % intervention.id)
            self.current_state['handled_interventions'].append(intervention.id)
        elif intervention_type.name == 'remote_acquisition_control':
            action = json.loads(intervention.data).get('action')
            if action == 'pause':
                self._handle_pause_intervention(intervention)
            elif action in ('resume', 'clear-safety-fault'):
                # Resume and clear-safety-fault interventions are handled
                # elsewhere; just mark as handled here.
                pass
            elif action == 'safety-fault':
                # Check if this fault was already cleared
                cleared = (
                    self.configuration.intervention_set
                    .filter(
                        update_type__name='remote_acquisition_control',
                        id__gt=intervention.id,
                    )
                    .order_by('id')
                )
                is_cleared = any(
                    json.loads(c.data).get('action') == 'clear-safety-fault'
                    for c in cleared
                )
                if is_cleared:
                    logger.print(
                        f'Safety fault (Intervention {intervention.id}) '
                        'was already cleared — skipping.'
                    )
                else:
                    self._handle_safety_fault(intervention)
            else:
                self.broadcast(
                    'Unknown remote_acquisition_control action: %s' % action)
            self.current_state['handled_interventions'].append(intervention.id)
        else:
            self.broadcast(
                'Unimplemented intervention type. Unable to execute Intervention:%d'
                    % intervention.id)
            self.current_state['unhandled_interventions'].append(intervention)
        return None

    def _handle_pause_intervention(self, pause_intervention):
        """Block the experiment until a resume intervention is found.

        Polls the database every 60 seconds looking for a
        ``remote_acquisition_control`` intervention with action ``resume``
        whose id is greater than the pause intervention's id.
        """
        self.broadcast('Acquisition paused remotely (Intervention %d).' % pause_intervention.id)
        logger.print('Acquisition paused — waiting for resume intervention.')

        POLL_INTERVAL_SECONDS = 60

        while True:
            if not self.running:
                raise ExperimentStopped()

            db.close_old_connections()
            try:
                resume = (
                    self.configuration.intervention_set
                    .filter(
                        update_type__name='remote_acquisition_control',
                        id__gt=pause_intervention.id,
                    )
                    .order_by('id')
                )
                for r in resume:
                    action = json.loads(r.data).get('action')
                    if action == 'resume':
                        self.current_state['handled_interventions'].append(r.id)
                        self.broadcast(
                            'Acquisition resumed remotely (Intervention %d).' % r.id)
                        logger.print('Acquisition resumed.')
                        return
                    elif action == 'safety-fault':
                        self.current_state['handled_interventions'].append(r.id)
                        # Check if this fault was already cleared
                        is_cleared = any(
                            json.loads(c.data).get('action') == 'clear-safety-fault'
                            for c in resume.filter(id__gt=r.id)
                        )
                        if not is_cleared:
                            self._handle_safety_fault(r)
            except Exception as e:
                logger.warning(f'Error polling for resume intervention: {e}')

            time.sleep(POLL_INTERVAL_SECONDS)

    def _handle_safety_fault(self, intervention):
        """Emergency stop: drop all regulator pressures to 0 and halt.

        The acquisition will not be resumable remotely — the script
        must be restarted manually after the issue is resolved.
        """
        self.broadcast(
            'SAFETY FAULT triggered remotely (Intervention %d). '
            'Dropping all pressures to 0 and stopping acquisition.'
            % intervention.id,
            high_priority=True,
        )
        logger.print('SAFETY FAULT — dropping all regulator pressures to 0.')

        if self.microfluidics_controller is not None:
            try:
                n_channels = (
                    self.scope.configuration
                    .microfluidicscontrollerconfig
                    .regulator_n_channels
                )
                for ch in range(n_channels):
                    self.microfluidics_controller.regulator.set_pressure(
                        **{f'channel_{ch}_psi': 0}
                    )
                logger.debug('All regulator pressures set to 0.')
            except Exception as e:
                msg = f'Failed to zero pressures during safety fault: {e}'
                logger.error(msg)
                self.broadcast(msg, high_priority=True)
        else:
            logger.warning('No microfluidics controller — skipping pressure drop.')

        self.running = False
        raise ExperimentStopped()

    def schedule_valve_change(self, when, state):
        if not hasattr(self, 'scheduled_valve_states'):
            self.scheduled_valve_states = []
        self.scheduled_valve_states.append((when, state))
        self.broadcast('Valves set to change to %s @ %d' % (state, when))
        return None

    def schedule_pressure_change(self, when, line, pressure_psi):
        if not hasattr(self, 'scheduled_pressures'):
            self.scheduled_pressures = []
        self.scheduled_pressures.append((when, line, pressure_psi))
        self.broadcast(f'Pressure of line {line} set to change to '
                       f'{pressure_psi} psi @ {when}')

    def execute_microfluidics_change(self):
        self._execute_pressure_change()
        self._execute_valve_change()

    def _execute_valve_change(self):
        if not hasattr(self, 'scheduled_valve_states'):
            return
        unexecuted = []
        for schedule_valve_change in sorted(self.scheduled_valve_states, key=lambda x: x[0]):
            when, state = schedule_valve_change
            current_time = datetime.datetime.now(datetime.timezone.utc) - self.start_time
            if datetime.timedelta(minutes=when) >= current_time:
                unexecuted.append(schedule_valve_change)
            elif not hasattr(self, 'microfluidics_controller'):
                self.broadcast(
                    'Unable to execute valve state change on this machine')
            elif state not in self.microfluidics_controller.named_valve_states:
                self.broadcast(
                    'Unable to set valves to state `%s`. Undefined on \
                        this machine' % state)
            else:
                self.microfluidics_controller.set_valve_configuration(state)
                self.broadcast('Valves set to state `%s`' % state)
                self.current_state['valve_state'] = state
        self.scheduled_valve_states = unexecuted
        return None

    def _execute_pressure_change(self):
        if not hasattr(self, 'scheduled_pressures'):
            return
        unexecuted = []
        for scheduled_pressure_change in sorted(self.scheduled_pressures, key=lambda x: x[0]):
            when, line, pressure_psi = scheduled_pressure_change
            current_time = datetime.datetime.now(datetime.timezone.utc) - self.start_time
            if datetime.timedelta(minutes=when) >= current_time:
                unexecuted.append(scheduled_pressure_change)
            elif not hasattr(self, 'microfluidics_controller'):
                self.broadcast(
                    'Unable to execute pressure change on this machine')
            else:
                self.microfluidics_controller.regulator.set_pressure(
                    **{f'channel_{line}_psi': pressure_psi})
                self.broadcast(f'Pressure in line {line} set to pressure `{pressure_psi:.1f}` psi')
        self.scheduled_pressures = unexecuted
        return None

    def __enter__(self):
        return self

    def __exit__(self):
        self.quit()

    def quit(self):
        self.scope.close()
        self.network_transfer_process.close()
        return None
    
class ExperimentStopped(Exception):
    pass

class OutOfMemory(Exception):
    def __init__(self, path=None, data=None, metadata=None):
        self.data = data
        self.path = path
        self.metadata = metadata

class NetworkTransferError(Exception):
    def __init__(self, path=None, data=None, metadata=None):
        self.data = data
        self.path = path
        self.metadata = metadata

class FileSaveError(Exception):
    pass

class MockedMicrofluidicChip:
    def __init__(self, n_channels):
        self.n_channels = n_channels

EXCEPTIONS_TO_TRACK = [
    lifespan_machine_scope.UnableToFocus,
    positions.UnableToFocusOnMarker,
    lifespan_machine_scope.prior.OutOfRange,
    lifespan_machine_scope.AcquisitionError,
    lifespan_machine_scope.InterruptedTask,
    positions.DeviceDriftError,
    MemoryError,
    NetworkTransferError,
]

class MockedExperimentConfig:
    img_types = ['BF','mNeon']
    name = 'Test_Experiment'
    num_p, num_z, num_c, num_t = 6*9, 3, 2, 10
    # Metadata fields the real Django ExperimentConfig carries and the
    # run/broadcast/save path reads; mirror them here so a mocked run can advance.
    num_positions = num_p
    num_z_planes = num_z
    num_channels = num_c
    num_timepoints = num_t
    s = (num_p, num_z, num_c, num_t)
    time_interval = 2
    microfluidic_chip = MockedMicrofluidicChip(num_p//9)
    missing_ch = []
    intervention_set = []

    def get_img_to_bool(self):
        img_to_bool = np.ones(MockedExperimentConfig.s, dtype=bool)
        for ch in range(MockedExperimentConfig.microfluidic_chip.n_channels):
            mf_channel = ch+1 # to work with channels in 1-indexed form
            positions = slice(ch*9, (ch+1)*9) # for a slice object of 0-9 (positions 0-9)
            if mf_channel in MockedExperimentConfig.missing_ch:
                    img_to_bool[positions,:,:,:] = 0
        return img_to_bool
    
    def get_img_to_z_offset(self):
        img_to_z_offset = np.zeros(MockedExperimentConfig.s, dtype=float)
        z_range = np.linspace(-4, 4, MockedExperimentConfig.s[1])
        for i, z in enumerate(z_range):
            img_to_z_offset[:,i,:,:] = z
        return img_to_z_offset
    
    def get_img_to_time_offset(self):
        img_to_time_offset = np.zeros(MockedExperimentConfig.s, dtype=int)
        img_to_time_offset[:,:,:,:] = [t*MockedExperimentConfig.time_interval for t in range(MockedExperimentConfig.s[-1])]
        return img_to_time_offset
    
    def get_img_names(self):
        return list(enumerate(self.img_types))

##
## Demo acquisition (non-interactive) -- driven by bin/run_demo_pipeline.sh
##

# Reference-marker coordinates of the mocked DEMO_YLM device (µm). Origin is the
# first channel marker, second reference the last; the setters capture the
# current stage position, so we move the stage to each before setting.
DEMO_ORIGIN_XY = (36178, 79706)
DEMO_SECOND_REF_XY = (43678, 79706)


def _demo_display_available(headless):
    """Whether a real napari display can be used (else fall back to mocked).

    The decision is made *before* the driver mocks are read at import time (see
    the re-exec in ``_demo_acquire``), so it is a windowing-session probe, not a
    live GL check: darwin desktops have one; on linux we look for an X/Wayland
    display. ``--headless`` forces the mocked display.
    """
    if headless:
        return False
    import importlib.util
    if importlib.util.find_spec('napari') is None:
        return False  # napari not installed -> fall back to the mocked display
    if sys.platform == 'darwin':
        return True
    return bool(os.environ.get('DISPLAY') or os.environ.get('WAYLAND_DISPLAY'))


def _demo_confirm(header, assume_yes, logger, detail=None):
    """Announce the next acquisition sub-step (green banner + optional detail).

    ``detail`` is extra explanatory text shown between the banner and the prompt.
    Auto-proceeds when ``--yes`` was given or stdin is not a TTY (piped / driven
    non-interactively), so it never hangs. Entering n/no/q cancels the run
    (exit code 130), which the demo orchestrator surfaces as a clean cancel.
    """
    from yeast_lifespan_machine.utils import cli
    print("\n" + cli.boxed(header, cli.GREEN))
    if detail:
        print()
        print(cli.wrap(detail))
    if assume_yes or not sys.stdin.isatty():
        return
    try:
        resp = input('\n    Proceed? [Y/n] ').strip().lower()
    except EOFError:
        return
    if resp in ('n', 'no', 'q', 'quit'):
        logger.print('Cancelled by user.')
        raise SystemExit(130)


def _demo_acquire(args):
    """Run a mocked acquisition against the DEMO_YLM scope, prompting per step.

    Mirrors ``apis/acquisition/session.py`` (the web demo's headless driver) but
    from this module's ``__main__`` so the demo pipeline can drive it directly.
    Each acquisition sub-step is announced and (unless ``--yes``) confirmed.
    """
    # MOCK_YLM_HARDWARE / MOCK_YLM_DISPLAY are read at import of
    # lifespan_machine_scope (already imported above), so if the environment
    # isn't already set for a mocked run we re-exec this process fresh with the
    # right env. When launched by the demo orchestrator the env is preset and no
    # re-exec happens. DB / scope / storage vars are read lazily, so they only
    # need to be present before we connect.
    want = {
        'MOCK_YLM_HARDWARE': 'True',
        'YLM_ACQ_SCOPE': args.scope or os.environ.get('YLM_ACQ_SCOPE', 'DEMO_YLM'),
        'DJANGO_SETTINGS_MODULE': os.environ.get('DJANGO_SETTINGS_MODULE', 'ylm.settings'),
        'NO_IAP': os.environ.get('NO_IAP', '1'),
        'YLM_DB_HOST': os.environ.get('YLM_DB_HOST', '127.0.0.1'),
        'YLM_DB_PORT': os.environ.get('YLM_DB_PORT', '3306'),
        'YLM_DB_USER': os.environ.get('YLM_DB_USER', 'root'),
        'YLM_DB_PASSWORD': os.environ.get('YLM_DB_PASSWORD', 'ylm_local'),
        'YLM_DB_NAME': os.environ.get('YLM_DB_NAME', 'experiments'),
    }
    use_real_display = _demo_display_available(args.headless)
    if not use_real_display:
        want['MOCK_YLM_DISPLAY'] = 'True'

    # Only the import-time vars force a re-exec.
    need_reexec = os.environ.get('MOCK_YLM_HARDWARE') != 'True'
    if not use_real_display and os.environ.get('MOCK_YLM_DISPLAY') != 'True':
        need_reexec = True
    if use_real_display and os.environ.get('MOCK_YLM_DISPLAY'):
        need_reexec = True  # inherited a mocked display but we want the real one
    if need_reexec:
        new_env = dict(os.environ)
        new_env.update(want)
        if use_real_display:
            new_env.pop('MOCK_YLM_DISPLAY', None)
        os.execvpe(
            sys.executable,
            [sys.executable, '-m', 'yeast_lifespan_machine.acquisition.experiment', *sys.argv[1:]],
            new_env,
        )
    # Non-critical (lazily-read) vars: set in-process for a standalone launch.
    for k, v in want.items():
        os.environ.setdefault(k, v)

    from yeast_lifespan_machine.utils.logging import LifespanLogger
    from yeast_lifespan_machine.utils import config as _config

    ## Set logging level. Precedence: --log-level flag > YLM_LOG_LEVEL env > INFO.
    ## ('MESSAGES' is the display name for the custom PRINT level.) Mirrors
    ## main_acquisition_gui.py so the demo driver behaves like the GUI.
    _LOG_LEVELS = {
        'DEBUG': LifespanLogger.DEBUG,
        'INFO': LifespanLogger.INFO,
        'MESSAGES': LifespanLogger.PRINT,
        'PRINT': LifespanLogger.PRINT,
        'WARNING': LifespanLogger.WARNING,
        'ERROR': LifespanLogger.ERROR,
        'CRITICAL': LifespanLogger.CRITICAL,
    }
    logger = LifespanLogger()
    logger.log_to_stderr()
    log_level_name = (args.log_level or os.getenv('YLM_LOG_LEVEL', 'INFO')).upper()
    logger.set_level(_LOG_LEVELS.get(log_level_name, LifespanLogger.INFO))

    # Configures the Django ORM only (no MySQL connection until a query runs).
    ylm.db.connect()

    # Scope selection mirrors main_acquisition_gui.py: an explicit --scope wins,
    # else YLM_ACQ_SCOPE, else the seeded demo scope.
    scope_name = args.scope or os.environ.get('YLM_ACQ_SCOPE', 'DEMO_YLM')
    logger.print(f'Building mocked scope from database scope {scope_name!r}'
                 f' ({"real" if use_real_display else "mocked"} display)...')
    scope_config = lifespan_machine_scope.get_scope_config_from_database(scope_name)
    # Always write under the repo data/ folder (or YLM_ACQ_STORAGE); the DB row's
    # path may be a container path. Network storage = the pipeline's raw-tif input.
    scope_config.local_storage_path = _config.acq_demo_storage()
    scope_config.network_storage_mount_point = _config.acq_demo_net_storage()
    # Never post the demo run to a real Google Chat space, even if the scope row
    # carries a webhook URL. Cleared in-memory only (the DB row is untouched);
    # an empty webhook makes YlmExperiment skip the message poster entirely.
    scope_config.webhook_url = ""

    scope = lifespan_machine_scope.LifespanMachineMicroscope(scope_config)
    scope.set_imaging_channel('BF')

    exp_config = ylm.db.models.ExperimentConfig.objects.get(name=args.experiment_name)
    exp = YlmExperiment(scope, exp_config)
    logger.log_to_file(
        os.path.join(
            exp.experiment_folder,
            f'{exp.configuration.name}_{datetime.datetime.now().strftime("%Y%m%d_%H%M")}_log.txt'
        )
    )

    # Warm the mocked camera's geometry cache up front. The first frame render
    # bakes the device DXF into a geometry cache (tens of seconds on a fresh
    # machine, first run only); doing it lazily inside the first acquisition
    # action can time that action out. Bake it here — outside any timed hardware
    # task — with a clear message. Best-effort; safe if the DXF/ezdxf is absent.
    try:
        from yeast_lifespan_machine.hardware_control.mocked_hardware.mocked_interfaces \
            import mocked_dxf_scene
        if not mocked_dxf_scene.cache_is_ready():
            logger.print('Preparing the mocked camera (baking device geometry cache; '
                         'first run only, this can take a minute or two)...')
        mocked_dxf_scene.prepare_scene()
        logger.print('Mocked camera ready.')
    except Exception as e:  # pragma: no cover - warm-up is best-effort
        logger.warning(f'Could not pre-bake the mocked camera geometry cache: {e}')

    try:
        # Set the device reference markers, then explore. Same sequence as
        # YlmExperiment.explore_device(), minus the interactive input() prompts:
        # the setters capture the current stage position, so move there first.
        ox, oy = args.origin_x, args.origin_y
        rx, ry = args.ref_x, args.ref_y

        _demo_confirm(
            f'Set the ORIGIN (x={ox:g}, y={oy:g})',
            args.yes, logger,
            detail='This is the fiducial marker above the FIRST microfluidic channel '
                   'you are using. The stage will drive to these coordinates and then '
                   'refine onto the marker.')
        logger.print(f'Setting origin at x={ox}, y={oy}')
        scope.move_stage(x=ox, y=oy, block_on_thread=True)
        exp.device.set_origin()

        _demo_confirm(
            f'Set the SECOND REFERENCE (x={rx:g}, y={ry:g})',
            args.yes, logger,
            detail='This is the fiducial marker above the LAST microfluidic channel '
                   'you are using. The stage will drive to these coordinates and then '
                   'refine onto the marker.')
        logger.print(f'Setting second reference at x={rx}, y={ry}')
        scope.move_stage(x=rx, y=ry, block_on_thread=True)
        exp.device.set_second_reference()

        _demo_confirm(
            'Explore the device',
            args.yes, logger,
            detail='Using the origin and second-reference markers, the script will '
                   'predict the locations of the remaining channel markers, drive to '
                   'each one, and refine its position.')
        logger.print('Exploring device...')
        exp.device.start_explore()
        exp.device.finish_explore()

        _demo_confirm(
            'Start the timelapse',
            args.yes, logger,
            detail='Imaging runs to completion. With a 0-minute interval the '
                   'timepoints proceed back-to-back, as fast as the mocked hardware '
                   'allows.')
        logger.print('Starting acquisition (this runs to completion)...')
        exp.start_run()
        exp.run_thread.get_result()
        logger.print('Acquisition complete.')
    finally:
        logger.print('Shutting down scope.')
        exp.quit()


if __name__ == '__main__':
    import argparse
    _parser = argparse.ArgumentParser(
        description='YLM acquisition engine (interactive) / demo-acquire driver.')
    _parser.add_argument(
        '--demo-acquire', action='store_true',
        help='Run a non-interactive mocked acquisition against a DB experiment '
             '(used by bin/run_demo_pipeline.sh).')
    _parser.add_argument('--experiment-name',
        help='Name of the database ExperimentConfig to acquire (--demo-acquire).')
    _parser.add_argument('--scope', type=str, default=None,
        help='Scope name to build from (default: YLM_ACQ_SCOPE env var, else DEMO_YLM).')
    _parser.add_argument('--log-level', type=str, default=None,
        choices=['DEBUG', 'INFO', 'MESSAGES', 'WARNING', 'ERROR', 'CRITICAL'],
        help='Logging verbosity. Precedence: this flag > YLM_LOG_LEVEL env var > INFO.')
    _parser.add_argument('--headless', action='store_true',
        help='Force the mocked (no-window) display instead of real napari.')
    _parser.add_argument('-y', '--yes', action='store_true',
        help='Do not prompt before each acquisition sub-step; proceed automatically.')
    _parser.add_argument('--origin-x', type=float, default=DEMO_ORIGIN_XY[0])
    _parser.add_argument('--origin-y', type=float, default=DEMO_ORIGIN_XY[1])
    _parser.add_argument('--ref-x', type=float, default=DEMO_SECOND_REF_XY[0])
    _parser.add_argument('--ref-y', type=float, default=DEMO_SECOND_REF_XY[1])
    _args, _ = _parser.parse_known_args()

    if _args.demo_acquire:
        if not _args.experiment_name:
            _parser.error('--experiment-name is required with --demo-acquire')
        _demo_acquire(_args)
        sys.exit(0)

    from yeast_lifespan_machine.utils.logging import LifespanLogger
    logger = LifespanLogger()
    logger.log_to_stderr()
    ## Set logging level:
    ##  - PRINT -- just normal messages, warnings, and errors
    ##  - INFO -- much more detail, useful for debugging issues, but will create long log files.
    logger.set_level(LifespanLogger.DEBUG)

    if os.name ==  'posix': # we are on a mac
        scope_config = lifespan_machine_scope.mocked_config
        scope_config.microfluidicscontrollerconfig = microfluidics_controller.DefaultMicroFluidicsConfiguration
        from yeast_lifespan_machine.utils import config as _config
        scope_config.local_storage_path = _config.acq_demo_storage()
        scope_config.network_storage_mount_point = _config.acq_demo_net_storage()
        ScopeClass = lifespan_machine_scope.FastScope
        additional_config = json.loads(scope_config.additional_configuration)
        additional_config['hw_autofocus'] = {'type': 'purefocus850', 'which_port':'COM4'}
        scope_config.additional_configuration = json.dumps(additional_config)
    else:
        scope_config = lifespan_machine_scope.get_scope_config_from_database('YLM1-Green')
        ScopeClass = lifespan_machine_scope.LifespanMachineMicroscope
    # scope = lifespan_machine_scope.FastScope(scope_config)
    scope = ScopeClass(scope_config)
    scope.set_imaging_channel('BF')
    exp_config = MockedExperimentConfig()
    # experiment_name = '20231020_aquisitionrewritetest'
    # exp_config = ylm.db.models.ExperimentConfig.objects.get(name=experiment_name)
    experiment = YlmExperiment(scope, exp_config)
    logger.log_to_file(
        os.path.join(
            experiment.experiment_folder,
            f'{experiment.configuration.name}_{datetime.datetime.now().strftime("%Y%m%d_%H%M")}_log.txt'
        )
    )
    # experiment.save_state()
    # experiment.load_state()
    experiment.explore_device()
    experiment.start_run()
    while True:
        input("Enter to Pause")
        experiment.stop_run()
        x = input('Hit Enter to Resume, Type q to Quit')
        if x == "q":
            experiment.quit()
            break
        experiment.start_run()