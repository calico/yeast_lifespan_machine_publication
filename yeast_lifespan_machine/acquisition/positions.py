import json
import multiprocessing as mp
import os
import pickle

import numpy as np
from yeast_lifespan_machine.utils import tifffile
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from yeast_lifespan_machine.utils import stack_registration
from yeast_lifespan_machine.utils.logging import LifespanLogger
from yeast_lifespan_machine.utils import plot_utils
from yeast_lifespan_machine.utils import concurrency_tools as ct
from yeast_lifespan_machine.hardware_control import lifespan_machine_scope
from .position_constants import (
    POSITION_OFFSETS, 
    DEVICE_DRIFT_TOLERANCES, 
    CHANNEL_OUTLINE_RELATIVE_TO_MAKER,
    UPSTREAM_OF_BARRIER_RELATIVE_TO_MARKER, 
)

logger = LifespanLogger()

TIMEOUT = 10

class MicrofluidicDevice:
    def __init__(self, scope=None, num_channels=12, device_type=1, reference_image=None):
        self.scope = scope
        self.num_channels = num_channels
        self.channels = [None for i in range(num_channels)]
        self.device_type = device_type
        self.reference_image = reference_image
        if self.reference_image is None:
            # On mocked hardware the mocked camera renders a synthetic (DXF)
            # scene, so use the matching mocked reference image for channel
            # marker refinement; real hardware uses the real reference.
            # TODO change this to load from a more intilligent place.
            ref_name = (
                'mocked_snapped_reference_image.tif'
                if os.getenv('MOCK_YLM_HARDWARE')
                else 'snapped_reference_image.tif'
            )
            self.reference_image = tifffile.imread(
                os.path.join(os.path.dirname(__file__), ref_name)).squeeze()

    @property
    def origin(self):
        return self.channels[0]

    @property
    def second_reference(self):
        return self.channels[-1]

    def create_channels(self):
        assert self.origin is not None
        assert self.second_reference is not None

        predicted_yx = self.predict_channel_locations()
        for channel_idx in range(1, len(self.channels)-1):
            self.channels[channel_idx] = MicrofluidicChannel(
                channel_number=channel_idx+1,
                location={
                    'y': predicted_yx[0, channel_idx],
                    'x': predicted_yx[1, channel_idx],
                },
                scope=self.scope,
                device=self
            )

    def set_origin(self, refine=True):
        logger.info('Will set origin')
        self._create_channel_by_index(0, refine=refine)
        logger.info(' Did set origin')

    def set_second_reference(self, refine=True):
        logger.info('Will set second reference')
        self._create_channel_by_index(self.num_channels-1, refine=refine)
        logger.info('Did set second reference')

    def _create_channel_by_index(self, idx, refine=True):
        current_position = dict(self.scope.stage.get_position())
        old_channel = self.channels[idx]
        self.channels[idx] = MicrofluidicChannel(
            channel_number=idx+1,
            location=current_position,
            scope=self.scope,
            device=self
        )
        if old_channel is not None and old_channel.imaging_positions:
            self.channels[idx].imaging_positions = old_channel.imaging_positions
            for p in self.channels[idx].imaging_positions:
                p.channel = self.channels[idx]
        if refine:
            self.channels[idx].refine_channel_marker_location()

    def predict_channel_locations(self):
        if self.device_type == 1 or self.num_channels == 6:
            return self._predict_channel_locations_evenly_spaced()
        elif self.device_type == 2: 
            return self._predict_channel_locations_blocks_of_6()
        else:
            raise ValueError('Unknown device configuration')

    def _predict_channel_locations_evenly_spaced(self):
        marker1_x_um, marker1_y_um, _ = [
            self.origin.location[a] for a in ('x', 'y', 'z')]
        marker2_x_um, marker2_y_um, _ = [
            self.second_reference.location[a] for a in ('x', 'y', 'z')]
        x_offset_um = (marker2_x_um - marker1_x_um)/(self.num_channels-1)
        y_offset_um = (marker2_y_um - marker1_y_um)/(self.num_channels-1)
        predicted_marker_locations_x = np.arange(
            0, self.num_channels) * x_offset_um + marker1_x_um
        predicted_marker_locations_y = np.arange(
            0, self.num_channels) * y_offset_um + marker1_y_um
        return np.stack((predicted_marker_locations_y, predicted_marker_locations_x))

    def _predict_channel_locations_blocks_of_6(self):
        assert len(self.channels) % 6 == 0
        marker1_x_um, marker1_y_um, _ = [
            self.origin.location[a] for a in ('x', 'y', 'z')]
        marker2_x_um, marker2_y_um, _ = [
            self.second_reference.location[a] for a in ('x', 'y', 'z')]
        num_steps = {
            12: 45,
            18: 74,
            24: 103,
        }
        x_step_um = (marker2_x_um - marker1_x_um)/(num_steps[self.num_channels]-1)
        y_step_um = (marker2_y_um - marker1_y_um)/(num_steps[self.num_channels]-1)
        predicted_marker_locations_x = np.arange(
            0, num_steps[self.num_channels]) * x_step_um + marker1_x_um
        predicted_marker_locations_y = np.arange(
            0, num_steps[self.num_channels]) * y_step_um + marker1_y_um
        x_locs = [predicted_marker_locations_x[:18:3]]
        y_locs = [predicted_marker_locations_y[:18:3]]
        if self.num_channels > 6:
            x_locs.append(predicted_marker_locations_x[29:45:3])
            y_locs.append(predicted_marker_locations_y[29:45:3])
        if self.num_channels > 12:
            x_locs.append(predicted_marker_locations_x[58:74:3])
            y_locs.append(predicted_marker_locations_y[58:74:3])
        if self.num_channels > 18:
            x_locs.append(predicted_marker_locations_x[87:103:3])
            y_locs.append(predicted_marker_locations_y[87:103:3])
        return np.stack((np.concatenate(y_locs), np.concatenate(x_locs)))

    def move_relative_to_origin(self, x=None, y=None, z=None, blocking=True):
        if x is not None:
            x += self.origin.location['x']
        if y is not None:
            y += self.origin.location['y']
        if z is not None:
            z += self.origin.location['z']
        self.scope.move_stage(x=x, y=y, z=z, blocking=blocking)
    
    def save(self, path):
        self.scope._finish_all_tasks()
        ## Detach things pickling
        scope = self.scope
        self.scope = None
        for ch in self.channels:
            ch.scope = None
        th = getattr(self, '_explore_thread', None)
        self._explore_thread = None

        ## Save out the current state
        with open(path, 'wb') as fout:
            pickle.dump(self, fout)

        ## Reattach scope
        self.scope = scope
        for ch in self.channels:
            ch.scope = scope
        self._explore_thread = th

    def _explore_device(self, device_map_path):
        self.create_channels()
        if not self._explore: return
        for c in self.channels:
            if not self._explore: return
            c.refine_channel_marker_location()
            if not self._explore: return
            c.map_imaging_positions()
        if device_map_path is not None:
            self.save(device_map_path)
            logger.print(f'Saved device map to {device_map_path}.')
        self._explore_complete = True

    def start_explore(self, device_map_path=None):
        """ Starts device exploration. 
            Device origin and second reference must already be set.

            Interupt with `cancel_explore` OR wait/block until done with `finish_explore`.
        """
        self._explore = True
        self._explore_complete = False
        self._explore_thread = ct.ResultThread(
            target=self._explore_device,
            kwargs=dict(device_map_path=device_map_path)
        ).start()

    def cancel_explore(self):
        """ Interupts device exploration """
        self._explore = False
        self._explore_thread.get_result(timeout=10)

    def finish_explore(self):
        """Blocks until exploring the device has completed"""
        logger.print('Will wait for device exploreation....')
        try:
            res = self._explore_thread.get_result()
        finally:
            self._explore = False
        if self._explore_complete:
            logger.print('Device exploration complete!')
        else:
            logger.print('Device exploration interrupted!')
        return res

    def plot_channels(self, fig=None, ax=None):
        if fig is None or ax is None:
            assert fig is None and ax is None, 'Either provide BOTH a fig and ax or neither'
            fig, ax = plt.subplots(figsize=(10,6), facecolor='w')
        z_coords = np.asarray(
            [
                c.location.get('z') + c.location.get('piezo_offset', 0) 
                for c in self.channels
                if c is not None
             ]
        )
        n2c = plot_utils.Number2Color(z_coords.mean()-100, z_coords.mean()+100)
        for ch in self.channels:
            if ch is None:
                continue
            ax.text(
                ch.location.get('x'), ch.location.get('y'),
                s=ch.channel_number,
                ha='center', va='center',
                color=n2c(
                    ch.location.get('z') + ch.location.get('piezo_offset', 0)
                )
            )
            ax.plot(
                ch.location.get('x'), ch.location.get('y'),
                alpha=0
            )
            for p in ch.imaging_positions:
                cx, cy = p.location_abs.get('x'), p.location_abs.get('y')
                llx = cx - (self.scope.pixel_size*self.scope.camera_sensor_shape[1])/2
                lly = cy - (self.scope.pixel_size*self.scope.camera_sensor_shape[0])/2
                w = self.scope.pixel_size*self.scope.camera_sensor_shape[1]
                h = self.scope.pixel_size*self.scope.camera_sensor_shape[0]
                ax.add_patch(Rectangle(
                    (llx, lly), w, h,
                    edgecolor='k',
                    facecolor=n2c(p.location_abs.get('z')),
                    alpha=.3
                ))
            ax.plot(
                CHANNEL_OUTLINE_RELATIVE_TO_MAKER[0, :] + ch.location.get('x'),
                CHANNEL_OUTLINE_RELATIVE_TO_MAKER[1, :] + ch.location.get('y'),
                color='k'
            )
        plt.colorbar(mappable=n2c.mappable, ax=ax, label='Z-axis - µm')
        ax.set_ylabel('Y-axis - µm')
        ax.set_xlabel('X-axis - µm')
        ax.invert_yaxis()
        ax.invert_xaxis()

        return fig, ax

def loader(path, scope=None):
    with open(path, 'rb') as fin:
        device = pickle.load(fin)
        device.scope = scope
        for ch in device.channels:
            ch.scope = scope
    return device

class MicrofluidicChannel:
    def __init__(self, channel_number, location=None, scope=None, device=None):
        self.channel_number=channel_number
        self.location = location
        if self.location is None:
            self.location = {'x': None, 'y': None, 'z': None}
        self.scope = scope
        self.device = device
        self.imaging_positions = []

    @property
    def location_relative_to_origin(self):
        loc = dict(self.location)
        for a in ['x', 'y', 'z']:
            if loc.get(a) is not None:
                loc[a] -= self.device.channels[0].location.get(a)        
        return loc

    def move_relative_to_channel_marker(self, **kwargs):
        assert self.scope is not None
        logger.debug(f'Will move relative from ch{self.channel_number} - {kwargs}')
        logger.debug(f'Ch{self.channel_number} is {self.location_relative_to_origin} from origin.')
        for a in ['x', 'y', 'z']:
            if kwargs.get(a) is not None:
              kwargs[a] += self.location_relative_to_origin[a]
        logger.debug(f'Will move {kwargs} from origin ')
        self.device.move_relative_to_origin(**kwargs)

    def refine_channel_marker_location(self):
        self.scope.set_imaging_channel('BF')
        if getattr(self.scope, 'hw_autofocus', None) is None:
            # software autofocus
            if 'z' not in self.location or self.location.get('z') is None:
                z = None
            else:
                z = 0
        else:
            # hardware autofocus
            z = None
            # Turn on the autofocus servo to track sample, 
            # but don't wait for focus flag.
            self.scope.hw_autofocus.set_servo_enable(True)
        self.move_relative_to_channel_marker(x=0, y=0, z=z)
        if getattr(self.scope, 'hw_autofocus', None) is not None:
            try:
                self.scope.autofocus(blocking=True)
            except lifespan_machine_scope.UnableToFocus:
                raise UnableToFocusOnMarker(
                    f'Unable to focus on marker for channel {self.channel_number}'
                )
        else:
            if not hasattr(self, '_original_location'):
                self.scope.autofocus(blocking=True, stack_width=40, num_steps=11)
                self.scope.autofocus(blocking=True, stack_width=8, num_steps=11)
                self.scope.autofocus(blocking=True, stack_width=2, num_steps=11)
            else:
                self.scope.autofocus(blocking=True, stack_width=4, num_steps=11)

        th, _ = self.scope.snap3()
        img = th.get_result(timeout=TIMEOUT)
        img = img[:, 0:self.device.reference_image.shape[0], 0:self.device.reference_image.shape[1]]
        y_pixel_shift, x_pixel_shift = stack_registration.stack_registration(
            s=img.astype(np.float64),
            align_to_this_slice=np.rot90(
                self.device.reference_image.astype(np.float64),
                axes=[-2, -1],
                k=self.scope.camera_rotation//90),
            refinement='spike_interpolation',
            register_in_place=False,
            debug=False
        )[0, :]

        x_predicted, y_predicted = [self.location[a] for a in ('x', 'y')]
        x_corrected = x_predicted + (x_pixel_shift*self.scope.pixel_size)
        y_corrected = y_predicted - (y_pixel_shift*self.scope.pixel_size)
        z_corrected = self.scope.stage.get_position()['z']
        self.location = {
            'x': x_corrected,
            'y': y_corrected,
            'z': z_corrected,
        }
        if hasattr(self, 'hw_autofocus') and self.hw_autofocus is not None:
            self.location.update(
                piezo_offset=(
                    -1 * # piezo positive direction is oposite of our stage
                    # Report difference in µm from middle of piezo range. 
                    self.piezo_range_um*(self.get_piezo_voltage()-5)/10
                )
            )
        if not hasattr(self, '_original_location'):
            # This was the first time we found this marker, record it's location
            self._original_location = dict(self.location)
        else:
            # This position was updated. How far has it drifted.
            for a in ['x', 'y', 'z']:
                drifted = self.location[a] - self._original_location[a]
                if a == 'z' and 'piezo_offset' in self.location:
                    drifted += (
                        self.location['piezo_offset'] 
                        - self._original_location['piezo_offset']
                    )
                    if abs(drifted) > DEVICE_DRIFT_TOLERANCES[a]:
                        raise DeviceDriftError(
                            f'The device marker for {self.channel_number} '
                            f'has drifted too much in {a}!'
                        )

    def map_imaging_positions(self):
        self.imaging_positions = [
            ImagingPosition(channel=self, ch_idx=ch_idx)
            for ch_idx in range(len(POSITION_OFFSETS[self.scope.mag]))
        ]
        if self.scope.hw_autofocus is None:
            # autofocus on middle column
            for p in self.imaging_positions[1::3]:
                if not self.device._explore:
                    return 
                p.find_z()

            # copy these to the other 2 position in this row
            for p, a, b in zip(
                self.imaging_positions[1::3], 
                self.imaging_positions[0::3], 
                self.imaging_positions[2::3]
            ):
                for p_ in [a, b]:
                    p_.z_abs = p.z_abs
                    p_.z_relative_origin = p.z_relative_origin
                    p_.location_relative_to_marker['z'] = p.location_relative_to_marker['z']

class ImagingPosition:
    def __init__(self, channel, ch_idx):
        self.channel = channel
        self.ch_idx = ch_idx
        x, y = POSITION_OFFSETS[channel.scope.mag][ch_idx]
        d = -1 
        y_flip = 1
        x, y = (x * d), (y * y_flip * d)
        self.location_relative_to_marker = dict(x=x, y=y)
        self.z_abs = None
        self.z_relative_origin = None

    def find_z(self):
        self.move_to()
        if getattr(self.channel.scope, 'hw_autofocus', None) is not None:
            self.channel.scope.autofocus(blocking=True)
        else:
            # Just do a coarse AF for now. 
            self.channel.scope.autofocus(blocking=True, stack_width=20, num_steps=11)
        self.z_abs = self.channel.scope.stage.get_position()['z']
        self.z_relative_origin = self.z_abs - self.channel.device.origin.location['z']
        self.location_relative_to_marker['z'] = self.z_abs - self.channel.location['z']

    def move_to(self):
        self.channel.move_relative_to_channel_marker(**self.location_relative_to_marker)

    @property
    def location_abs(self):
        loc = dict(self.location_relative_to_marker)
        for a in ['x', 'y', 'z']:
            if loc.get(a) is not None:
                loc[a] += self.channel.location[a]
            elif loc.get(a) is None:
                loc[a] = self.channel.location[a]
            if a == 'z' and 'piezo_offset' in self.channel.location:
                loc[a] + self.channel.location['piezo_offset']
        return loc

    def __str__(self) -> str:
        loc = self.location_relative_to_marker
        loc_abs = self.location_abs
        loc_rel = f"x{loc.get('x'):.1f}y{loc.get('y'):.1f}z{loc.get('z')}"
        loc_abs = f"x{loc_abs.get('x'):.1f}y{loc_abs.get('y'):.1f}z{loc_abs.get('z')}"
        return (
            f"ch{self.channel.channel_number}p{self.ch_idx}:\n"
            f"   @ (abs) {loc_abs}\n"
            f"   @ (rel) {loc_rel}"
        )
    
class DeviceDriftError(Exception):
    def __init__(self, message):            
        super().__init__(message)


def interactive_find_device(scope, device):
    scope.start_live()
    input('Move to origin...')
    if device.origin is not None:
        device.origin.refine_channel_marker_location()
    device.set_origin()
    input('Move to second reference')
    if device.second_reference is not None:
        device.second_reference.refine_channel_marker_location()
    # scope.stage.move(-1500*6, None, None)
    device.set_second_reference()
    input('Explore Device?')
    device.start_explore()
    device.finish_explore()
    device.save('test.pkl')
    device.plot_channels() 
    scope.stop_live()
    scope.close()

def scripted_find_device(scope, device):
    scope.move_stage(x=100, y=100, z=100)
    device.set_origin(refine=True)
    scope.move_stage(x=6*1500, y=20, z=50)
    device.set_second_reference(refine=True)
    device.start_explore()
    device.finish_explore()
    device.plot_channels() 
    plt.show()
    scope.close()

class UnableToFocusOnMarker(Exception):
    def __init__(self, message):            
        super().__init__(message)


if __name__ == '__main__':
    from yeast_lifespan_machine.hardware_control import lifespan_machine_scope
    from yeast_lifespan_machine.hardware_control import microfluidics_controller
    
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
        # ScopeClass = lifespan_machine_scope.FastScope
        ScopeClass = lifespan_machine_scope.LifespanMachineMicroscope
        # additional_config = json.loads(scope_config.additional_configuration)
        # additional_config['hw_autofocus'] = {'type': 'purefocus850', 'which_port':'COM4'}
        # scope_config.additional_configuration = json.dumps(additional_config)

    else:
        scope_config = lifespan_machine_scope.get_scope_config_from_database(os.getenv('COMPUTERNAME'))
        ScopeClass = lifespan_machine_scope.LifespanMachineMicroscope

    scope = lifespan_machine_scope.LifespanMachineMicroscope(scope_config)
    scope.set_imaging_channel('BF')

    device = MicrofluidicDevice(scope=scope, num_channels=6)

    # interactive_find_device(scope, device)
    scripted_find_device(scope, device)






