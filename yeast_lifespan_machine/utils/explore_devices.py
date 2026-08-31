import os
import atexit
import argparse
import threading
import json
import random

import numpy as np

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.hardware_control import lifespan_machine_scope
from yeast_lifespan_machine.acquisition import position_finder

from datetime import datetime

def connect_to_scope(computer_name):
    print(f"Computer name: {computer_name}")
    scope_config = ylm.db.models.Scope.objects.get(name=computer_name)
    scope = lifespan_machine_scope.LifespanMachineMicroscope(scope_config)
    atexit.register(scope.close)
    print('Did open scope')
    return scope


class LiveMode:
    def __init__(self, scope):
        self.scope = scope
        self.live_on = False
        self.th = None

    def snap_live(self):
        if not self.live_on:
            self.th = None
            return
        self.scope.snap(return_image=True)
        self.th = threading.Thread(target=self.snap_live)
        self.th.start()

    def on(self):
        self.live_on = True
        self.enable_joystick()
        self.th = threading.Thread(target=self.snap_live)
        self.th.start()

    def off(self):
        self.live_on = False
        self.disable_joystick()
        if self.th is not None:
            self.th.join()

    @property
    def micromanager(self):
        return hasattr(self, 'mmc')

    def enable_joystick(self):
        if self.micromanager:
            cmd = self.scope.serial_command_definitions.get(
                'Turn On Joystick', None
            )
            if cmd is None:
                return
            self.scope.mmc.setSerialPortCommand(*cmd)

    def disable_joystick(self):
        if self.micromanager:
            cmd = self.scope.serial_command_definitions.get(
                'Turn Off Joystick', None
            )
            if cmd is None:
                return
            self.scope.mmc.setSerialPortCommand(*cmd)

def snap_and_save(scope, save_dir=None):
    live_mode = LiveMode(scope=scope)
    while True:
        live_mode.on()
        input('Snap an image:')
        live_mode.off()
        ts = datetime.now().strftime("%d-%b-%Y-%H-%M-%S")
        image_name = f"{ts}.tif"
        if save_dir is not None:
            image_name = os.path.join(save_dir, image_name)
        img = scope.snap(return_image=True, image_name=image_name)


class InteractivePositionFinder(position_finder.PositionFinder):
    def __init__(self, *args, **kwargs):
        kwargs.update(self.load_coords())
        self.live_mode = LiveMode(kwargs.get('ylm_scope'))
        super().__init__(*args, **kwargs)

    def find_reference_points(self):
        if self.device_origin == {'x': 0, 'y': 0, 'z': 0}:
            self.live_mode.on()
            input('Drive to device origin and hit enter...')
            self.device_origin = dict(self.scope.stage.get_position())
            self.live_mode.off()
            self.redefine_device_origin(blocking=True)
        print(self.device_origin)
        if self.second_reference == {'x': 0, 'y': 0, 'z': 0}:
            self.live_mode.on()
            input('Drive to second reference and hit enter...')
            self.second_reference = dict(self.scope.stage.get_position())
            self.live_mode.off()
            self.refine_marker_position(
                marker_number='second_reference',
                x_predicted=self.second_reference['x']-self.device_origin['x'],
                y_predicted=self.second_reference['y']-self.device_origin['y'],
                z_predicted=self.second_reference['z']-self.device_origin['z'],
                blocking=True)
        print(self.second_reference)
        print('Did find/load reference locations')
        self.predict_marker_locations()


    def predict_marker_locations(self):
        self.find_reference_positions(perform_refinement=False)

    def map_marker(self, channel_number):
        self._map_marker(channel_number)
        self.redefine_marker_position(channel_number)

    def _map_marker(self, channel_number):
        marker_x = self.predicted_marker_locations_x[channel_number-1]
        marker_y = self.predicted_marker_locations_y[channel_number-1]
        if channel_number == 1:
            marker_z = 0
        else:
            marker_z = None
        self.marker_positions[channel_number] = {
            'x':marker_x,
            'y':marker_y,
            'z':marker_z
        }

    def image_channel(self, channel_number):
        self.map_marker(channel_number)
        marker_x = self.marker_positions[channel_number]['x']
        marker_y = self.marker_positions[channel_number]['y']
        marker_z = self.marker_positions[channel_number]['z']
        position_to_focus = position_finder.POSITION_OFFSETS_40X[4]
        position_x = -1 * position_to_focus[0]
        position_y = -1 * position_to_focus[1]
        position_z = 0
        self.move_relative_to_marker(marker_number=channel_number,
                                     x=position_x,
                                     y=position_y,
                                     z=0)
        self.scope.autofocus(
            focus_range_um=80, nsteps=21, iterations=2,
            dec_factor=4, crop=(1024, 1024), blocking=True)
        data_dir = os.path.join(
            self.supporting_data_dir,
            f"channel_{channel_number}"
        )
        self.scope.acquire_stack(
            nsteps=21,
            zrange_um=10,
            data_dir=data_dir,
            file_name_prefix=f"channel_{channel_number}_"
            )

    def image_marker_af_stack(self, channel_number):
        self._map_marker(channel_number)
        self.move_relative_to_marker(
            marker_number=channel_number, x=0, y=0, z=None
        )
        
        self.scope.autofocus(
            focus_range_um=80, nsteps=21, iterations=2,
            dec_factor=4, crop=(1024, 1024), blocking=True)
        current_z = self.scope.stage.get_position()['z']

        data_dir = os.path.join(
            self.supporting_data_dir,
            f"channel_{channel_number}"
        )
        self.scope.acquire_stack(
            nsteps=21,
            zrange_um=50,
            data_dir=data_dir,
            file_name_prefix=f"marker_{channel_number}_course_"
        )
        
        self.scope.stage.move(z_um=current_z)
        self.scope.acquire_stack(
            nsteps=33,
            zrange_um=16,
            data_dir=data_dir,
            file_name_prefix=f"marker_{channel_number}_fine_"
        )
        self.scope.stage.move(z_um=current_z)

    def image_channel_af_stack(self, channel_number):
        self._map_marker(channel_number)
        x, y = random.choice(position_finder.POSITION_OFFSETS_40X)
        self.move_relative_to_marker(
            marker_number=channel_number, x=-x, y=-y, z=None
        )
        
        self.scope.autofocus(
            focus_range_um=80, nsteps=21, iterations=2,
            dec_factor=4, crop=(1024, 1024), blocking=True)
        current_z = self.scope.stage.get_position()['z']

        data_dir = os.path.join(
            self.supporting_data_dir,
            f"channel_{channel_number}"
        )
        self.scope.acquire_stack(
            nsteps=21,
            zrange_um=50,
            data_dir=data_dir,
            file_name_prefix=f"catcher_{channel_number}_course_"
        )

        self.scope.stage.move(z_um=current_z)
        self.scope.acquire_stack(
            nsteps=33,
            zrange_um=16,
            data_dir=data_dir,
            file_name_prefix=f"catcher_{channel_number}_fine_"
        )
        self.scope.stage.move(z_um=current_z)
        
    def explore_device(self):
        for i in range(1, self.num_channels+1):
            print(f'Will image channel {i}')
            self.image_channel(i)

    def collect_autofocus_data(self):
        for i in range(1, self.num_channels+1):
            print(f'Will image channel {i}')
            self.image_marker_af_stack(i)
            self.image_channel_af_stack(i)

    def load_coords(self,):
        coords =  dict(
            device_origin={'x': 0, 'y': 0, 'z': 0},
            second_reference={'x': 0, 'y': 0, 'z': 0}
        )
        try:
            with open('last_coords.json', 'r') as tmp:
                loaded_coords = json.load(tmp)
                print('Coords loaded from file...')
                coords.update(loaded_coords)
        except FileNotFoundError:
            print('No file found')
        return coords

    def save_coords(self,):
        coords = dict(
            device_origin=dict(self.device_origin),
            second_reference=dict(self.second_reference)
        )
        with open('last_coords.json', 'w') as tmp:
            print(coords)
            json.dump(coords, tmp)

opts = argparse.ArgumentParser(
    description='CL tool for interactively exploring a chip'
)

opts.add_argument(
    '-scope_name',
    type=str,
    default=os.getenv('COMPUTERNAME'),
    help='Name of the scope config to use'
)

opts.add_argument(
    '-program',
    type=str,
    default='explore',
    choices=['explore', 'free_explore', 'collect_autofocus_data']
)

opts.add_argument(
    '-data_dir',
    type=str,
    default=None,
)

opts.add_argument(
    '-chip_name',
    type=str,
    default='', ## Change this <----
)

opts.add_argument(
    '-device_type',
    type=int,
    default=2,
)

if __name__ == "__main__":
    args = opts.parse_args()
    chip = args.chip_name
    data_dir = args.data_dir
    scope = connect_to_scope(args.scope_name)

    if data_dir is None:
        data_dir = os.path.join(
            scope.configuration.network_storage_mount_point+os.path.sep,
            'device_exploration',
            args.program,
            scope.configuration.name,
            chip,
            datetime.now().strftime("%Y%m%d.%H")
        )
    os.makedirs(data_dir, exist_ok=True)
    os.chdir(data_dir)
    print(data_dir)
    if args.program == 'free_explore':
        snap_and_save(scope, save_dir=data_dir)

    elif args.program == 'explore_device':
        positions = InteractivePositionFinder(
            ylm_scope=scope,
            supporting_data_dir=data_dir,
            num_channels=24,
            device_type=args.device_type
        )
        positions.find_reference_points()
        positions.save_coords()
        positions.explore_device()

    elif args.program == 'collect_autofocus_data':
        positions = InteractivePositionFinder(
            ylm_scope=scope,
            supporting_data_dir=data_dir,
            num_channels=24,
            device_type=args.device_type
        )
        positions.find_reference_points()
        positions.collect_autofocus_data()


