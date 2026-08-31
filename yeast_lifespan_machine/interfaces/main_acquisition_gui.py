import argparse
import datetime
import json
import os
import sys
import tkinter as tk

from tkinter import messagebox
from tkinter import filedialog 
from tkinter import ttk

from django import db
import numpy as np

import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import config
from yeast_lifespan_machine.acquisition import experiment
from yeast_lifespan_machine.utils.logging import LifespanLogger
from yeast_lifespan_machine.interfaces.widgets import microfluidics_controller_gui
from yeast_lifespan_machine.interfaces.widgets import positions_gui
from yeast_lifespan_machine.interfaces.widgets import stage_controller_gui
from yeast_lifespan_machine.interfaces.widgets import prior_purefocus_gui
from yeast_lifespan_machine.interfaces.widgets import experiment_progress_gui
from yeast_lifespan_machine.interfaces.widgets import mm_gui_tools as ylm_mm_gui_tools

logger = LifespanLogger()


# Possible CL variables
arg_parser = argparse.ArgumentParser(description='TODO...')
arg_parser.add_argument(
    '-experiment_name',
    type=str,
    default=None,
    help='Used to specify a specific experiment')
arg_parser.add_argument(
    '-computer_name',
    type=str,
    default=None,
    help='Used to overide the actual computer name')
arg_parser.add_argument(
    '-restart_experiment',
    action='store_true')
arg_parser.add_argument(
    '--mock_hardware',
    action='store_true',
    help='Use mocked hardware drivers. Set MOCK_YLM_HARDWARE/MOCK_YLM_DISPLAY '
         'via bin/run.sh so the mocks are imported at process start. Looks up '
         'the "MOCKED_HARDWARE" scope config in the database.')
arg_parser.add_argument(
    '--mock_experiment',
    action='store_true',
    help='Use a MockedExperimentConfig instead of a database experiment.')
arg_parser.add_argument(
    '--log-level',
    type=str,
    default=None,
    choices=['DEBUG', 'INFO', 'MESSAGES', 'WARNING', 'ERROR', 'CRITICAL'],
    help='Logging verbosity. Precedence: this flag > YLM_LOG_LEVEL env var > '
         'default (INFO). Use DEBUG to see the fine-grained before/after step '
         'traces; MESSAGES shows only operator headlines + warnings/errors.')


class ChooseFromList(object):
    def __init__(self, list_of_options, title=None, parent=None):
        self.is_master = False if parent else True
        self.main = parent if parent else tk.Tk()
        list_of_options = ['None'] + list_of_options
        if self.is_master:
            self.main.withdraw()
        self.window = tk.Toplevel()
        self.window.title(title if title else 'Make a choice...')
        w, h = 350, 60
        x = self.main.winfo_screenwidth()//2
        y = self.main.winfo_screenheight()//2
        self.window.geometry("%dx%d+%d+%d" % (w, h, x, y))
        self.options = list_of_options
        self.choice = tk.StringVar(self.window)
        self.choice.set(self.options[0])
        self.option_widget = tk.OptionMenu(
            self.window, self.choice, *self.options)
        self.option_widget.config(width=50)
        self.ok_button = tk.Button(
            self.window, text='OK', width=50, command=self.ok_action)
        self.option_widget.grid(row=0, column=0, sticky='ew')
        self.ok_button.grid(row=1, column=0, sticky='ew')
        if self.is_master:
            self.main.mainloop()
            self.main.quit()

    def ok_action(self):
        self.window.destroy()
        if self.is_master:
            self.main.destroy()

class AskYesNo(object):
    def __init__(self, title=None, message='', parent=None):
        self.is_master = False if parent else True
        self.main = parent if parent else tk.Tk()
        if self.is_master:
            self.main.withdraw()
        if title is None:
            title = "Make a choice..."
        self.response = messagebox.askyesno(title, message)
        # if self.is_master:
        #     self.main.quit()

class MainYlmGui(object):
    def __init__(self, experiment):
        self.master = tk.Tk()
        self.master.title('Calico Yeast Lifespan Machine')
        self.experiment = experiment

        # Create a canvas and scrollbar
        canvas = tk.Canvas(self.master)
        scrollbar = ttk.Scrollbar(self.master, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)

        self.main_frame = tk.Frame(canvas)

        self.master.update_idletasks()
        self.exp_ctrl_frame = tk.Frame(master=self.main_frame,
                                   background='gray84',
                                   relief='sunken',
                                   borderwidth=3)        
        self.positioning_frame =tk.Frame(master=self.main_frame,
                                         background='gray84',
                                         relief='sunken',
                                         borderwidth=3)
        self.imaging_channel_frame = tk.Frame(master=self.main_frame,
                                        #  background='gray84',
                                         relief='sunken',
                                         borderwidth=3)
        self.stage_control_frame = tk.Frame(master=self.main_frame,
                                            borderwidth=4,
                                            relief='sunken',
                                            background='gray84')
        self.microfluidics_controller_frame = tk.Frame(master=self.main_frame,
                                                       background='gray84',
                                                       relief='sunken',
                                                       borderwidth=3)
        self.imaging_positions_frame = tk.Frame(master=self.main_frame,
                                                background='gray84',
                                                relief='sunken',
                                                borderwidth=3)
        self.progress_frame = tk.Frame(master=self.main_frame,
                                       # background='gray84',
                                       relief='sunken',
                                       borderwidth=3)
        if hasattr(self.experiment.scope, 'hw_autofocus'):
            self.af_frame = tk.Frame(
                master=self.main_frame,
                background='gray84',
                relief='sunken',
                borderwidth=3
            )
        self.master.update_idletasks()
        self.exp_ctrl_frame.grid(row=0, column=0, columnspan=3, sticky='news')
        self.positioning_frame.grid(row=1, column=0, columnspan=2, sticky='news')
        self.imaging_channel_frame.grid(row=1, column=2, columnspan=1, sticky='news')
        self.exp_ctrl_frame.columnconfigure(0, weight=1)
        self.stage_control_frame.grid(row=2, column=0, columnspan=1, sticky='swne')
        self.microfluidics_controller_frame.grid(
            row=2,
            column=1, 
            sticky='news', 
            rowspan=2,
            columnspan=2
        )
        if hasattr(self.experiment.scope, 'hw_autofocus'):
            self.af_frame.grid(
                row=3,
                column=0,
                sticky='news'
            )
        self.imaging_positions_frame.grid(row=0, column=4, rowspan=3, columnspan=3, sticky='new')
        self.progress_frame.grid(row=3, column=4, columnspan=3, rowspan=1, sticky='swne')
        self.master.update_idletasks()
        self.stage_control_window = stage_controller_gui.\
                LifespanMachineStageControlWindow(
            parent=self, frame=self.stage_control_frame)
        self.progress_window = experiment_progress_gui.YlmProgressPlot(
            parent=self, frame=self.progress_frame, experiment=self.experiment)
        self.positioning_window = positions_gui.YlmPositioningWindow(
            parent=self, frame=self.positioning_frame)
        self.imaging_channel_window = ylm_mm_gui_tools.YlmMmGroupSelector(
            self,
            ylm_mm_scope_obj=self.experiment.scope,
            frame=self.imaging_channel_frame
        )
        if hasattr(self.experiment, 'microfluidics_controller') and self.experiment.microfluidics_controller is not None:
            self.microfluidics_controller_window = \
                microfluidics_controller_gui.MicrofluidicControllerGui(
                    parent=self.main_frame,
                    controller=self.experiment.microfluidics_controller,
                    experiment=self.experiment,
                    frame=self.microfluidics_controller_frame)
        if hasattr(self, 'af_frame') and getattr(self.experiment.scope, 'hw_autofocus', None) is not None:
            self.af_panel = prior_purefocus_gui.PureFocusGui(
                parent=self.main_frame,
                experiment=self.experiment,
                controller=self.experiment.scope.hw_autofocus,
                frame=self.af_frame
            )
        self.imaging_position_window = positions_gui.YlmPositionsGui(
            parent=self,
            experiment=self.experiment,
            frame=self.imaging_positions_frame,
            n_channels=self.experiment.device.num_channels)
        self.live_mode = False
        self.record_mode = False
        self.origin_defined = False
        self.device_explored = False
        canvas.create_window((0, 0), window=self.main_frame, anchor="nw")
        canvas.grid(row=0, column=0, sticky="nsew")
        scrollbar.grid(row=0, column=1, sticky="ns")
        w = self.main_frame.winfo_reqwidth()
        h = self.main_frame.winfo_reqheight()
        canvas.config(width=w, height=h)
        self.master.grid_rowconfigure(0, weight=1)
        self.master.grid_columnconfigure(0, weight=1)


        def on_mousewheel(event):
            # Find the topmost and bottommost frame positions
            fs = [self.exp_ctrl_frame, self.imaging_positions_frame]
            top_y = min(frame.winfo_y() for frame in fs)  # Add all your frames to this list
            bottom_y = max(frame.winfo_y() + frame.winfo_height() for frame in fs)
            

            # Get current scroll position
            current_y = -canvas.yview()[0] * self.main_frame.winfo_height()
            
            # Add a small buffer to prevent exact edge cases
            buffer = 10
            
            # Calculate new position after scroll
            scroll_amount = (event.delta/120) * 20
            new_y = current_y + scroll_amount
            # Bound the scroll with buffer
            if new_y > -top_y:  # Don't scroll past top
                canvas.yview_moveto(0)
                return
            elif new_y < -(bottom_y - canvas.winfo_height() + buffer):  # Don't scroll past bottom
                canvas.yview_moveto((bottom_y - canvas.winfo_height() + buffer) / self.main_frame.winfo_height())
                return
                
            canvas.yview_scroll(int(-1*(event.delta/120)), "units")

        def on_button_scroll(event, direction):
            # Find the topmost and bottommost frame positions
            fs = [self.exp_ctrl_frame, self.imaging_positions_frame]
            top_y = min(frame.winfo_y() for frame in fs)  # Add all your frames to this list
            bottom_y = max(frame.winfo_y() + frame.winfo_height() for frame in fs)

            # Get current scroll position
            current_y = -canvas.yview()[0] * self.main_frame.winfo_height()
            
            # Add a small buffer
            buffer = 10
            
            # Calculate new position after scroll
            scroll_amount = -direction * 20
            new_y = current_y + scroll_amount
            
            # Bound the scroll with buffer
            if new_y > -top_y:  # Don't scroll past top
                canvas.yview_moveto(0)
                return
            elif new_y < -(bottom_y - canvas.winfo_height() + buffer):  # Don't scroll past bottom
                canvas.yview_moveto((bottom_y - canvas.winfo_height() + buffer) / self.main_frame.winfo_height())
                return
                
            canvas.yview_scroll(direction, "units")

        # Bind the modified scroll functions
        canvas.bind_all("<MouseWheel>", on_mousewheel)  # Windows and MacOS
        canvas.bind_all("<Button-4>", lambda e: on_button_scroll(e, -1))  # Linux scroll up
        canvas.bind_all("<Button-5>", lambda e: on_button_scroll(e, 1))   # Linux scroll down
        ##  TODO How can we tell if the device is explored?
        logger.debug('Configuring buttons for main frame')
        self._checklist()
        self._configure_buttons()
        self._setup_menus()
        self.master.protocol('WM_DELETE_WINDOW', self.close)
        self.master.mainloop()

    def close(self):
        self.stop_live()
        self.stop_record()
        self.experiment.stop_run()
        self.experiment.quit()
        self.master.destroy()

    def _setup_menus(self):
        self.menu_bar = tk.Menu(self.master)
        self.config_menu = tk.Menu(self.menu_bar, tearoff=0)
        self.config_menu.add_command(
            label='Device Property Browser',
            command=self._open_device_property_browser)
        self.config_menu.add_command(
            label='Change Group/Config',
            command=self._open_config_setter)
        self.config_menu.add_command(
            label='Serial Command Panel',
            command=self._open_serial_command_panel)
        self.config_menu.add_command(
            label='Plot Device Map',
            command=self._open_device_map)
        self.config_menu.add_command(
            label='Load Experiment State',
            command=self._load_experiment_state)
        self.config_menu.add_command(
            label='Load Device Map',
            command=self._load_device_map)
        self.config_menu.add_separator()

        self.config_menu.add_command(
            label='Re-pull Experiment Config',
            command=self.experiment.update_config)
        self.config_menu.add_command(
            label='Re-pull YLM Config',
            command=self._update_ylm_config)
        self.config_menu.add_separator()
        self.config_menu.add_command(
            label='Clear Scope Tasks/State',
            command=self.experiment.stop_run
        )
        self.menu_bar.add_cascade(label='DevicesSettings', menu=self.config_menu)
        self.master.config(menu=self.menu_bar)

    def _update_ylm_config(self):
        self.experiment.update_scope_config()
        self.imaging_channel_window.fetch_and_update()

    def _open_device_property_browser(self):
        if getattr(self.experiment.scope, 'type', 'ylm') != 'micro-manager':
            return None
        self.device_property_browser_window = tk.Toplevel(self.master, width=20)
        ylm_mm_gui_tools.DevicePropertyExplorer(
            parent=self, ylm_mm_scope_obj=self.experiment.scope, window=self.device_property_browser_window)
        return None

    def _open_config_setter(self):
        self.group_configuration_window = tk.Toplevel(self.master, width=15)
        self.group_configuration_frame = tk.Frame(master=self.group_configuration_window)
        self.group_configuration_frame.grid(row=0, column=0)
        ylm_mm_gui_tools.YlmMmGroupSelector(
            self,
            ylm_mm_scope_obj=self.experiment.scope,
            frame=self.group_configuration_frame)
        return None
    
    def _open_device_map(self):
        self.map_window = tk.Toplevel(self.master, width=40)
        self.map_frame = tk.Frame(master=self.map_window)
        self.map_frame.pack(fill='both', expand=True)
        positions_gui.YlmDeviceMap(
            self,
            experiment=self.experiment,
            frame=self.map_frame)
        return None
    
    def _load_experiment_state(self):
        f = filedialog.askopenfilename(
            initialdir=self.experiment.experiment_folder
        )
        if not f:
            return
        try:
            self.experiment.load_state(f)
        except Exception as e:
            # show message that we failed to load state
            messagebox.showerror(
                title='Unable to load state file', 
                message=f"Error loading state file: {e}"
            )
            return
        else:
            ct, cm, cp, cz, cc = self.experiment.comp_idxs
            messagebox.showinfo(
                title='Successfully loaded state file',
                message=f"Restarting at: T{ct}"
            )

        ## Check if this experiment is behind schedule....
        min_to_wait = int(self.experiment.img_to_time_offset[:,:,:,self.experiment.current_t_idx].min())
        min_to_wait_delta = datetime.timedelta(minutes=min_to_wait)
        start_to_wait = datetime.datetime.now()
        delta = self.experiment.start_time + min_to_wait_delta - start_to_wait
        seconds_to_wait = delta.seconds + delta.days*24*60*60
        if seconds_to_wait < -5*60:
            # we are more than 5 minutes behind schedule...
            t = 'Reset Experiment Start Time?'
            msg = (
                'This experiment is more than 5 minutes behind schedule!'
                ' Would you like to reset the start time?'
            )
            if messagebox.askyesno(title=t, message=msg):
                self.experiment.start_time = datetime.datetime.now() - min_to_wait_delta

    def _load_device_map(self):
        device_map_path = filedialog.askopenfilename(
            initialdir=self.experiment.experiment_folder
        )
        if not device_map_path:
            return
        from yeast_lifespan_machine.acquisition import positions
        from yeast_lifespan_machine.acquisition.positions import (
            MicrofluidicDevice, MicrofluidicChannel, ImagingPosition
        )
        self.experiment.device = positions.loader(
            device_map_path, 
            scope=self.experiment.scope
        )

    def _open_serial_command_panel(self):
        if getattr(self.experiment.scope, 'type', 'ylm') != 'micro-manager':
            return None
        self.serial_command_panel_window = tk.Toplevel(self.master, width=15)
        self.serial_command_panel_frame = tk.Frame(self.serial_command_panel_window)
        self.serial_command_panel_frame.grid(row=0, column=0)
        try:
            ylm_mm_gui_tools.SerialCommandButtons(
                parent=self,
                ylm_mm_scope_obj=self.experiment.scope,
                frame=self.serial_command_panel_frame,
                serial_port_commands = self.experiment.scope.serial_command_definitions)
        except AttributeError:
            messagebox.showwarning(
                title='No serial commands set',
                message='YeastLifespanMachine has no attribute '
                         '`serial_command_definitions`. Please set this to use this feature.')
            raise
        return None

    def _configure_buttons(self):
        bg = self.exp_ctrl_frame.config()['background'][-1]
        self.live_button = tk.Button(
            self.exp_ctrl_frame,
            text='Start Live',
            width=14,
            bg=bg,
            command=self.start_live)
        self.snap_button = tk.Button(
            self.exp_ctrl_frame,
            text='Snap Image',
            width=14,
            bg=bg,
            command=self.snap)
        self.record_button = tk.Button(
            self.exp_ctrl_frame,
            text='Start Record',
            width=14,
            bg=bg,
            command=self.start_record)
        self.stack_button = tk.Button(
            self.exp_ctrl_frame,
            text='Snap Stack',
            width=14,
            bg=bg,
            command=self.stack)
        self.attempt_focus_button = tk.Button(
            self.exp_ctrl_frame,
            text='Attempt Focus',
            width=14,
            bg=bg,
            command=self.focus_action)
        self.explore_device_button = tk.Button(
            self.exp_ctrl_frame,
            text='Explore Device',
            state=tk.DISABLED,
            width=14,
            bg=bg,
            command=self.explore_device_action)
        self.timelapse_button = tk.Button(
            self.exp_ctrl_frame,
            text='Start Timelapse',
            state=tk.DISABLED,
            width=14,
            bg=bg,
            command=self.start_imaging_action)
        self.snap_button.grid(row=1, column=2, sticky='ne')
        self.live_button.grid(row=1, column=3, sticky='ne')
        self.record_button.grid(row=2, column=3, sticky='ne')
        self.explore_device_button.grid(row=1, column=4, sticky='ne')
        self.stack_button.grid(row=3, column=2, sticky='ne')
        self.timelapse_button.grid(row=2, column=4, columnspan=2, sticky='ne')
        self.attempt_focus_button.grid(row=2, column=2, sticky='ne')
        self.last_image_acquired_var = tk.StringVar(self.exp_ctrl_frame)
        self.last_image_acquired_var.set('')
        self.last_image_acquired_label = tk.Label(
            master=self.exp_ctrl_frame,
            textvariable=self.last_image_acquired_var,
            font='Times 14 bold',
            bg=bg,
            fg='black')
        self.last_image_acquired_label.grid(row=3, column=2, columnspan=2)
        self._monitor_checklist()

    def _checklist(self):
        bg = self.exp_ctrl_frame.config()['background'][-1]
        self.experiment_name_label = tk.Label(
            master=self.exp_ctrl_frame,
            text='Experiment:  %s' % self.experiment.configuration.name,
            font='Times 14 bold',
            bg=bg,
            fg='black')
        self.origin_defined_label = tk.Label(
            master=self.exp_ctrl_frame,
            text='1) Set device origin and second reference position',
            justify=tk.LEFT,
            bg=bg,
            fg='red')
        self.deviced_explored_label = tk.Label(
            master=self.exp_ctrl_frame,
            text='2) Run device exploration',
            justify=tk.LEFT,
            bg=bg,
            fg='gray')
        self.run_experiment_label = tk.Label(
            master=self.exp_ctrl_frame,
            text='3) Ready to run experiment',
            justify=tk.LEFT,
            bg=bg,
            fg='gray')
        self.experiment_name_label.grid(row=0, column=0, sticky='ew',
                                        columnspan=4)
        self.origin_defined_label.grid(row=1, column=0, columnspan=2, sticky='w')
        self.deviced_explored_label.grid(row=2, column=0, columnspan=2, sticky='w')
        self.run_experiment_label.grid(row=3, column=0, columnspan=2, sticky='w')
        if hasattr(self.experiment, 'device') and self.experiment.device.origin is not None:
            self.origin_defined = True
        if hasattr(self.experiment, 'device') \
                and self.experiment.device.origin is not None \
                and sum([c is not None for c in self.experiment.device.channels]) == self.experiment.device.num_channels:
            self.device_explored = True

    def _monitor_checklist(self):
        if self.origin_defined:
            self.origin_defined_label.configure(fg='black')
            self.deviced_explored_label.configure(fg='red')
            self.explore_device_button.configure(state='normal')
        if self.device_explored:
            self.deviced_explored_label.configure(fg='black')
        if self.origin_defined and self.device_explored:
            self.run_experiment_label.configure(fg='black')
            self.timelapse_button.configure(state='normal')
            return None
        self.master.after(1000, self._monitor_checklist)  # reschudule

    ####################
    ## Button Actions ##
    ####################
    def focus_action(self):
        th, _ = self.experiment.scope.autofocus(blocking=False)
        # TODO somehow indicate we are working on this?
        # TODO make sure we don't have to turn off AFC during snaps        


    def start_live(self):
        self.live_button.configure(
            text='Stop Live',
            command=self.stop_live)
        self.record_button.configure(state=tk.DISABLED)
        self.experiment.scope.start_live()
    
    def stop_live(self):
        self.live_button.configure(
            text='Start Live',
            command=self.start_live)
        self.record_button.configure(state='normal')
        self.experiment.scope.stop_live()

    def start_record(self):
        self.record_button.configure(
            text='Stop Record',
            command=self.stop_record)
        self.live_button.configure(state=tk.DISABLED)
        record_dir = os.path.join(
            self.experiment.supporting_data_folder,
            datetime.datetime.now().strftime('Recording-%Y%m%d-%H%M%S')
        )
        self.experiment.scope.start_record(record_dir)

    def stop_record(self):
        self.record_button.configure(
            text='Start Record',
            command=self.start_record)
        self.live_button.configure(state='normal')
        self.experiment.scope.stop_record()


    def snap(self):
        ts = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        path = os.path.join(
            self.experiment.supporting_data_folder,
            f'snapped_image.{ts}.tif'
        )
        self.experiment.scope.snap3(file_name=path)

    def stack(self):
        ts = datetime.datetime.now().strftime('%Y%m%d-%H%M%S')

        z_positions_to_image = self.prompt_for_z_positions()
        logger.debug(f'z positions to image: {z_positions_to_image}')
        self.experiment.scope.create_z_stack(z_positions_to_image)
        imgs = []
        for z_idx, z in enumerate(z_positions_to_image):
            path = os.path.join(
                self.experiment.supporting_data_folder,
                f'snapped_stack.{ts}.z{z_idx}.tif'
            )

            try:
                th = self.experiment.scope.move_to_next_z_slice()
                th.get_result()
                logger.debug(f'Z slice: {z}')
                _, img = self.experiment.scope.snap3(file_name=path, blocking=True)
            except Exception as e:
                logger.exception(e)
                tk.messagebox.showerror(
                    title='Error in Z Stack',
                    message='Error encountered during z stack acquisition!'
                )
                return None
            imgs.append(img)
        self.experiment.scope.move_to_next_z_slice()
        imgs = np.concatenate(imgs, axis=0)
        self.experiment.scope.display_buffer(imgs)

    def prompt_for_z_positions(self):
        if not hasattr(self, '_num_slices'):
            self._num_slices = 5
        if not hasattr(self, '_width_microns'):
            self._width_microns = 4.0
        def _prompt_for_z_positions():
            prompt = tk.Toplevel(self.master)
            prompt.title('Z Stack Parameters')
            tk.Label(prompt, text='Number of slices:').grid(row=0, column=0)
            tk.Label(prompt, text='Width of stack (microns):').grid(row=1, column=0)
            num_slices = tk.Entry(prompt)

            num_slices.grid(row=0, column=1)
            width_microns = tk.Entry(prompt)
            width_microns.grid(row=1, column=1)
            num_slices.insert(0, str(self._num_slices))
            width_microns.insert(0, str(self._width_microns))
            def _ok():
                self._num_slices = int(num_slices.get())
                self._width_microns = float(width_microns.get())
                prompt.destroy()
            ok_button = tk.Button(prompt, text='OK', command=_ok)
            ok_button.grid(row=2, columnspan=2)
            prompt.wait_window()
        _prompt_for_z_positions()
        min_z = 0 - self._width_microns/2
        max_z = 0 + self._width_microns/2
        return np.linspace(min_z, max_z, self._num_slices)
    
    def explore_device_action(self):
        if self.device_explored:
            t = 'Explore Device?'
            msg = (
                'Explore the device? This will overwrite '
                'the current device map (and those saved to disk).'    
            )
            if not tk.messagebox.askokcancel(title=t, message=msg):
                return
        device_map_path = os.path.join(self.experiment.experiment_folder, 'device.pkl')
        self.experiment.device.start_explore(device_map_path)
        self.explore_device_button.configure(
            text='Cancel Explore',
            command=self.cancel_device_explore_action
        )
        self.master.after(10, self.monitor_device_explore)
        ## TODO somehow indicate we are working on this?
        return None
    
    def cancel_device_explore_action(self):
        self.experiment.device.cancel_explore()
        self.explore_device_button.configure(
            text='Explore Device',
            command=self.explore_device_action
        )

    def monitor_device_explore(self):
        th =  self.experiment.device._explore_thread
        if th is None or th.is_alive():
            # Thread is still alive or we were in the middle of device.save
            self.master.after(1000, self.monitor_device_explore)
            return
        # Thread has finished. What happened?
        try:
            self.experiment.device.finish_explore()
        except Exception as e:
            # Exception occurred
            tk.messagebox.showerror(
                title='Error in Explore Device', 
                message='Error encountered during device exploration!',
            )
            logger.exception(e)
            raise
        else:
            if self.experiment.device._explore_complete:
                # exploration completed
                self.device_explored = True
                tk.messagebox.showinfo(
                    title='Device Explore Complete!',
                    message='Device exploration completed successfully!'
                )
            else:
                # it must have been canceled
                pass
        finally:
            self.explore_device_button.configure(
                text='Explore Device',
                command=self.explore_device_action
            )

    def start_imaging_action(self):
        logger.print('Creating schedule...')
        db.close_old_connections()
        if self.experiment.scope.live_mode:
            self.stop_live()
        if self.experiment.scope.record_mode:
            self.stop_record()
        self.experiment.start_run()
        self.timelapse_button.configure(text='Pause timelapse',
                                        command=self.stop_timelapse)
        self._monitor_experiment()


    def stop_timelapse(self):
        self.experiment.stop_run()
        self.experiment.broadcast('Experiment was stopped/paused')
        self.timelapse_button.configure(text='Resume timelapse',
                                        command=self._resume_imaging_action)
        return None

    def _resume_imaging_action(self):
        """Resume the timelapse, prompting to clear safety fault if needed."""
        try:
            in_fault = self.experiment.configuration.is_safety_faulted()
        except Exception:
            in_fault = False
        if in_fault:
            clear = messagebox.askyesno(
                "Safety Fault Active",
                "The experiment is in a safety fault state "
                "(pressures were dropped to 0).\n\n"
                "Have you investigated and resolved the issue?\n"
                "Clear the safety fault and resume?",
            )
            if not clear:
                return
            self.experiment.configuration.clear_safety_fault()
        self.start_imaging_action()

    def _monitor_experiment(self):
        device_drift_flag = self.experiment.check_device_drift_flag()
        if self.experiment.run_thread.is_alive():
            self.master.after(1000, self._monitor_experiment)
        else:
            # The thread is dead....
            self.timelapse_button.configure(text='Resume timelapse',
                                        command=self._resume_imaging_action)
            if device_drift_flag == True:
                q = AskYesNo(
                'Device Drift Error',
                'Device Drift Error! '
                'Did you manually move the stage to a safe position?')
                return q.response
            # The experiment could be done
            # The experiment could have crashed
            # We should try to restart if we can?
            #
            ## TODO ... not done with this...            

def choose_from_available_experiments(computer_name=None, scope_config=None):
    if scope_config is None:
        scope_config = ylm.db.models.Scope.objects.get(name=computer_name)
    possible_experiment_configs = scope_config.experimentconfig_set.all()
    possible_experiment_names = [e.name for e in possible_experiment_configs][::-1]
    logger.print('Possible experiments:')
    for e in possible_experiment_names:
        logger.print('   - %s' % e)
    experiment_name = ChooseFromList(
        possible_experiment_names, title='Experiments for %s' % computer_name)
    chosen_experiment_name = experiment_name.choice.get()
    if chosen_experiment_name is None or chosen_experiment_name == 'None':
        chosen_experiment_name = 'GenericTestExperiment'
    return ylm.db.models.ExperimentConfig.objects.get(name=chosen_experiment_name)

def ask_to_restart(experiment_name, scope_config):
    # Determine if the experiment has already been started?
    state_path = os.path.join(
        scope_config.local_storage_path, experiment_name,
        'SupportingFiles', f'{experiment_name}-state.json')
    if not os.path.exists(state_path):
        return False ## state file does not exist
    with open(state_path, 'r') as tmp:
        state = json.load(tmp)
    if state.get('completed_t', 0) == 0:
        return False ## No progress had been made on schedule
    q = AskYesNo(
        "Restart Experiment?",
        f'This experiment ({experiment_name}) has already been partially '
        'acquired on this instument. '
        'Would you like to resume the previous acquisition?')
    return q.response



if __name__ == '__main__':
    args = arg_parser.parse_args()
    from yeast_lifespan_machine.utils.logging import LifespanLogger
    from yeast_lifespan_machine.hardware_control import lifespan_machine_scope
    from yeast_lifespan_machine.hardware_control import microfluidics_controller
    from yeast_lifespan_machine.acquisition import experiment

    # `--mock_hardware` only affects scope/experiment selection here; the actual
    # driver mocking happens at import time from the MOCK_YLM_* env vars, which
    # bin/run.sh exports before Python starts.
    mock_hardware = args.mock_hardware
    mock_experiment = args.mock_experiment
    fully_offline = mock_hardware and mock_experiment

    # Always configure the Django ORM: even a mocked scope references
    # ylm.db.models (e.g. close_old_connections in fetch_channels). This only
    # sets Django up and opens no MySQL connection. When fully_offline, the
    # mocked config + mocked experiment ensure no queries are ever run.
    ylm.db.connect()

    logger = LifespanLogger()
    logger.log_to_stderr()
    ## Set logging level. Precedence: --log-level flag > YLM_LOG_LEVEL env > INFO.
    ##  - MESSAGES -- operator headlines + warnings/errors only
    ##  - INFO (default) -- adds per-cycle summaries (file saves/transfers, tasks, memory)
    ##  - DEBUG -- adds fine-grained before/after step traces; long log files
    ## ('MESSAGES' is the display name for the custom PRINT level.)
    _LOG_LEVELS = {
        'DEBUG': LifespanLogger.DEBUG,
        'INFO': LifespanLogger.INFO,
        'MESSAGES': LifespanLogger.PRINT,
        'PRINT': LifespanLogger.PRINT,
        'WARNING': LifespanLogger.WARNING,
        'ERROR': LifespanLogger.ERROR,
        'CRITICAL': LifespanLogger.CRITICAL,
    }
    log_level_name = (args.log_level or os.getenv('YLM_LOG_LEVEL', 'INFO')).upper()
    logger.set_level(_LOG_LEVELS.get(log_level_name, LifespanLogger.INFO))

    ScopeClass = lifespan_machine_scope.LifespanMachineMicroscope

    if fully_offline:
        # No database at all: mocked scope + mocked experiment, with local
        # storage paths so it runs off a real instrument (e.g. on a mac).
        scope_config = lifespan_machine_scope.mocked_config
        scope_config.microfluidicscontrollerconfig = microfluidics_controller.DefaultMicroFluidicsConfiguration
        scope_config.local_storage_path = config.acq_demo_storage()
        scope_config.network_storage_mount_point = config.acq_demo_net_storage()
        additional_config = json.loads(scope_config.additional_configuration)
        additional_config['hw_autofocus'] = {'type': 'purefocus850', 'which_port':'COM4'}
        scope_config.additional_configuration = json.dumps(additional_config)
        exp_config = experiment.MockedExperimentConfig()
    else:
        # Mocked hardware still uses the database, keyed to a scope named by
        # YLM_ACQ_SCOPE (defaults to the seeded demo scope "DEMO_YLM", matching
        # the web acquisition demo); otherwise use the real scope for this
        # computer. bin/run.sh --mock_hardware sets YLM_ACQ_SCOPE + the local DB
        # env so this points at the publication MySQL.
        if mock_hardware:
            scope_name = os.getenv('YLM_ACQ_SCOPE', 'DEMO_YLM')
        else:
            scope_name = os.getenv('COMPUTERNAME')
        scope_config = lifespan_machine_scope.get_scope_config_from_database(scope_name)
        # For the mocked demo, always write under the repo data/ folder (or
        # YLM_ACQ_STORAGE); the demo scope's DB path may be a container path.
        # Real instruments keep their own DB storage path. (In-memory only.)
        if mock_hardware:
            scope_config.local_storage_path = config.acq_demo_storage()
            scope_config.network_storage_mount_point = config.acq_demo_net_storage()
        if mock_experiment:
            exp_config = experiment.MockedExperimentConfig()
        else:
            exp_config = choose_from_available_experiments(
                computer_name=scope_name, scope_config=scope_config)

    scope = ScopeClass(scope_config)
    scope.set_imaging_channel('BF')
    exp = experiment.YlmExperiment(scope, exp_config)
    try:
        exp.device = experiment.positions.loader(
            os.path.join(exp.experiment_folder, 'device.pkl'),
            scope=exp.scope
        )
    except FileNotFoundError:
        pass
    except:
        raise UserWarning('Unable to load device.pkl. Is it corrupted (delete it)')
    logger.log_to_file(
        os.path.join(
            exp.experiment_folder,
            f'{exp.configuration.name}_{datetime.datetime.now().strftime("%Y%m%d_%H%M")}_log.txt'
        )
    )
    ylm_gui = MainYlmGui(exp)
