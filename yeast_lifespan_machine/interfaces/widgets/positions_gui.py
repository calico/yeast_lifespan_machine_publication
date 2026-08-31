import os
import sys

import tkinter as tk
from tkinter import messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk

from yeast_lifespan_machine.utils.logging import LifespanLogger
from yeast_lifespan_machine.utils import concurrency_tools as ct
from yeast_lifespan_machine.acquisition.positions import UPSTREAM_OF_BARRIER_RELATIVE_TO_MARKER

logger = LifespanLogger()

if sys.platform == 'darwin':
    LEFT_CLICK = '<Button-1>'
    MIDDLE_CLICK = '<Button-3>'
    RIGHT_CLICK = '<Button-2>'
elif sys.platform == 'win32':
    LEFT_CLICK = '<Button-1>'
    MIDDLE_CLICK = '<Button-2>'
    RIGHT_CLICK = '<Button-3>'


class YlmPositioningWindow(object):
    def __init__(self, parent, frame=None):
        self.main = parent # Easier for me to keep track of main window
        if frame is None:
            x = parent.master.winfo_rootx()
            y = parent.master.winfo_rooty()
            height = parent.master.winfo_height()
            # self.window.geometry('700x100')
            geometry = "700x100+%d+%d" % (x,y+height)
            self.window = tk.Toplevel(master=parent.master)
            self.window.title('Device Positioning Window')
            self.window.geometry(geometry)
            self.frame = tk.Frame(self.window)
            self.frame.grid(sticky='news')
        else:
            self.frame = frame
        self.title_frame = tk.Frame(
            self.frame, background=self.frame.config()['background'][-1])
        self.button_frame = tk.Frame(
            self.frame, background=self.frame.config()['background'][-1])
        self.title_frame.grid(sticky='ew')
        self.button_frame.grid(sticky='sew')
        title = tk.Label(self.title_frame, text='Device Positioning',
                         background=self.frame.config()['background'][-1])
        title.grid(sticky='ew')

        self._configure_buttons()
        return None

    def _configure_buttons(self):
        ##########################################
        ## Generate TK labels/variables/buttons ##
        ##########################################
        bg = self.button_frame.config()['background'][-1]
        self.marker_x_label = tk.Label(master=self.button_frame, bg=bg, text='X:')
        self.marker_y_label = tk.Label(master=self.button_frame, bg=bg, text='Y:')
        self.marker_z_label = tk.Label(master=self.button_frame, bg=bg, text='Z:')
        self.origin_label = tk.Label(master=self.button_frame, bg=bg,
                                     text='Origin:', justify=tk.LEFT)
        self.origin_x_var = tk.StringVar(master=self.button_frame)
        self.origin_y_var = tk.StringVar(master=self.button_frame)
        self.origin_z_var = tk.StringVar(master=self.button_frame)
        self.origin_x_entry = tk.Entry(
            master=self.button_frame,
            width=8,
            textvariable=self.origin_x_var)
        self.origin_y_entry = tk.Entry(
            master=self.button_frame,
            width=8,
            textvariable=self.origin_y_var)
        self.origin_z_entry = tk.Entry(
            master=self.button_frame,
            width=8,
            textvariable=self.origin_z_var)
        self.set_origin_button = tk.Button(
            master=self.button_frame,
            width=18,
            text='Set Origin',
            command=self.set_origin_action)
        self.goto_origin_button = tk.Button(
            master=self.button_frame,
            width=18,
            text='Go To Origin',
            command=self.goto_origin_action)
        self.second_position_label = tk.Label(
            master=self.button_frame, bg=bg,
            text='Second Marker:', justify=tk.LEFT)
        self.second_position_x_var = tk.StringVar(master=self.frame)
        self.second_position_y_var = tk.StringVar(master=self.frame)
        self.second_position_z_var = tk.StringVar(master=self.frame)
        self.second_position_x_entry = tk.Entry(
            master=self.button_frame,
            width=8,
            textvariable=self.second_position_x_var)
        self.second_position_y_entry = tk.Entry(
            master=self.button_frame,
            width=8,
            textvariable=self.second_position_y_var)
        self.second_position_z_entry = tk.Entry(
            master=self.button_frame,
            width=8,
            textvariable=self.second_position_z_var)
        self.set_second_position_button = tk.Button(
            master=self.button_frame,
            width=18,
            text='Set Second Reference',
            command=self.set_second_position_action)
        self.goto_second_position_button = tk.Button(
            master=self.button_frame,
            width=18,
            text='Go To Second Reference',
            command=self.goto_second_position_action)
        ##########################################
        ## Place buttons/labels/entries in grid ##
        ##########################################
        # Header row
        self.marker_x_label.grid(row=0, column=1)
        self.marker_y_label.grid(row=0, column=2)
        self.marker_z_label.grid(row=0, column=3)
        # Origin row
        self.origin_label.grid(row=1, column=0, sticky='ew')
        self.origin_x_entry.grid(row=1, column=1)
        self.origin_y_entry.grid(row=1, column=2)
        self.origin_z_entry.grid(row=1, column=3)
        self.set_origin_button.grid(row=1, column=4)
        self.goto_origin_button.grid(row=1, column=5)
        # Second position row
        self.second_position_label.grid(row=2, column=0, sticky='ew')
        self.second_position_x_entry.grid(row=2, column=1)
        self.second_position_y_entry.grid(row=2, column=2)
        self.second_position_z_entry.grid(row=2, column=3)
        self.set_second_position_button.grid(row=2, column=4)
        self.goto_second_position_button.grid(row=2, column=5)
        self._initialize_variables()
        return None

    ####################
    ## Button Actions ##
    ####################
    def set_origin_action(self):
        refine = messagebox.askyesnocancel(
            title='Refine marker position?',
            message='Do you want to refine the position that you set '
                    'against a stored template image?'
        )
        if refine is None:
            return
        self.main.experiment.device.set_origin(refine)
        # self.main.experiment.save_current_state() # TODO?
        if refine:
            z = 0 if getattr(self.main.experiment.scope, 'hw_autofocus', None) is None else None
            self.main.experiment.device.origin.move_relative_to_channel_marker(x=0, y=0, z=z)
        self.origin_x_var.set(self.main.experiment.scope.stage.pos_um['x'])
        self.origin_y_var.set(self.main.experiment.scope.stage.pos_um['y'])
        self.origin_z_var.set(self.main.experiment.scope.stage.pos_um['z'])
        logger.print('Origin has been defined')
        self.main.origin_defined = True
        # self.main.experiment.save_current_state() # TODO?
        return None

    def goto_origin_action(self):
        z = 0 if getattr(self.main.experiment.scope, 'hw_autofocus', None) is None else None
        ct.ResultThread(
            target=self.main.experiment.device.origin.move_relative_to_channel_marker,
            kwargs=dict(x=0, y=0, z=z, blocking=False)
        ).start()
        return None

    def set_second_position_action(self):
        refine = messagebox.askyesnocancel(
            title='Refine marker position?',
            message='Do you want to refine the position that you set '
                    'against a stored template image?'
        )
        if refine is None:
            return
        self.main.experiment.device.set_second_reference(refine)
        if refine:
            z = 0 if getattr(self.main.experiment.scope, 'hw_autofocus', None) is None else None
            self.main.experiment.device.second_reference.move_relative_to_channel_marker(x=0, y=0, z=z)

        self.second_position_x_var.set(
            self.main.experiment.scope.stage.pos_um['x'])
        self.second_position_y_var.set(
            self.main.experiment.scope.stage.pos_um['y'])
        self.second_position_z_var.set(
            self.main.experiment.scope.stage.pos_um['z'])
        logger.print('Second reference has been defined')

        return None

    def goto_second_position_action(self):
        z = 0 if getattr(self.main.experiment.scope, 'hw_autofocus', None) is None else None
        ct.ResultThread(
            target=self.main.experiment.device.second_reference.move_relative_to_channel_marker,
            kwargs=dict(x=0, y=0, z=z, blocking=False)
        ).start()
        return None

    def _initialize_variables(self):
        o = self.main.experiment.device.origin
        loc = o.location if o is not None else {}
        self.origin_x_var.set(loc.get('x', 0))
        self.origin_y_var.set(loc.get('y', 0))
        self.origin_z_var.set(loc.get('z', 0))
        if o is not None:
            self.main.origin_defined = True
        s = self.main.experiment.device.second_reference
        loc = s.location if s is not None else {}
        self.second_position_x_var.set(loc.get('x'))
        self.second_position_y_var.set(loc.get('y'))
        self.second_position_z_var.set(loc.get('z'))

class YlmPositionsGui(object):
    def __init__(self, parent=None, experiment=None, frame=None, n_channels=24):
        self.experiment = experiment
        self.n_channels = n_channels
        self.is_master = False if parent else True
        self.parent = parent
        self.master = parent.master if parent else tk.Tk()
        if frame is None:
            self.window = tk.Toplevel(self.master)
            self.window.title('YLM Positions')
            self.frame = tk.Frame(master=self.window)
            self.frame.grid(sticky='news')
        else:
            self.frame = frame
        self.title_frame = tk.Frame(
            self.frame, background=self.frame.config()['background'][-1])
        self.button_frame = tk.Frame(
            self.frame, background=self.frame.config()['background'][-1])
        self.title_frame.grid(sticky='')
        self.button_frame.columnconfigure(0, weight=1)
        self.button_frame.grid(sticky='')
        title = tk.Label(self.title_frame, text='Imaging Positions',
                         background=self.frame.config()['background'][-1])
        title.grid(sticky='ew')
        self.master.update_idletasks()
        self.channel_button_widgets = []
        self._create_channel_buttons()
        if self.is_master:
            self.master.withdraw()
        if self.is_master:
            self.master.mainloop()

    def _create_channel_buttons(self):
        n_cols=6
        for channel in range(self.n_channels):
            r, c = channel//n_cols, channel%n_cols
            frame = tk.Frame(
                self.button_frame,
                background=self.button_frame.config()['background'][-1],
                relief='sunken',
                borderwidth=3)
            frame.grid(row=r, column=c)
            widget = ChannelPositions(
                parent=self,
                frame=frame,
                channel_idx=channel)
            self.channel_button_widgets.append(widget)
        self.monitor_channel_gui_buttons()

    def monitor_channel_gui_buttons(self):
        for widget in self.channel_button_widgets:
            widget.manage_channel_buttons()
        self.master.after(30, self.monitor_channel_gui_buttons)



class ChannelPositions(object):
    def __init__(self, parent=None, frame=None, channel_idx=0, n_positions=9,
                 n_columns=3):
        self.is_master = False if parent else True
        self.parent = parent
        self.master = parent.master if parent else tk.Tk()
        self.channel_idx = channel_idx
        self.n_positions = n_positions
        self.n_columns = n_columns
        if frame is None:
            self.window = tk.Toplevel(self.master)
            self.window.title('YLM Positions')
            self.frame = tk.Frame(master=self.window, background='green')
            self.frame.grid(sticky='news')
        else:
            self.frame = frame
        self.title_frame = tk.Frame(
            self.frame, background=self.frame.config()['background'][-1])
        self.button_frame = tk.Frame(
            self.frame, background=self.frame.config()['background'][-1])
        self.title_frame.grid(sticky='')
        self.button_frame.columnconfigure(0, weight=1)
        self.button_frame.grid(sticky='')
        title = tk.Label(self.title_frame, text=f'Channel{self.channel_idx+1:02d}',
                         background=self.frame.config()['background'][-1],
                         justify=tk.CENTER)
        title.grid(sticky='ew')
        self.master.update_idletasks()
        self.buttons = {}
        self.active_buttons = []
        self._create_buttons()
        if self.is_master:
            self.master.withdraw()
        if self.is_master:
            self.master.mainloop()

    def _create_buttons(self,
                        name_template='Channel-%02d_Position-%d'):
        self.marker_button = tk.Button(
            master=self.button_frame,
            text=f'Marker:{self.channel_idx+1}',
            fg='red', ## will be made red once button has coords
            )
        self.marker_button.grid(row=0, column=0, columnspan=self.n_columns,
                                sticky='news')
        self.marker_button.bind(
            LEFT_CLICK,
            lambda event: self._marker_on_left_click_disabled(event))
        self.marker_button.bind(
            RIGHT_CLICK,
            lambda event: self._marker_on_right_click(event))
        self.marker_button.active = False

        self.extra_buttons = {}
        for idx in range(3):
            extra_button = tk.Button(
                master=self.button_frame,
                text=f'U:{idx}',
                fg='red', ## will be made red once button has coords
            )
            extra_button.grid(
                row=1, column=idx, columnspan=1, sticky='news'
            )
            extra_button.bind(
                LEFT_CLICK,
                lambda event: self._extra_on_left_click_disabled(event, idx)
            )
            extra_button.active = False
            self.extra_buttons[idx] = extra_button

        for p in range(self.n_positions):
            r, c = (p//self.n_columns)+2, p%self.n_columns
            button = tk.Button(
                master=self.button_frame,
                text='%d' % (p),
                fg='red', ## will be made red once button has coords
                width=3)
            button.pos_idx = p
            button.bind(
                LEFT_CLICK,
                lambda event, pos_idx=p: self._on_left_click_disabled(event, pos_idx))
            button.bind(
                RIGHT_CLICK,
                lambda event, pos_idx=p: self._on_right_click(event, pos_idx))
            button.bind(
                MIDDLE_CLICK,
                lambda event, pos_idx=p: self._on_middle_click(event, pos_idx))
            button.grid(row=r, column=c)
            self.buttons[p] = [button, None]

    def _on_left_click(self, event, pos_idx):
        ''' Move Stage to saved position coord '''
        try:
            self.parent.experiment.device.channels[self.channel_idx].imaging_positions[pos_idx].move_to()
        except AttributeError:
            logger.warning('Cannot move stage (no stage connected)')
        return None

    def _on_left_click_disabled(self, event, pos_idx):
        ''' Move Stage to saved position coord '''
        logger.warning(f'No position recorded for {self.channel_idx}-{pos_idx}')
        logger.warning('  Set position by right-clicking or by running `Explore Device`')
        return None

    def _on_middle_click(self, event, pos_idx):
        ''' Delete from Imaging Positions '''
        if len(self.parent.experiment.device.channels[self.channel_idx].imaging_positions) == 0:
            return
        self.parent.experiment.device.channels[self.channel_idx].imaging_positions[pos_idx] = None
        logger.print(f'Removed {self.channel_idx}-{pos_idx}')
        return None

    def _on_right_click(self, event, pos_idx):
        ''' Save current location for this position. '''
        name = {self.channel_idx}-{pos_idx}
        logger.print(f'Set pos  {name}')
        if not messagebox.askyesno(
                title='Redifine Position?',
                message='Do you want to reset coordinates ' \
                         'for position %s' % name):
            return None
        current_loc_abs = dict(self.parent.experiment.scope.stage.get_position())
        ch = self.parent.experiment.device.channels[self.channel_idx]
        if ch is None:
            logger.print('Explore device first')
        marker_loc = ch.location
        current_loc_relative_to_marker = {
            a: current_loc_abs[a]-marker_loc[a] for a in ['x', 'y', 'z']
        }
        raise NotImplementedError('TODO: Im not done with this')
        # TODO save out positions?
        
        return None

    def _marker_on_left_click(self, event):
        ch = self.parent.experiment.device.channels[self.channel_idx]
        z = 0 if getattr(self.parent.experiment.scope, 'hw_autofocus', None) is None else None
        ch.move_relative_to_channel_marker(x=0, y=0, z=z)
        return None

    def _marker_on_left_click_disabled(self, event):
        logger.print('  Set position by right-clicking or by running `Explore Device`')
        return None

    def _extra_on_left_click(self, event, idx):
        x, y = UPSTREAM_OF_BARRIER_RELATIVE_TO_MARKER[idx]
        ch = self.parent.experiment.device.channels[self.channel_idx]
        ch.move_relative_to_channel_marker(x=-x, y=-y, z=0)
        return None

    def _extra_on_left_click_disabled(self, event, idx):
        logger.print('  Set position by right-clicking or by running `Explore Device`')
        return None

    def _marker_on_right_click(self, event):
        ''' Save current location for this marker. '''
        redefine = messagebox.askyesno(
            title='Redifine Maker Position?',
            message=f'Do you want to reset coordinates for Channel {self.channel_idx+1}'
        )
        if not redefine:
            return
        ch = self.parent.experiment.device.channels[self.channel_idx]
        current_loc_abs = dict(self.parent.experiment.scope.stage.get_position())
        ch.location = current_loc_abs
        return None

    def manage_channel_buttons(self):
        ## Manage marker button
        ch = self.parent.experiment.device.channels[self.channel_idx]
        if ch is not None:
            if not self.marker_button.active:
                self.marker_button.bind(
                    LEFT_CLICK,
                    lambda event: self._marker_on_left_click(event))
                self.marker_button.configure(fg='green')
                self.marker_button.active = True
            for idx in range(3):
                extra_button = self.extra_buttons[idx]
                if not extra_button.active:
                    extra_button.bind(
                        LEFT_CLICK,
                        lambda event: self._extra_on_left_click(event, idx))
                    extra_button.configure(fg='green')
                    extra_button.active = True
        else:
            if self.marker_button.active:
                self.marker_button.bind(
                    LEFT_CLICK,
                    lambda event: self._marker_on_left_click_disabled(event))
                self.marker_button.configure(fg='red')
                self.marker_button.active = False
            for idx in range(3):
                extra_button = self.extra_buttons[idx]
                if extra_button.active:
                    extra_button.bind(
                        LEFT_CLICK,
                        lambda event: self._extra_on_left_click_disabled(event, idx))
                    extra_button.configure(fg='red')
                    extra_button.active = False
        ## Manage position buttons
        if ch is None:
            return
        for pos_idx, (button, state) in self.buttons.items():
            ## position was added to imaging positions
            if pos_idx < len(ch.imaging_positions):
                if pos_idx not in self.active_buttons:
                    self.active_buttons.append(pos_idx)
                if state != 'ENABLED':
                    button.bind(
                        LEFT_CLICK,
                        lambda event, pos_idx=pos_idx: self._on_left_click(
                            event, pos_idx))
                    button.configure(fg='green')
                    self.buttons[pos_idx][1]='ENABLED'
            ## position was removed from image_positions
            elif pos_idx < len(ch.imaging_positions) \
                    and ch.imaging_positions[pos_idx] is None \
                    and pos_idx in self.active_buttons:
                if state != "DISABLED":
                    button.bind(
                        LEFT_CLICK,
                        lambda event, pos_idx=pos_idx: self._on_left_click_disabled(
                            event, pos_idx))
                    button.configure(fg='red')
                    self.buttons[pos_idx][1]='DISABLED'
                self.active_buttons.pop(self.active_buttons.index(pos_idx))
        return None
    

class YlmDeviceMap:
    def __init__(self, parent=None, experiment=None, frame=None):
        self.experiment = experiment
        self.is_master = False if parent else True
        self.last_logged_psi = [0, 0, 0, 0]
        self.parent = parent
        self.main = tk.Tk() if parent is None else parent.master
        if frame is None:
            self.window = tk.Toplevel(self.main)
            self.window.title('Device Map')
            self.frame = tk.Frame(master=self.window, background='green')
            self.frame.pack(fill='both', expand=True)
            self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        else:
            self.frame = frame
        self._update_thread = None
        fig, ax = self.experiment.device.plot_channels()
        self.canvas = FigureCanvasTkAgg(fig, master=self.frame)   
        self.canvas.draw() 
        self.canvas.get_tk_widget().pack(fill='both', expand=True) 
        # creating the Matplotlib toolbar
        toolbar_frame = tk.Frame(self.frame)
        toolbar_frame.pack(fill='both', expand=True)
        toolbar = NavigationToolbar2Tk( self.canvas, toolbar_frame)
        toolbar.update() 
        self.canvas.callbacks.connect('button_press_event', self.callback)
        self.crosshair_x = ax.axvline(
            self.experiment.scope.stage.pos_um['x']
        )
        self.crosshair_y = ax.axhline(
            self.experiment.scope.stage.pos_um['y']
        )
        self.fig = fig
        self.ax = ax
        self.main.after(100, self.update_stage_position_crosshair)

    def update_stage_position_crosshair(self):
        def f():
            pos = self.experiment.scope.stage.get_position()
            self.crosshair_x.set_xdata([pos['x']])
            self.crosshair_y.set_ydata([pos['y']])
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
        if self._update_thread is None:
            self._update_thread = ct.ResultThread(target=f).start()
        if not self._update_thread.is_alive():
            self._update_thread.get_result(timeout=1)
            self._update_thread = ct.ResultThread(target=f).start()
        interval = 1000 if getattr(self.experiment, 'running', False) else 250  
        self.main.after(interval, self.update_stage_position_crosshair)

    def on_closing(self):
        if self.is_master:
            self.main.destroy()
        else:
            if hasattr(self, 'window'):
                self.window.destroy()

    def callback(self, event):
        if event.xdata is None and event.ydata is None:
            return 
        if any(self.experiment.scope.stage._moving.values()):
            self.experiment.scope.stage.finish_moving()
        self.experiment.scope.stage.move(x_um=event.xdata, y_um=event.ydata, blocking=False)
        

if __name__ == '__main__':
    # ChannelPositions()
    # if tk is None:
    #     import tkinter as tk
    #     from tkinter import messagebox
    # YlmPositionsGui()
    from yeast_lifespan_machine.hardware_control import lifespan_machine_scope
    from yeast_lifespan_machine.hardware_control import microfluidics_controller
    from yeast_lifespan_machine.acquisition import positions
    from yeast_lifespan_machine.acquisition.positions import * ## need this to unpickle the device file
    import json
    import datetime

    if os.name ==  'posix': # we are on a mac
        scope_config = lifespan_machine_scope.mocked_config
        scope_config.microfluidicscontrollerconfig = microfluidics_controller.DefaultMicroFluidicsConfiguration
        from yeast_lifespan_machine.utils import config as _config
        scope_config.local_storage_path = _config.acq_demo_storage()
        scope_config.network_storage_mount_point = _config.acq_demo_net_storage()
        ScopeClass = lifespan_machine_scope.FastScope
        # ScopeClass = lifespan_machine_scope.LifespanMachineMicroscope

    else:
        scope_config = lifespan_machine_scope.get_scope_config_from_database('YLM1-Green')
        ScopeClass = lifespan_machine_scope.LifespanMachineMicroscope

    ## manipulating config
    additional_config = json.loads(scope_config.additional_configuration)
    additional_config['hw_autofocus'] = {'type': 'purefocus850', 'which_port':'COM4'}
    scope_config.additional_configuration = json.dumps(additional_config)
    # scope = lifespan_machine_scope.FastScope(scope_config)
    scope = ScopeClass(scope_config)
    scope.set_imaging_channel('BF')
    from yeast_lifespan_machine.acquisition import experiment
    exp_config = experiment.MockedExperimentConfig()
    e = experiment.YlmExperiment(scope, exp_config)
    e.device = positions.loader(
        os.path.join(e.experiment_folder, 'device.pkl'),
        scope=e.scope
    )
    logger.log_to_file(
        os.path.join(
            e.experiment_folder,
            f'{e.configuration.name}_{datetime.datetime.now().strftime("%Y%m%d_%H%M")}_log.txt'
        )
    )
    ylm_gui = YlmDeviceMap(experiment=e)
    ylm_gui.main.mainloop()