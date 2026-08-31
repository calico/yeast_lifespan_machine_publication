import os
import time

import tkinter as tk
from tkinter import messagebox
from yeast_lifespan_machine.utils.logging import LifespanLogger

logger = LifespanLogger()

class YlmMmGroupSelector(object):
    def __init__(self, parent=None, ylm_mm_scope_obj=None, frame=None):
        self.parent = parent
        if self.parent is None:
            self.master = tk.Tk()
            self.is_master = True
        else:
            self.master = parent.master
            self.is_master = False
        if frame is None:
            self.window = tk.Toplevel(self.master, width=20)
            self.window.title('YLM Channels')
            self.frame = tk.Frame(master=self.window, width=20)
            self.frame.grid(sticky='news')
        else:
            self.frame = frame
        self.scope = ylm_mm_scope_obj
        self._explore_groups()
        self._create_buttons()
        if self.is_master:
            self.master.mainloop()
        return None
    
    def fetch_and_update(self):
        self._explore_groups()
        self._update_config_choices()

    def _explore_groups(self):
        '''
        Explore all groups/configs that are avaiable and add them to a
        dictionary @ self.groups.
        '''
        self.groups={}
        if getattr(self.scope, 'type', 'ylm') == 'ylm':
            self.groups['Imaging Channels'] = []
            for c in list(self.scope.channels.keys()):
                self.groups['Imaging Channels'].append(c)
        else:
            for group in self.scope.mmc.getAvailableConfigGroups():
                if group not in self.groups:
                    self.groups[group]=[]
                for config in self.scope.mmc.getAvailableConfigs(group):
                    self.groups[group].append(config)

    def _create_buttons(self):
        group_choices = tuple(self.groups.keys())
        self.set_group_var = tk.StringVar(self.frame)
        self.set_group_var.set(group_choices[0])
        self.group_pulldown_menu = tk.OptionMenu(
            self.frame,
            self.set_group_var,
            *group_choices,
            command=self._update_config_choices)
        self.set_config_var = tk.StringVar(self.frame)
        if getattr(self.scope, 'type', 'ylm') == 'ylm':
            self.set_config_var.set(self.scope.current_imaging_channel)
        self.config_pulldown_menu = tk.OptionMenu(
            self.frame,
            self.set_config_var,
            *tuple([None, None]),
            command=None)
        self._update_config_choices()
        self.group_pulldown_menu.pack(fill='both', expand=True)
        self.config_pulldown_menu.pack(fill='both', expand=True)

    def _update_config_choices(self, group=None):
        ''' Callback action for self.group_pulldown_menu. Whenever a group
        is selected, this function will update the config choices for that
        group.'''
        set_group = self.set_group_var.get()
        config_choices = tuple(self.groups.get(set_group, []))
        menu = self.config_pulldown_menu['menu']
        menu.delete(0, 'end') ## clear the choices from previous group
        for config in config_choices:
            menu.add_command(
                label=config,
                command=lambda config_name=config: self.apply_configuration(config_name))
        return None

    def apply_configuration(self, config_name):
        self.set_config_var.set(config_name)
        logger.print('Applying %s | %s' % (self.set_group_var.get(),
                                    self.set_config_var.get()))
        try:
            if getattr(self.scope, 'type', 'ylm') == 'ylm':
                self.scope.set_imaging_channel(
                    imaging_channel_name=self.set_config_var.get())
            else:
                self.scope.set_group(
                    self.set_group_var.get(),
                    self.set_config_var.get())
        except:
            raise #TODO(nhthayer) Figure out which exception to catch.

class DevicePropertyExplorer(object):
    def __init__(self, parent=None, ylm_mm_scope_obj=None, window=None):
        self.parent = parent
        if self.parent is None:
            self.master = tk.Tk()
            self.is_master = True
        else:
            self.master = parent.master
            self.is_master = False
        if window is None:
            self.window = tk.Toplevel(self.master, width=20)
        else:
            self.window = window
        self.canvas = tk.Canvas(self.window)
        self.frame = tk.Frame(self.canvas)
        self.scrollbar = tk.Scrollbar(
            self.window,
            orient=tk.VERTICAL,
            command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.scrollbar.set)
        def configure_canvas(event):
            self.canvas.configure(
                scrollregion=self.canvas.bbox("all"),
                width=600,
                height=800)
        self.scrollbar.pack(side='right', fill='y')
        self.canvas.pack(side='left')
        self.canvas.create_window((0,0), window=self.frame, anchor='nw')
        self.frame.bind("<Configure>", configure_canvas)
        self.scope = ylm_mm_scope_obj
        self._explore_device_properties()
        self._create_buttons()
        if self.is_master:
            self.master.mainloop()

    def _explore_device_properties(self):
        self.device_characteristics = {}
        self.current_settings = {}
        for dev in self.scope.mmc.getLoadedDevices():
            if dev not in self.device_characteristics:
                self.device_characteristics[dev] = {}
            props = self.scope.mmc.getDevicePropertyNames(dev)
            for prop in props:
                if self.scope.mmc.isPropertyReadOnly(dev, prop):
                    continue
                self.device_characteristics[dev][prop] = [
                    self.scope.get_prop_type(dev, prop)]
                if self.scope.mmc.hasPropertyLimits(dev, prop):
                    self.device_characteristics[dev][prop].append(True)
                    low = self.scope.mmc.getPropertyLowerLimit(dev, prop)
                    high = self.scope.mmc.getPropertyUpperLimit(dev, prop)
                    self.device_characteristics[dev][prop].append(
                        (low, high))
                else:
                    self.device_characteristics[dev][prop].append(False)
                    allowed = self.scope.mmc.getAllowedPropertyValues(dev, prop)
                    self.device_characteristics[dev][prop].append(
                        allowed)
                current_value = self.scope.mmc.getProperty(dev, prop)
                self.device_characteristics[dev][prop].append(current_value)
                self.current_settings[(dev, prop)] = current_value

    def _apply_settings(self):
        for (dev, prop), var in self.setting_variables.items():
            try:
                value_to_apply = var.get()
            except tk.TclError as e:
                logger.warning('Invalid entry for %s-%s' % (dev, prop))
                logger.warning('  >', e)
                continue
            to_change = False
            if self.device_characteristics[dev][prop][0] is str:
                to_change = self.current_settings[(dev, prop)] != value_to_apply
            elif self.device_characteristics[dev][prop][0] is int:
                to_change = int(self.current_settings[(dev, prop)]) != int(value_to_apply)
            elif self.device_characteristics[dev][prop][0] is float:
                to_change = abs(float(self.current_settings[(dev, prop)]) - float(value_to_apply)) > .001
            if to_change:
                logger.info('Will try to change %s-%s to %s (from %s)' % (
                    dev, prop, value_to_apply, self.current_settings[(dev, prop)]))
                if hasattr(self.scope, '_property_changer'):
                    ## Use fancier property changer
                    self.scope._property_changer(dev, prop, value_to_apply, blocking=True)
                else: ## Use mmc property changer
                    try:
                        self.scope.mmc.setProperty(dev, prop, value_to_apply)
                    except: ## Do something useful here
                        messagebox.showwarning(
                            title='Error Applying Setting',
                            message='Cannot set %s-%s to %s' % (
                                dev, prop, value_to_apply))
                        raise
        time.sleep(1)
        self._refresh_settings()
        return None

    def _refresh_settings(self):
        for widget in self.frame.winfo_children():
            widget.destroy()
        self._explore_device_properties()
        self._create_buttons()

    def _create_buttons(self):
        count = 0
        self.setting_variables = {}
        self.refresh_button = tk.Button(
            master=self.frame,
            text='Refresh',
            command=self._refresh_settings)
        self.apply_button = tk.Button(
            master=self.frame,
            text='Apply',
            command=self._apply_settings)
        self.apply_button.grid(row=0, column=0, sticky='news')
        self.refresh_button.grid(row=0, column=2 , sticky='news')
        for dev in sorted(self.device_characteristics.keys()):
            for prop in self.device_characteristics[dev].keys():
                count += 1
                prop_type = self.device_characteristics[dev][prop][0]
                has_limits = self.device_characteristics[dev][prop][1]
                options = self.device_characteristics[dev][prop][2]
                current = self.device_characteristics[dev][prop][3]
                dev_label = tk.Label(self.frame, text=dev, anchor='w',
                                     width=10, justify=tk.LEFT)
                prop_label = tk.Label(self.frame, text=prop, anchor='w',
                                      width=20, justify=tk.LEFT)
                dev_label.grid(row=count, column=0, sticky='w')
                prop_label.grid(row=count, column=1, sticky='w')
                if prop_type is float and has_limits:
                    setting = tk.StringVar()
                    setting_slider = tk.Scale(
                        self.frame,
                        from_=options[0],
                        to=options[1],
                        orient=tk.HORIZONTAL,
                        variable=setting,
                        resolution=0.01)
                    setting_slider.grid(row=count, column=2, sticky='ew')
                elif prop_type is int and has_limits:
                    setting = tk.IntVar()
                    setting_slider = tk.Scale(
                        self.frame,
                        from_=options[0],
                        to=options[1],
                        variable=setting,
                        orient=tk.HORIZONTAL)
                    setting_slider.grid(row=count, column=2, sticky='ew')
                elif len(options)==0:
                    if prop_type is int:
                        setting = tk.IntVar()
                    else:
                        setting = tk.StringVar()
                    setting_entry = tk.Entry(
                        self.frame,
                        textvariable=setting)
                    setting_entry.grid(row=count, column=2, sticky='ew')
                else:
                    if prop_type is int:
                        setting = tk.IntVar()
                    else:
                        setting = tk.StringVar()
                    setting.set(options[0])
                    setting_choice = tk.OptionMenu(
                        self.frame,
                        setting,
                        *options)
                    setting_choice.grid(row=count, column=2, sticky='ew')
                setting.set(current)
                self.setting_variables[(dev, prop)] = setting

class DummyScope(object):
    def set_group(self, x, y):
        return None
    def get_prop_type(self,devlabel, prop):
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

class SerialCommandButtons(object):
    def __init__(self, parent=None, ylm_mm_scope_obj=None, frame=None,
                 resnap_reference_image = True, serial_port_commands = {}):
        self.parent = parent
        self.resnap_reference_image = resnap_reference_image #
        if self.parent is None:
            self.master = tk.Tk()
            self.is_master = True
        else:
            self.master = parent.master
            self.is_master = False
        if frame is None:
            self.window = tk.Toplevel(self.master, width=20)
            self.window.title('YLM Channels')
            self.frame = tk.Frame(master=self.window, bg='green')
            self.frame.grid(sticky='news')
        else:
            self.frame = frame
        self.scope = ylm_mm_scope_obj
        self.serial_port_commands = serial_port_commands
        self.title_frame = tk.Frame(
            master=self.frame,
            background=self.frame.config()['background'][-1],
            relief='sunken',
            borderwidth=3)
        self.button_frame = tk.Frame(
            master=self.frame,
            background=self.frame.config()['background'][-1],
            relief='sunken',
            borderwidth=3)
        self.title_frame.grid(row=0, column=0, sticky='news')
        self.button_frame.grid(row=1, column=0, sticky='news')
        self.title_label = tk.Label(
            master=self.title_frame,
            text='===Scope Actions===',
            background=self.frame.config()['background'][-1])
        self.title_label.grid(row=0, column=0, sticky='news')
        self._create_buttons()
        if self.is_master:
            self.master.mainloop()
        return None

    def _create_buttons(self):
        n_cols = 2
        for index, (button_label, (p, c, t)) in enumerate(self.serial_port_commands.items()):
            row, col = index//n_cols, index%n_cols
            button = tk.Button(
                self.button_frame,
                text=button_label,
                command=lambda
                    port=p, command=c, terminator=t: self._button_callback(
                        port, command, terminator))
            button.grid(row=row, column=col)
        if hasattr(self.scope, '_set_afc_offset'):
            index += 1
            row, col = index//n_cols, index%n_cols
            button = tk.Button(
                self.button_frame,
                text='Set AFC offset',
                command=self.parent.experiment._set_afc_offset)
            button.grid(row=row, column=col)
        if self.resnap_reference_image:
            index += 1
            row, col = index//n_cols, index%n_cols
            button = tk.Button(
                self.button_frame,
                text='Snap Reference Image',
                command=self._reset_reference_image)
            button.grid(row=row, column=col)

        return None

    def _button_callback(self, port, command, terminator):
        '''
        args:
            > port <str> | serial port to send command to
            > command <str> | command to send to serial port, not including terminator
            > terminatotr <str> | the terminator for this serial port
        '''
        self.scope.mmc.setSerialPortCommand(port, command, terminator)

    def _reset_reference_image(self):
        reference_image_name = os.path.join(
            self.parent.experiment.positions.supporting_data_dir,
            'reference_image_used.tif')
        snapped_image = self.scope.snap(image_name=reference_image_name,
                                        return_image=True).squeeze()
        self.parent.experiment.positions.reference_image = snapped_image
        return None

if __name__ == '__main__':
    mmdir = '/path/to/mmanager/ImageJ'
    import os
    import sys
    sys.path.append(mmdir)
    import MMCorePy
    scope = DummyScope()
    scope.mmc = MMCorePy.CMMCore()
    scope.mmc.loadSystemConfiguration(os.path.join(mmdir, 'MMConfig_demo.cfg'))
    # DevicePropertyExplorer(ylm_mm_scope_obj=scope)
    serial_command_definitions = {
        'Turn On Joystick' : ("COM15", "HIN 1 1 2 1", "\n"),
        'Turn Off Joystick' : ("COM15", "HIN 1 0 2 0", "\n")}
    YlmMmGroupSelector(ylm_mm_scope_obj=scope)
    SerialCommandButtons(
        ylm_mm_scope_obj=scope,
        serial_port_commands=serial_command_definitions)
    DevicePropertyExplorer(ylm_mm_scope_obj=scope)
