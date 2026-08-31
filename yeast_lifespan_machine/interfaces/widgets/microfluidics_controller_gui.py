import tkinter as tk
from tkinter import messagebox
from tkinter import ttk


from yeast_lifespan_machine.hardware_control import microfluidics_controller
try:
    Spinbox = ttk.Spinbox
except AttributeError:
    class Spinbox(ttk.Entry):
        def __init__(self, master=None, **kw):

            ttk.Entry.__init__(self, master, "ttk::spinbox", **kw)
        def set(self, value):
            self.tk.call(self._w, "set", value)

class MicrofluidicControllerGui(object):
    def __init__(self, parent=None, controller=None,
                 experiment=None, frame=None):
        self.controller = controller
        self.experiment = experiment
        self.is_master = False if parent else True
        self.last_logged_psi = [0, 0, 0, 0]
        self.main = parent if parent else tk.Tk()
        if frame is None:
            self.window = tk.Toplevel(self.main)
            self.window.title('MicrofluidicsController')
            self.frame = tk.Frame(master=self.window, background='green')
            self.frame.grid(sticky='news')
            self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        else:
            self.frame = frame

        self.title_frame = tk.Frame(
            self.frame, background=self.frame.config()['background'][-1])
        self.button_frame = tk.Frame(
            self.frame, background=self.frame.config()['background'][-1])
        self.title_frame.grid(sticky='ew')
        self.button_frame.columnconfigure(0, weight=1)
        self.button_frame.grid(sticky='sew')
        title = tk.Label(self.title_frame, text='Microfluidics Controller',
                         background=self.frame.config()['background'][-1])
        title.grid(sticky='ew')
        self.main.update_idletasks()
        if self.is_master:
            self.main.withdraw()
        self._make_defined_state_buttons()
        self._make_defined_regulator_state_buttons()
        self._make_valve_buttons()
        self._make_regulator_buttons()
        self._check_pressure_to_log()
        self._make_start_cycle_buttons()
        self.main.after(20, self._check_hardware)
        if self.is_master:
            self.main.mainloop()

    def _make_defined_state_buttons(self):
        self.named_states_frame = tk.Frame(
            self.button_frame,
            height=230,
            width=50,
            padx=3,
            background=self.button_frame.config()['background'][-1])
        self.named_states_frame.grid(column=0, sticky='ns')
        title = tk.Label(self.named_states_frame, text='Configured States:',
                         bg=self.named_states_frame.config()['background'][-1])
        title.grid(row=0, sticky='ew')
        self.named_state_buttons = []
        self.states = []
        states = getattr(self.controller, 'named_valve_states', {})
        for i, state in enumerate(sorted(states)):
            self.states.append(state)
            button = tk.Button(
                master=self.named_states_frame,
                text=state,
                fg='gray',
                command=lambda i=i: self._apply_state_action(i))
            button.grid(row=i+1, stick='ew')
            self.named_state_buttons.append(button)

    def _make_start_cycle_buttons(self):
        self.cycle_frame = tk.Frame(
            self.button_frame,
            height=230,
            width=50,
            padx=3,
            background=self.button_frame.config()['background'][-1])
        self.cycle_frame.grid(column=2, sticky='nws', row=0)
        title = tk.Label(self.cycle_frame, text='Cycle States:',
                            bg=self.cycle_frame.config()['background'][-1])
        title.grid(row=0, sticky='ew')
        ## create a checkbox for each state
        self.cycle_checkbox_vars = {}
        self.cycle_checkboxes = []
        for i, state in enumerate(self.controller.named_valve_states.keys()):
            var = tk.IntVar()
            checkbox = tk.Checkbutton(
                master=self.cycle_frame,
                text=state,
                variable=var,
                bg=self.cycle_frame.config()['background'][-1])
            checkbox.grid(row=i+1, sticky='w')
            self.cycle_checkboxes.append(checkbox)
            self.cycle_checkbox_vars[state] = var
        button = tk.Button(
            master=self.cycle_frame,
            text='Start Cycle',
            command=self._start_cycle_callback)
        button.grid(row=len(self.cycle_checkbox_vars)+1, sticky='ew')
        self.toggle_cycle_button = button
        ## Add a number entry box from 1-20 to represent the switching frequency
        self.cycle_frequency = tk.StringVar()
        self.cycle_frequency.set('1')
        self.cycle_frequency_entry = tk.Entry(
            master=self.cycle_frame,
            textvariable=self.cycle_frequency)
        self.cycle_frequency_entry.grid(row=len(self.cycle_checkbox_vars)+2, sticky='ew')
        self.cycle_frequency_label = tk.Label(
            master=self.cycle_frame,
            text='Frequency (Hz):',
            bg=self.cycle_frame.config()['background'][-1])
        self.cycle_frequency_label.grid(row=len(self.cycle_checkbox_vars)+3, sticky='ew')
         

    def _start_cycle_callback(self, *args):
        selected_states = [state for state, var in self.cycle_checkbox_vars.items() if var.get() == 1]
        if not selected_states:
            return
        ## Get the frequency
        frequency = self.cycle_frequency.get()
        try:
            frequency = float(frequency)
            assert frequency > 0
            assert frequency <= 20
        except:
            ## Create a popup to alert the user of the error
            messagebox.showwarning(
                'Invalid Frequency',
                'Frequency must be a number between 0 and 20'
            )
            return
        ## start cycle
        self.controller.start_run_duty_cycle(selected_states, [1/frequency]*len(selected_states))
        ## Disable the checkboxes
        for checkbox in self.cycle_checkboxes:
            checkbox.config(state='disabled')
        ## update button to stop cycle
        self.toggle_cycle_button.config(text='Stop Cycle', command=self._stop_cycle_callback)
        ## disable the named state buttons
        for button in self.named_state_buttons:
            button.config(state='disabled')
        ## disable the valve buttons
        for button in self.valve_buttons:
            button.config(state='disabled')
        
    
    def _stop_cycle_callback(self, *args):
        selected_states = [state for state, var in self.cycle_checkbox_vars.items() if var.get() == 1]
        ## stop cycle
        self.controller.stop_run_duty_cycle()
        ## enable the checkboxes
        for checkbox in self.cycle_checkboxes:
            checkbox.config(state='normal')
        ## update button to start cycle
        self.toggle_cycle_button.config(text='Start Cycle', command=self._start_cycle_callback)
        ## enable the named state buttons
        for button in self.named_state_buttons:
            button.config(state='normal')
        ## enable the valve buttons
        for button in self.valve_buttons:
            button.config(state='normal')

    def _make_defined_regulator_state_buttons(self):
        self.named_regulator_states_frame = tk.Frame(
            self.button_frame,
            height=230,
            width=50,
            padx=3,
            background=self.button_frame.config()['background'][-1])
        self.named_regulator_states_frame.grid(column=1, sticky='ns', row=1)
        title = tk.Label(self.named_regulator_states_frame, text='Configured Regulator States:',
                         bg=self.named_regulator_states_frame.config()['background'][-1])
        title.grid(row=0, sticky='ew')
        self.named_regulator_state_buttons = []
        self.regulator_states = []
        states = getattr(self.controller, 'named_regulator_states', {})
        for i, state in enumerate(states):
            self.regulator_states.append(state)
            button = tk.Button(
                master=self.named_regulator_states_frame,
                text=state.replace('_', ' '),
                fg='gray',
                command=lambda i=i: self._apply_regulator_state_actions(i))
            button.grid(row=i+1, stick='ew')
            self.named_regulator_state_buttons.append(button)

    def _apply_state_action(self, button_index):
        state_name = self.states[button_index]
        self.controller.set_valve_configuration(state_name)
        if self.experiment is not None:
            self.experiment.broadcast(
                'Microfluidics controller set to `%s`' % state_name)
        for b, button in enumerate(self.named_state_buttons):
            if b == button_index:
                button.config(fg='black')
            else:
                button.config(fg='gray')
        self._update_valve_buttons()

    def _apply_regulator_state_actions(self, button_index):
        state_name = self.regulator_states[button_index]
        self.controller.set_regulator_configuration(state_name)
        if self.experiment is not None:
            self.experiment.broadcast(
                'Microfluidics controller regulators set to `%s`' % state_name)
        for b, button in enumerate(self.named_regulator_state_buttons):
            if b == button_index:
                button.config(fg='black')
            else:
                button.config(fg='gray')

    def _make_valve_buttons(self):
        self.valve_button_frame = tk.Frame(
            self.button_frame,
            height=230,
            width=100,
            padx=3,
            background=self.button_frame.config()['background'][-1])
        self.valve_button_frame.grid(column=1, row=0, sticky='ns')
        title = tk.Label(self.valve_button_frame,
                         text='Valves:',
                         bg=self.valve_button_frame.config()['background'][-1])
        title.grid(row=0, sticky='new')
        valve_name_list = ['' for v in range(
            len(self.controller.valve_controller.valve_states))]
        for k, v in self.controller.valve_controller.valve_names.items():
            valve_name_list[v] = k
        self.valve_buttons = []
        for v in range(len(self.controller.valve_controller.valve_states)):
            button = tk.Button(
                master=self.valve_button_frame,
                text='v%d-%s' % (v, valve_name_list[v]),
                fg='green' if self.controller.valve_controller.valve_states[v] \
                    == 'OPEN' else 'red',
                command=lambda v=v: self._toggle_valve_action(v),
                width=8)
            button.grid(row=v+1, sticky='ew')
            self.valve_buttons.append(button)

    def _toggle_valve_action(self, valve_index):
        current_state = self.controller.valve_controller.valve_states[
            valve_index]
        new_state = 'OPEN' if current_state == 'CLOSED' else 'CLOSED'
        self.controller.valve_controller.set_valve(valve_index, new_state)
        if self.experiment is not None:
            self.experiment.broadcast(
                'Valve%d set to %s' % (valve_index, new_state))
        self._update_valve_buttons()
        for s, named_state_button in enumerate(self.named_state_buttons):
            named_state_button.config(fg='gray')

    def _update_valve_buttons(self):
        for v, valve_button in enumerate(self.valve_buttons):
            valve_button.configure(
                fg='green' if self.controller.valve_controller.valve_states[v]\
                    == 'OPEN' else 'red')


    def _make_regulator_buttons(self):
        self.regulator_frame = tk.Frame(
            self.button_frame,
            height=230,
            padx=3,
            background=self.button_frame.config()['background'][-1])
        # self.regulator_frame.columnconfigure(2, weight=1)
        self.regulator_frame.grid(column=0, row=1, sticky='nsew')
        title = tk.Label(self.regulator_frame, text='Regulator Control:',
                         bg=self.regulator_frame.config()['background'][-1])
        title.grid(row=0, sticky='nwe')
        self.pressure_variables = []
        self.update_locks = {}
        for r in range(self.controller.config.regulator_n_channels):
            self.pressure_variables.append(tk.StringVar())
            self.update_locks[r] = False
            label = tk.Label(
                self.regulator_frame, text='Channel%d (PSI)' % r,
                bg=self.regulator_frame.config()['background'][-1])

            spin_box = Spinbox(
                self.regulator_frame,
                from_=0.0,
                # bg=self.regulator_frame.config()['background'][-1],
                to=self.controller.regulator.max_psi,
                # orient=tk.HORIZONTAL,
                textvariable=self.pressure_variables[r],
                increment=0.1,
                width=10,
                command=lambda p=self.pressure_variables[r], r=r: self.set_pressure_action(float(p.get()), r)
            )
            spin_box.bind(
                '<Return>',
                lambda e, p=spin_box, r=r: self.set_pressure_action(float(p.get()), r)
            )
            spin_box.bind(
                "<FocusIn>",
                lambda e, r=r: self.update_locks.update({r:True})
            )
            spin_box.bind(
                '<FocusOut>',
                lambda e, r=r: self.update_locks.update({r:False})
            )

            slider = tk.Scale(
                self.regulator_frame,
                from_=0, bg=self.regulator_frame.config()['background'][-1],
                to=self.controller.regulator.max_psi,
                orient=tk.HORIZONTAL,
                variable=self.pressure_variables[r],
                resolution=0.01,
                width=10,
            )
            slider.bind(
                "<Enter>",
                lambda e, r=r: self.update_locks.update({r:True})
            )
            slider.bind(
                "<ButtonRelease-1>",
                lambda e, p=slider, r=r: self.set_pressure_action(float(p.get()), r)
            )
            slider.bind(
                "<Leave>",
                lambda e, r=r: self.update_locks.update({r:False})
            )


            label.grid(row=r*3+1, column=0)
            slider.grid(row=r*3+2, column=0, sticky='ew', columnspan=2)
            spin_box.grid(row=r*3+3, column=0, sticky='ew', columnspan=2)

    def set_pressure_action(self, pressure, regulator_number):
        pressure = float(pressure)
        if regulator_number == 0:
            self.controller.regulator.set_pressure(channel_0_psi=pressure)
        if regulator_number == 1:
            self.controller.regulator.set_pressure(channel_1_psi=pressure)
        if regulator_number == 2:
            self.controller.regulator.set_pressure(channel_2_psi=pressure)
        if regulator_number == 3:
            self.controller.regulator.set_pressure(channel_3_psi=pressure)

    def _check_hardware(self):
        self._update_valve_buttons()
        for r in range(self.controller.config.regulator_n_channels):
            if self.update_locks.get(r, False):
                continue
            p = self.controller.regulator.pressures_psi[r]
            self.pressure_variables[r].set(p)
        self.main.after(1000, self._check_hardware) 

    def _check_pressure_to_log(self):
        if self.experiment is not None:
            if 'pressures' not in self.experiment.current_state:
                self.experiment.current_state['pressures'] = []
                for c in self.controller.regulator.pressures_psi:
                    self.experiment.current_state['pressures'].append(None)
            for c, psi in enumerate(self.controller.regulator.pressures_psi):
                if psi is None:
                    continue
                if abs(psi-self.last_logged_psi[c]) > .1: ## PSI changed
                    self.experiment.broadcast(
                        'Regulator channel_%d_psi set to %.2f' % (c, psi))
                    self.experiment.current_state['pressures'][c] = psi
                    self.last_logged_psi[c] = psi
        self.main.after(2000, self._check_pressure_to_log)

    def on_closing(self):
        if self.is_master:
            self.main.destroy()
        else:
            if hasattr(self, 'window'):
                self.window.destroy()

if __name__ == '__main__':
    MicrofluidicControllerGui(
        controller=microfluidics_controller.MicrofluidicController(
            config=microfluidics_controller.DefaultMicroFluidicsConfiguration,
            demo_valve_controller=False,
            demo_regulator=False))
