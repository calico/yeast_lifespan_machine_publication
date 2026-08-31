import tkinter as tk
from tkinter import ttk
from tkinter import messagebox
try:
    from yeast_lifespan_machine.utils import concurrency_tools as ct
except:
    print('Unable to import concurrency tools. Are you on python3.8 yet?')
    ct = None
import numpy as np

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt

FONT = ('Courier', 12, 'bold')

class DummyHardwareAutofocus():
    def __init__(self):

        self.piezo_voltage = 5.4
        self.current_offset = 200123
        self.servo_enable = True
        self.in_focus = True


    def get_current_offset(self):
        self.current_offset += np.random.randint(-100, 100)

    def get_piezo_voltage(self):
        self.piezo_voltage += np.random.randint(-100, 100)/1000

    def get_focus_flag(self):
        if np.random.random(1)[0] < .05:
            self.in_focus = False if self.in_focus else True

    def get_servo_enable(self):
        if np.random.random(1)[0] < .05:
            self.servo_enabled = False if self.servo_enable else True

class PureFocusGui:
    def __init__(self, parent=None, controller=None, experiment=None, frame=None):
        self.controller = controller
        self.experiment = experiment
        self.is_master = False if parent else True
        self.last_logged_psi = [0, 0, 0, 0]
        self.main = parent if parent else tk.Tk()
        self._update_thread = None
        if frame is None:
            self.window = tk.Toplevel(self.main)
            self.window.title('Prior PureFocus850')
            self.frame = tk.Frame(master=self.window, background='gray')
            self.frame.grid(sticky='news')
            self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        else:
            self.frame = frame
        self.title_frame = tk.Frame(
            self.frame, background=self.frame.config()['background'][-1])
        self.button_frame = tk.Frame(
            self.frame, background=self.frame.config()['background'][-1])
        self.title_frame.grid(row=0, column=0, sticky='ew')
        self.button_frame.grid(row=1, column=0, sticky='news')
        self.button_frame.columnconfigure(0, weight=1)
        self.title_frame.columnconfigure(0, weight=1)
        title = tk.Label(
            self.title_frame, 
            text='Prior PureFocus850',
            background=self.frame.config()['background'][-1],
            font=FONT,
            anchor="center"
        )
        title.grid(row=0, column=0)
        self._setup_window()
        self.main.update_idletasks()
        self.main.after(20, self._check_hardware)
        self.main.update_idletasks()
        if self.is_master:
            self.main.withdraw()
        if self.is_master:
            self.main.mainloop()

    def _setup_window(self):
        self._create_volt_text()
        self._create_offset_text()
        self._create_srv_enabled_box()
        self._create_in_focus_box()
        self._create_laser_power_box()
        self._create_sensor_values_plot()
        
        self.volt_slider.grid(row=0, column=0, columnspan=2, sticky='ew')
        self.volt_spin_box.grid(row=0, column=2, columnspan=1, stick='ew')
        self.offset_slider.grid(row=1, column=0, columnspan=2, sticky='ew')
        self.offset_spin_box.grid(row=1, column=2, columnspan=1, stick='ew')
        self.srv_text_label.grid(row=2, column=0, sticky='ew')
        self.focus_text_label.grid(row=2, column=1, stick='ew')
        self.laser_power_label.grid(row=3, column=0, columnspan=2, sticky='ew')
        self.laser_power_spin_box.grid(row=3, column=2, columnspan=1, sticky='ew')
        self.sensor_values_button.grid(row=4, column=0, columnspan=3, sticky='ew')
        self.sensor_values_button.grid(row=5, column=0, columnspan=3, rowspan=1, sticky='ew')
        self.canvas.get_tk_widget().grid(
            row=6, column=0, columnspan=3, rowspan=3, sticky='news',
        )


    def _create_volt_text(self):
        self.volt_text_var = tk.StringVar()
        self.volt_slider_lock = False

        self.volt_spin_box = tk.Spinbox(
            self.button_frame,
            from_=-1300,
            bg=self.button_frame.config()['background'][-1],
            to=450000,
            textvariable=self.volt_text_var,
            increment=.01,
            width=5,
            command=lambda p=self.volt_text_var: self.controller.set_piezo_voltage(float(p.get())) 
        )
        self.volt_spin_box.bind(
            '<Return>',
            lambda e, p=self.volt_spin_box: self.controller.set_piezo_voltage(float(p.get())) 
        )
        self.volt_spin_box.bind(
            "<FocusIn>",
            lambda e: setattr(self, 'volt_slider_lock', True)
        )
        self.volt_spin_box.bind(
            '<FocusOut>',
            lambda e: setattr(self, 'volt_slider_lock', False)
        )
        self.volt_slider = tk.Scale(
            self.button_frame,
            from_=0, 
            to=10.0,
            bg=self.button_frame.config()['background'][-1],
            orient=tk.HORIZONTAL,
            variable=self.volt_text_var,
            resolution=.01,
            width=10,
            label='Piezo Voltage'
        )
        self.volt_slider.bind(
            "<ButtonRelease-1>",
            lambda e, p=self.volt_slider: self.controller.set_piezo_voltage(float(p.get())) 
        )
        self.volt_slider.bind(
            "<Enter>",
            lambda e: setattr(self, 'volt_slider_lock', True)
        )
        self.volt_slider.bind(
            "<Leave>",
            lambda e: setattr(self, 'volt_slider_lock', False)
        )
        self.volt_slider.bind(
            "<Left>",
            lambda e: self.volt_text_var.set(float(self.volt_text_var.get())-.1)
        )
        self.volt_slider.bind(
            "<Right>",
            lambda e: self.volt_text_var.set(float(self.volt_text_var.get())+.1)
        )

    def _create_offset_text(self):
        self.offset_slider_lock = False
        self.offset_text_var = tk.StringVar()

        self.offset_spin_box = tk.Spinbox(
            self.button_frame,
            from_=-1300,
            bg=self.button_frame.config()['background'][-1],
            to=450000,
            textvariable=self.offset_text_var,
            increment=10,
            width=5,
            command=lambda p=self.offset_text_var: self.controller.set_offset_steps(int(p.get())) 
        )
        self.offset_spin_box.bind(
            '<Return>',
            lambda e, p=self.offset_spin_box: self.set_offset_steps(int(p.get()))
        )
        self.offset_spin_box.bind(
            "<FocusIn>",
            lambda e: setattr(self, 'offset_slider_lock', True)
        )
        self.offset_spin_box.bind(
            '<FocusOut>',
            lambda e: setattr(self, 'offset_slider_lock', False)
        )
        self.offset_slider = tk.Scale(
            self.button_frame,
            from_=-1300, 
            to=450000,
            bg=self.button_frame.config()['background'][-1],
            orient=tk.HORIZONTAL,
            variable=self.offset_text_var,
            resolution=1,
            width=10,
            label='Offset'
        )
        self.offset_slider.bind(
            "<ButtonRelease-1>",
            lambda e, p=self.offset_slider: self.controller.set_offset_steps(int(p.get())) 
        )
        self.offset_slider.bind(
            "<Enter>",
            lambda e: setattr(self, 'offset_slider_lock', True)
        )
        self.offset_slider.bind(
            "<Leave>",
            lambda e: setattr(self, 'offset_slider_lock', False)
        )

    def _create_srv_enabled_box(self):
        self.srv_text_var = tk.StringVar()
        if self.controller.servo_enable and hasattr(self, 'monitor_sensor_values') and self.monitor_sensor_values.get():
            c = 'orange'
        elif self.controller.servo_enable:
            c = 'green'
        else:
            c = 'red'
        self.srv_text_var.set(f'SRV Enabled: {str(self.controller.servo_enable):>6}')
        self.srv_text_label = tk.Label(
            self.button_frame, 
            textvariable=self.srv_text_var,  
            bg=c,
            borderwidth=2,
            relief="groove",
            font=FONT,
            fg='black',
        )
        self.srv_text_label.bind(
            '<ButtonPress-1>',
            self._toggle_servo
        )

    def _toggle_servo(self, event):
        self.controller.set_servo_enable(False if self.controller.servo_enable else True)
            
    def _create_in_focus_box(self):
        self.focus_text_var = tk.StringVar()
        c = 'green' if self.controller.in_focus else 'red'
        self.focus_text_var.set(f'In Focus: {str(self.controller.in_focus):>6}')
        self.focus_text_label = tk.Label(
            self.button_frame, 
            textvariable=self.focus_text_var,  
            bg=c,
            borderwidth=2,
            relief="groove",
            font=FONT,
            fg='black',
        )

    def _create_laser_power_box(self):
        self.laser_power_label = tk.Label(
            self.button_frame,
            text='Laser Power',
            font=FONT,
            bg=self.button_frame.config()['background'][-1]
        )
        self.laser_power_text_var = tk.StringVar()
        self.laser_power_text_var.set(f'{self.controller.laser_power:d}')
        ## Spin box for get/set laser power
        self.laser_power_spin_box = tk.Spinbox(
            self.button_frame,
            from_=0,
            bg=self.button_frame.config()['background'][-1],
            to=4096,
            textvariable=self.laser_power_text_var,
            increment=1,
            width=5,
            command=lambda p=self.laser_power_text_var: self.controller.set_laser_power(int(p.get())) 
        )

    def _create_sensor_values_plot(self):
        ## Create a toggle button to turn on/off updating the plot
        self.monitor_sensor_values = tk.BooleanVar()
        self.monitor_sensor_values.set(False)
        self.sensor_values_button = tk.Checkbutton(
            self.button_frame,
            text='Monitor Sensor Values',
            variable=self.monitor_sensor_values,
        )

         # Message box to show warning when enabled
        def monitor_sensor_values_changed(*args):
            if self.monitor_sensor_values.get():
                messagebox.showwarning(
                    "Monitor Sensor Values Warning",
                    "If enabled, servo functionality may be lowered"
                )
        self.monitor_sensor_values.trace_add('write', monitor_sensor_values_changed)

        self.fig = plt.figure(figsize=(2.5, 2.5), dpi=100)
        self.ax = self.fig.add_subplot(111)

        # After plotting your data
        self.fig.tight_layout(pad=3) 

        # self.fig, self.ax = plt.subplots(
        #     figsize=(2.5, 2.5), 
        #     dpi=100, 
        # )
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.button_frame)
        self.ax.set_xlim(0, 1500)
        self.ax.set_ylim(0, 4096)
        self.ax.set_xticks([])
        self.ax.set_xlabel('Pixel')
        self.ax.set_ylabel('Sensor Value')
        self._line = self.ax.plot(np.zeros(1500))[0]
        self.canvas.draw()        

    def _update_plot(self):
        values = self.controller.sensor_values
        self._line.set_ydata(values)
        self.canvas.draw()


    def _check_hardware(self):
        def update():
            self.controller.get_current_offset()
            self.controller.get_piezo_voltage()
            self.controller.get_focus_flag()
            self.controller.get_servo_enable()
            self.controller.get_laser_power()
            if self.monitor_sensor_values.get():
                self.controller.get_pinhole()
                self.controller.get_sensor_values()
            
        if self._update_thread is not None and self._update_thread.is_alive():
            pass
        else:
            if ct is not None:
                self._update_thread = ct.ResultThread(target=update).start() # doenst work on 3.7
            else:
                import threading
                self._update_thread = threading.Thread(target=update)
                self._update_thread.start()

        if not self.volt_slider_lock:
            self.volt_text_var.set(self.controller.piezo_voltage)
        if not self.offset_slider_lock:
            self.offset_text_var.set(self.controller.current_offset)
        
        self.volt_slider['state'] = tk.DISABLED if self.controller.servo_enable else tk.NORMAL
        if self.controller.servo_enable and hasattr(self, 'monitor_sensor_values') and self.monitor_sensor_values.get():
            c = 'orange'
        elif self.controller.servo_enable:
            c = 'green'
        else:
            c = 'red'
        self.srv_text_var.set(f'SRV Enabled: {str(self.controller.servo_enable):>6}')
        self.srv_text_label.configure(bg=c)

        c = 'green' if self.controller.in_focus else 'red'
        self.focus_text_var.set(f'In Focus: {str(self.controller.in_focus):>6}')
        self.focus_text_label.configure(bg=c)
        if self.monitor_sensor_values.get():
            self._update_plot()
        self.laser_power_text_var.set(f'{self.controller.laser_power:d}')
        self.main.after(
            1000 if not self.monitor_sensor_values.get() else 300, 
            self._check_hardware
        )
        self.main.update_idletasks()

    def on_closing(self):
        if self.is_master:
            self.main.destroy()
        else:
            if hasattr(self, 'window'):
                self.window.destroy()

if __name__ == '__main__':
    try:
        from yeast_lifespan_machine.hardware_control import prior
        controller = prior.PureFocus850('COM4', verbose=False)
        controller.set_piezo_range_um(400)
    except:
        print('Unable to connect to real hw autofocus controller, loading a dummy one...')
        from yeast_lifespan_machine.hardware_control.mocked_hardware import mocked_prior as prior
        controller = prior.PureFocus850(which_port='COM4', verbose=True, very_verbose=True)
    
    main = tk.Tk()
    window = tk.Toplevel(main)
    window.title('Prior PureFocus850')
    frame = tk.Frame(master=window, background='gray')
    frame.grid(sticky='news')
    frame2 = tk.Frame(master=frame)
    frame2.grid()
    window.protocol("WM_DELETE_WINDOW", lambda: main.destroy())

    gui = PureFocusGui(
        parent=main, controller=controller, experiment=None, frame=frame2
    )
    main.withdraw()
    main.mainloop()