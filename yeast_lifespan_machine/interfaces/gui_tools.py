import tkinter as tk
from tkinter import ttk

def test_generator():
    to_count = 100
    try:
        for i in range(to_count):
            print('GENERATOR:', i)
            yield i/to_count
    except GeneratorExit:
        print('Interrupted')
        return None
    print('Completed without interruption')


class LongRunningProcess(object):
    def __init__(self, parent, iterable, window_text='Running...'):
        self.root = parent
        self.iterable = iterable
        self.keep_running = True
        self.blocking_window = tk.Toplevel(master=self.root)
        self.blocking_window.grab_set()
        self.blocking_window.title(window_text)
        self.process_label = tk.Label(
            master=self.blocking_window,
            text=window_text)
        self.progress_bar = ttk.Progressbar(
            master=self.blocking_window,
            length=100)
        self.cancel_button = tk.Button(
            master=self.blocking_window,
            text='Cancel',
            command=self._stop)
        self.blocking_window.protocol('WM_DELETE_WINDOW', self._stop)
        self.blocking_window.geometry('{}x{}'.format(250, 100))
        self.blocking_window.resizable(width=False, height=False)
        self.process_label.grid(row=0, column=0, columnspan=10,
                                sticky=("E", "W"))
        self.progress_bar.grid(row=1, column=0, columnspan=15,
                               sticky=("E", "W"))
        self.cancel_button.grid(row=2, column=0, sticky=("E", "W"))
        for i in range(0, 3):
            self.blocking_window.rowconfigure(i, weight=1)
        self.blocking_window.columnconfigure(0, weight=1)
        self.progress_bar['value']=0
        self._center_window()
        self.blocking_window.attributes("-topmost", True)
        self.completed = False
        self._reschedule()

    def _center_window(self):
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        width = self.blocking_window.winfo_reqwidth()
        height = self.blocking_window.winfo_reqheight()
        x = (screen_width // 2) - (width // 2)
        y = (screen_height // 2) - (height // 2)
        self.blocking_window.geometry("+{:d}+{:d}".format(x, y))

    def block(self):
        self.root.wait_window(self.blocking_window)
        return self.completed

    def _reschedule(self):
        if self.keep_running:
            try:
                returned_progress = next(self.iterable)
                self.progress_bar['value'] = returned_progress*100
                self.root.after(15, self._reschedule)
            except StopIteration:
                self.completed = True
                self.blocking_window.destroy()
        else:
            self.iterable.close()
    def _stop(self):
        self.keep_running = False
        self.blocking_window.destroy()

class TestGui:
    def __init__(self):
        self.root = tk.Tk()
        click = tk.Button(self.root, text='Click me', command=self.onClick).pack()
        self.root.mainloop()

    def onClick(self):
        lrp = LongRunningProcess(self.root, test_generator(),
                           window_text='Running Test...')
        if lrp.block():
            print('Completed!')
        else:
            print('Canceled!')

class GuiHandler:
    def __init__(self, parent_obj, attr_name, label=None, min=None, max=None, options=None):
        self.parent_obj = parent_obj
        self.attr_name = attr_name
        self.label = attr_name if label is None else label
        self.min = min
        self.max = max
        self.options = options

class GenericOptionWindow:
    def __init__(self, parent=None, master=None, frame=None,
                 settings_for_sliders=(), settings_for_bools=(),
                 settings_for_options=(), title='', slider_frame_label=None,
                 bool_frame_label=None, options_frame_label=None):
        '''
        settings_for_sliders | [GuiHandler, GuiHandler, ..]
        '''
        self.parent = parent
        self.settings_for_sliders = settings_for_sliders
        self.settings_for_bools = settings_for_bools
        self.settings_for_options = settings_for_options

        self.slider_frame_label = slider_frame_label
        self.bool_frame_label = bool_frame_label
        self.option_frame_label = options_frame_label

        if master is None:
            self.is_master = True
        else:
            self.is_master = False
        self.master = master if master is not None else tk.Tk()
        if frame is None:
            self.window = tk.Toplevel(self.master)
            self.window.title(title)
            self.frame = tk.Frame(self.window)
            self.frame.grid(row=0, column=0)
        else:
            self.frame = frame
        self.setup_window()
        if self.is_master:
            self.master.withdraw()
            self.window.protocol('WM_DELETE_WINDOW', self.close)
            self.master.mainloop()

    def setup_window(self):
        ## Sliders
        row, column = 0, 0
        if self.settings_for_sliders:
            slider_frame = tk.Frame(
                self.frame,
                background=self.frame.config()['background'][-1],
                relief='sunken',
                width=40,
                borderwidth=3)
            slider_frame.grid(row=row, column=column)
            label = tk.Label(slider_frame,
                             text=self.slider_frame_label,
                             fg='white', bg='black', width=40)
            label.grid(row=0, column=0, sticky='news')
            column += 1
            for i, setting in enumerate(self.settings_for_sliders):
                slider = self.create_slider(
                    slider_frame,
                    setting.parent_obj,
                    setting.attr_name,
                    setting.label,
                    min=setting.min,
                    max=setting.max)
                slider.grid(row=(i+1), column=0, sticky='ew')
        if self.settings_for_bools:
            bool_frame = tk.Frame(
                self.frame,
                background=self.frame.config()['background'][-1],
                relief='sunken',
                borderwidth=3)
            bool_frame.grid(row=row, column=column, sticky='news')
            label = tk.Label(bool_frame,
                             text=self.bool_frame_label,
                             fg='white', bg='black', width=15)
            label.grid(row=0, column=0, sticky='news')
            for i, setting in enumerate(self.settings_for_bools):
                checkbox = self.create_checkbox(
                    bool_frame,
                    setting.parent_obj,
                    setting.attr_name,
                    setting.label)
                checkbox.grid(row=(i+1), column=0, sticky='ew')
            column += 1
        if self.settings_for_options:
            option_frame = tk.Frame(
                self.frame,
                background=self.frame.config()['background'][-1],
                relief='sunken',
                borderwidth=3)
            option_frame.grid(row=row, column=column, sticky='news')
            column += 1
            label = tk.Label(option_frame,
                             text=self.option_frame_label,
                             fg='white', bg='black', width=15)
            label.grid(row=0, column=0, columnspan=2, sticky='news')
            for i, setting in enumerate(self.settings_for_options):
                menu, label = self.create_option_menu(
                    option_frame,
                    setting.parent_obj,
                    setting.attr_name,
                    setting.label,
                    setting.options)
                label.grid(row=(i+1), column=0, sticky='ew')
                menu.grid(row=(i+1), column=1, sticky='ew')

    def create_slider(self, frame, setting_class, attr_name, label, min=1, max=10):
        orientation = tk.HORIZONTAL
        var = tk.IntVar(frame)
        setting = getattr(setting_class, attr_name)
        var.set(setting)
        slider = tk.Scale(
            frame,
            variable=var,
            from_=min,
            to=max,
            label=label,
            orient=orientation,
            command=lambda  event,
                            var=var,
                            obj=setting_class,
                            attr_name=attr_name: self.slider_callback(
                                event, var, obj, attr_name))
        slider.set(setting)
        return slider

    def create_checkbox(self, frame, setting_class, attr_name, label):
        var = tk.IntVar(frame)
        setting = getattr(setting_class, attr_name)
        var.set(setting)
        checkbox = tk.Checkbutton(
            frame,
            variable=var,
            text=label,
            command=lambda  var=var,
                            obj=setting_class,
                            attr_name=attr_name: self.check_callback(
                                var, obj, attr_name))
        return checkbox

    def create_option_menu(self, frame, setting_class, attr_name, label, options):
        var = tk.StringVar(frame)
        setting = getattr(setting_class, attr_name)
        var.set(setting)
        menu = tk.OptionMenu(
            frame,
            var,
            *options,
            command=lambda var=var,
                           obj=setting_class,
                           attr_name=attr_name: self.option_callback(
                               var, obj, attr_name))
        label = tk.Label(frame, text=label)
        return (menu, label)

    def slider_callback(self, event, var, obj, attr_name):
        print(attr_name, var.get())
        setattr(obj, attr_name, var.get())

    def check_callback(self, var, obj, attr_name):
        print(attr_name, var.get())
        if var.get():
            setattr(obj, attr_name, True)
        else:
            setattr(obj, attr_name, False)

    def option_callback(self, var, obj, attr_name):
        print(attr_name, var)
        setattr(obj, attr_name, var)

    def close(self):
        self.master.destroy()


class TestGui2:
    def __init__(self):
        self.root = tk.Tk()
        click = tk.Button(self.root, text='Click me',
                          command=self.create_generic_option_window).pack()
        self.root.mainloop()

    def create_generic_option_window(self):
        bools = []
        bools.append(GuiHandler(self, 'bool', label='Test bool'))
        self.bool = True
        sliders = []
        sliders.append(GuiHandler(self, 'slider', label='Test slider', min=1, max=10))
        self.slider = 1
        options = []
        options.append(GuiHandler(self, 'menu', label='Test menu',
                                  options=tuple(f'Choice {i}' for i in range(5))))
        self.menu = 'Choice 1'
        GenericOptionWindow(parent=self,
                            master=self.root,
                            frame=None,
                            title='Generic Option Test Window',
                            settings_for_sliders=sliders,
                            settings_for_bools=bools,
                            settings_for_options=options,
                            bool_frame_label='Bool options',
                            slider_frame_label='Slider options',
                            options_frame_label='Menu options')
if __name__ == '__main__':
    TestGui()
    # TestGui2()
