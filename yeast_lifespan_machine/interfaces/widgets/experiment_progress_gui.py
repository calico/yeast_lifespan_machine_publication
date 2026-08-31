import os
import sys

import tkinter as tk
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import matplotlib.pyplot as plt

from yeast_lifespan_machine.utils.logging import LifespanLogger
from yeast_lifespan_machine.utils import concurrency_tools as ct

logger = LifespanLogger()

if sys.platform == 'darwin':
    LEFT_CLICK = '<Button-1>'
    MIDDLE_CLICK = '<Button-3>'
    RIGHT_CLICK = '<Button-2>'
elif sys.platform == 'win32':
    LEFT_CLICK = '<Button-1>'
    MIDDLE_CLICK = '<Button-2>'
    RIGHT_CLICK = '<Button-3>'


class YlmProgressPlot(object):
    def __init__(self, parent=None, experiment=None, frame=None):
        self.experiment = experiment
        self.is_master = False if parent else True
        self.last_logged_psi = [0, 0, 0, 0]
        self.parent = parent
        self.main = tk.Tk() if parent is None else parent.master
        if frame is None:
            self.window = tk.Toplevel(self.main)
            self.window.title('Experiment Progress')
            self.frame = tk.Frame(master=self.window, background='green')
            self.frame.pack(fill='both', expand=True)
            self.window.protocol("WM_DELETE_WINDOW", self.on_closing)
        else:
            self.frame = frame
        self._update_thread = None
        fig, ax = self.experiment.device.plot_channels()
        self._init_plot()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.frame)   
        self.canvas.draw() 
        self.canvas.get_tk_widget().pack(fill='both', expand=True) 
        self.main.after(100, self.update_plot)


    def _init_plot(self):
        self.fig, self.ax = plt.subplots(figsize=(2,2), dpi=100)
    
        num_c = getattr(self.experiment, 'num_c', 3)
        num_z = getattr(self.experiment, 'num_z', 3) 
        num_p = getattr(self.experiment, 'positions_per_mf_channel', 9)
        num_m = getattr(self.experiment.device, 'num_channels', 24)
        num_t = getattr(self.experiment, 'num_t', 396)
        
        cur = self.experiment.comp_idxs[::-1]
        tot = (num_c, num_z, num_p, num_m, num_t)
        labels = ['Z', 'C', 'P', 'µCh', 'T']
        self.pbars = []
        self.texts = []
        for idx, (c, t) in enumerate(zip(cur, tot)):
            self.pbars.append(self.ax.barh(idx+1, c/t, align='center', color='k'))
            self.texts.append(
                self.ax.text(
                    y=idx+1,
                    x=c/t,
                    s=f"{c} of {t}",
                    ha='left',
                    va='center'
                )
            )
            
        self.ax.set_yticks(range(1, len(labels)+1), labels)
        self.ax.set_xlim(0, 1)
        self.ax.set_xlabel('Fraction Complete')
        self.ax.set_title('Experiment Progress')
        return None

    def update_plot(self):
        num_c = getattr(self.experiment, 'num_c', 3)
        num_z = getattr(self.experiment, 'num_z', 3) 
        num_p = getattr(self.experiment, 'positions_per_mf_channel', 9)
        num_m = getattr(self.experiment.device, 'num_channels', 24)
        num_t = getattr(self.experiment, 'num_t', 396)
        
        cur = self.experiment.comp_idxs[::-1]
        tot = (num_z, num_c, num_p, num_m, num_t)
        for idx, (b, c, t, s) in enumerate(zip(self.pbars, cur, tot, self.texts)):
            b.patches[0].set_width(c/t)
            s.set_text(s=f"{c} of {t}")
            s.set_position((c/t, idx+1))
        self.canvas.draw()
        self.main.after(500, self.update_plot)

    def on_closing(self):
        if self.is_master:
            self.main.destroy()
        else:
            if hasattr(self, 'window'):
                self.window.destroy()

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
    exp = experiment.YlmExperiment(scope, exp_config)
    exp.device = positions.loader(
        os.path.join(exp.experiment_folder, 'device.pkl'),
        scope=exp.scope
    )
    logger.log_to_file(
        os.path.join(
            exp.experiment_folder,
            f'{exp.configuration.name}_{datetime.datetime.now().strftime("%Y%m%d_%H%M")}_log.txt'
        )
    )
    ylm_gui = YlmProgressPlot(experiment=exp)

    def f():
        num_z = getattr(exp, 'num_z', 3) 
        num_c = getattr(exp, 'num_c', 3)
        num_m = getattr(exp.device, 'num_channels', 24)
        num_t = getattr(exp, 'num_t', 396)
        num_p = getattr(exp, 'positions_per_mf_channel', 9)
        cz = np.random.randint(0, num_z) 
        cc = np.random.randint(0, num_c) 
        cp = np.random.randint(0, num_p) 
        cm = np.random.randint(0, num_m) 
        ct = np.random.randint(0, num_t)
        setattr(ylm_gui.exp, 'comp_z_idx',cz) 
        setattr(ylm_gui.exp, 'comp_im_idx',cc)
        setattr(ylm_gui.exp, 'comp_pos_idx',cp)
        setattr(ylm_gui.exp, 'comp_mf_index',cm)
        setattr(ylm_gui.exp, 'comp_t_idx',ct)
        ylm_gui.main.after(1000, f)

    ylm_gui.main.after(1000, f)
    ylm_gui.main.mainloop()