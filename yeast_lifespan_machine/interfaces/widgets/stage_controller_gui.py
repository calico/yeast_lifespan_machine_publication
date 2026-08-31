import tkinter as tk
from yeast_lifespan_machine.utils.logging import LifespanLogger
logger = LifespanLogger()

class LifespanMachineStageControlWindow(object):
    def __init__(self, parent, frame=None):
        self.main = parent
        if frame is None:
            self.window = tk.Toplevel(self.main.master)
            self.window.title('Stage Control')
            root_x, root_y = self.main.master.winfo_rootx(), self.main.master.winfo_rooty()
            height = self.main.master.winfo_height()
            y_offset = 120 # height of positioning window
            x_offset = 400
            self.window.geometry('300x230+%d+%d' %(root_x+x_offset,
                                                   root_y+height+y_offset))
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
        title = tk.Label(self.title_frame, text='Stage Controls',
                         background=self.frame.config()['background'][-1])
        title.grid(sticky='ew')
        self.configure_buttons()
        return None

    def configure_buttons(self):
        for axis in ['x', 'y', 'z']:
            for s in range(3):
                for d, direction in enumerate((-1, 1)):
                    button = tk.Button(
                        master=self.button_frame,
                        text={'y':'v^', 'x':'<>', 'z':'v^'}[axis][d]*(s+1),
                        width=3)
                        # command=lambda axis=axis, size=size, direction=direction:\
                        #             self.execute_move(axis, size, direction))
                    button.bind(
                        "<ButtonPress-1>",
                        lambda event, axis=axis, s=s, direction=direction:
                                self.execute_move(axis,
                                                  s,
                                                  direction,
                                                  first=True))
                    button.bind("<ButtonRelease-1>",
                                self.stop_move)
                    if axis == 'x':
                        row = 3
                        if direction == -1:
                            column = (2, 1, 0)[s]
                        elif direction == 1:
                            column = (4, 5, 6)[s]
                    else:
                        column = {'y':3, 'z':7}[axis]
                        if direction == -1:
                            row = (4, 5, 6)[s]
                        elif direction == 1:
                            row = (2, 1, 0)[s]
                    button.grid(row=row, column=column)
        tk.Label(master=self.button_frame, text='XY').grid(row=3, column=3)
        tk.Label(master=self.button_frame, text='Z').grid(row=3, column=7)


    def execute_move(self, axis, s, direction, first=False):
        logger.info(f'Direction: {direction}')
        if first:
            self.moving = True
        if not self.moving:
            return None
        if axis == 'z':
            # These will have to matche the values provide in the button
            size = (.2, 1, 10)[s]
            move_rel_um = (size*direction)
        else:
            size = (.05, .1, 1)[s]
            move_rel_um = (
                self.main.experiment.scope.camera_sensor_shape[-1]*
                self.main.experiment.scope.pixel_size*
                size*
                direction)
        current_pos = dict(self.main.experiment.scope.stage.get_position())
        logger.print(f'Will move {axis} to: {current_pos}')
        current_pos[axis] += move_rel_um
        afc = current_pos.pop('afc', None)
        self.main.experiment.scope.stage.move(
            **{a+'_um':pos for a, pos in current_pos.items()})
        if self.moving:
            self.main.master.after(100, lambda: self.execute_move(
                axis, s, direction))
            
    def stop_move(self, event):
        self.moving = False
