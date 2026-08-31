import sys
import os

from yeast_lifespan_machine.hardware_control import asi


asi_port = 'COM3'
ms2000 = asi.MS2000(which_port=asi_port, verbose=True)
tl = asi.TransmittedLight(
    ms2000_obj=ms2000, verbose=True)
stage = asi.XYZStage(ms2000_obj=ms2000, verbose=True)

'''
Note 2: When the direction of an axis is negative (see CCA Z=###), upper limit
settings must be negative values, and lower limit settings must be positive
values.
'''


input('Drive to upper left')
print(stage.get_position())
x_high_um = stage.pos_um['x']
y_low_um =  stage.pos_um['y']


input('Drive to lower right')
print(stage.get_position())
x_low_um = stage.pos_um['x']
y_high_um =  stage.pos_um['y']



# input('Drive to max Z')
# z_high_um = stage.pos_um['z']
# print(stage.get_position())

low_command = f'SL X={x_low_um/1000:.3f} Y={y_low_um/1000:.3f}'
high_command = f'SU X={x_high_um/1000:.3f} Y={y_high_um/1000:.3f}'

stage.ms2000.send(low_command)
stage.ms2000.receive()
stage.ms2000.send(high_command)
stage.ms2000.receive()

stage.ms2000.send('SU Z=3')
stage.ms2000.send('SL Z=-1')
stage.ms2000.receive()
