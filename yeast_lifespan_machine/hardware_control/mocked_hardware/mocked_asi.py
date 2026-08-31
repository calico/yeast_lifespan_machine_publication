from .. import asi
from .mocked_interfaces import mocked_asi_serial

class FW_1000(asi.FW_1000):
    def _init_port(self, which_port):
        self.port = mocked_asi_serial.MockedFW1000SerialPort()

class MS2000(asi.MS2000):
    def _init_port(self, which_port):
        self.port = mocked_asi_serial.MockedMS2000SerialPort()

class XYZStage(asi.XYZStage):
    pass

class TransmittedLight(asi.TransmittedLight):
    pass

if __name__ == '__main__':
    from .. import asi
    import time
    ms = MS2000(which_port='COM4', verbose=True)
    xyz = asi.XYZStage(ms2000_obj=ms, axes=('X', 'z', 'y'),verbose=True)

    xyz.set_velocity(vx=5.8, vy=5.8, vz=1.92)
    xyz.get_velocity()
    xyz.set_acceleration(ax=100, ay=100, az=70)
    xyz.get_acceleration()
    xyz._set_settling_time(tx=0, ty=0, tz=0)
    xyz._set_precision(dx=.000025, dy=.000025, dz=.000006)
    xyz.move(x_um=100, y_um=1, z_um=0)


    test_tl = False
    test_stage = True
    test_fw = False

    ## Stage test moves
    if test_stage:
        ms = MS2000(which_port='COM4', verbose=True)
        xyz = XYZStage(ms2000_obj=ms, axes=('X', 'z', 'y'),verbose=True)
        xyz.move(x_um = xyz.pos_um['x']+100,
                y_um = xyz.pos_um['y']+100, blocking=True)
        xyz.move(x_um = xyz.pos_um['x']-50, blocking=False)
        xyz.move(y_um = xyz.pos_um['y']-50, blocking=True)
        xyz.move(z_um = xyz.pos_um['z']+100, blocking=True)
        xyz.move(z_um = xyz.pos_um['z']-100,
                x_um = xyz.pos_um['x']-50,
                y_um = xyz.pos_um['y']-50,
                blocking=True)
        xyz.finish_moving()
        xyz_x_precision_orig = xyz.precision['x']
        xyz._set_precision(dx=.000025)
        xyz._set_precision(dx=xyz_x_precision_orig)
        xyz_x_settling_time = xyz.settling_time['x']
        xyz._set_settling_time(tx=10)
        xyz._set_settling_time(tx=xyz_x_settling_time)
        xyz.set_acceleration(ax=2)
        xyz.get_acceleration()
        xyz.set_acceleration(ax=100)
        xyz.get_acceleration()
        xyz.set_velocity(vx=7.5, vy=7.5, vz=7.5)
        xyz.get_acceleration()
        xyz.close()
        ms.close()

    ## TL tests
    if test_tl:
        ms = MS2000(which_port='COM4', verbose=True)
        tl = TransmittedLight(ms2000_obj=ms, verbose=True)
        tl.set_state('on')
        tl.set_state('external')
        tl.set_state('off')
        for pwr in [10, 40, 20, 99]:
            tl.set_state('off')
            tl.set_pwm_intensity(pwr)
            tl.set_state('pwm')
            time.sleep(.1)
        tl.close()
        ms.close()

    if test_fw:
        for i in range(1000):
            fw = FW_1000(which_port='COM7', which_wheels=(0,), verbose=True)
            fw.set_speed(0)
            for i in range(1000):
                fw.move(i%8)
            fw.close()