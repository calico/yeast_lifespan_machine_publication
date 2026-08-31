import time
import ctypes as C
import numpy as np

try:
    ## Create a random 16bit image to sample from
    import skimage
    from skimage import data
    from skimage.color import rgb2gray
    from skimage.transform import resize
    IMG = resize(rgb2gray(data.astronaut()), (2048, 2048))
    IMG = (IMG * (2**16-10000)).astype('uint16')
except ImportError:
    skimage = None


def create_dummy_image(y=2048, x=2048):
    """Get a fake (y, x) frame.

    If a device DXF and a current stage position are available, render the
    device region the camera is looking at (see ``mocked_dxf_scene``). Otherwise
    fall back to a random patch of the astronaut sample image.
    """
    assert x <= 2048 and y <= 2048
    try:
        from .mocked_dxf_scene import get_scene
        img = get_scene().render_fov(y, x)
    except Exception:
        img = None
    if img is not None:
        # render_fov already applies background + sensor noise (needed so a bright
        # brightfield background does not overflow uint16).
        return img

    if skimage is None:
        img = np.random.randint(0, 51, size=(2048, 2048), dtype='uint16')
    else:
        img = IMG.copy()
    img += np.random.randint(0, 10000, size=img.shape, dtype='uint16')
    y_ = np.random.randint(0, img.shape[0]-y+1)
    x_ = np.random.randint(0, img.shape[1]-x+1)
    return img[y_:y_+y, x_: x_+x]


class MockedPcoApi:
    name = 'pco.panda 4.2'
    wTimeStamp = 0
    wSensor = 0
    wTriggerMode = 0
    wStorageMode = 1
    wRecSubmode = 1
    wAcquMode = 0
    dwPixelRate = 272250000
    dwExposure = int(1e3)
    wRoiX0 = 1
    wRoiY0 = 1
    wRoiX1 = 2048
    wRoiY1 = 2048

    _internal_buffers = []
    _armed = False
    _buffer_count = 0

    def check_error(error_code):
        if error_code == 0:
            return 0
        else:
            error_description = C.c_char_p(b'*'*1000)
            dll.get_error_text(error_code, error_description, 1000)
            raise OSError(error_description.value.decode('ascii'))

    def get_error_text(self, *args, **kwargs):
        raise NotImplementedError()

    def open_camera(self, camera_handle, camera_index):
        camera_handle.value = 42

    def close_camera(self, *args, **kwargs):
        return None

    def arm_camera(self, camera_handle):
        self._armed = True
        self._buffer_count = 0
        self._internal_buffers = []
        return None

    def allocate_buffer(self, camera_handle, buffer_number, bytes_per_image,
                        buffer_pointer, buffer_event):
        buffer_number.value = self._buffer_count

        h = self.wRoiY1-self.wRoiY0+1
        w = self.wRoiX1-self.wRoiX0+1
        s = np.prod((h, w))
        self._internal_buffers.append(np.zeros(s, dtype='uint16'))
        self._buffer_count += 1
        buffer_pointer.contents = self._internal_buffers[-1].ctypes.data_as(
            C.POINTER(C.c_uint16)
        ).contents
        return None

    def add_buffer(self, camera_handle, a1, a2, buffer_number, width, height, a3
            ):
        # Rendering is deferred to get_buffer_status (i.e. "capture" time) so the
        # frame reflects the stage position at snap time, not when the buffer was
        # queued. Buffers are queued at arm() and re-queued after each read, so
        # rendering here would lag one snap behind the stage — which silently
        # breaks channel-marker registration mid-run (the refine snap would show
        # the previous imaging position, hundreds of um away).
        return None

    def get_buffer_status(self, camera_handle, added_buffer, _dll_status,
                          _driver_status):
        # Render the buffer about to be read, at the current stage position.
        img = create_dummy_image(
            self.wRoiY1-self.wRoiY0+1,
            self.wRoiX1-self.wRoiX0+1
        )
        self._internal_buffers[added_buffer][:] = img.ravel()
        # Set status to ready
        _dll_status.value = 0xc0008000
        _driver_status.value = 0x0
        return None

    def set_image_parameters(self, camera_handle, width, height):
        return None

    def set_recording_state(self, *args, **kwargs):
        raise NotImplementedError()

    def get_sizes(self, camera_handle, wXRes, wYRes, wXResMax, wYResMax):
        wXRes.value = (self.wRoiX1 - self.wRoiX0 + 1)
        wYRes.value = (self.wRoiY1 - self.wRoiY0 + 1)
        return None

    def get_timestamp_mode(self, camera_handle, wTimeStamp):
        wTimeStamp.value = self.wTimeStamp
        return None

    def get_sensor_format(self, camera_handle, wSensor):
        wSensor.value = self.wSensor
        return None

    def get_camera_health(self, camera_handle, dwWarn, dwErr, dwStatus):
        dwWarn = 0
        dwErr = 0
        dwStatus = 0
        return None

    def get_temperature(self, camera_handle, ccdtemp, camtemp, powtemp):
        ccdtemp.value = 999
        camtemp.value = 99
        powtemp.value = 99
        return None

    def get_trigger_mode(self, camera_handle, wTriggerMode):
        wTriggerMode.value = self.wTriggerMode
        return None

    def get_storage_mode(self, camera_handle, wStorageMode):
        wStorageMode.value = self.wStorageMode
        return None

    def get_recorder_submode(self, camera_handle, wRecSubmode):
        wRecSubmode.value = self.wRecSubmode
        return None

    def get_acquire_mode(self, camera_handle, wAcquMode):
        wAcquMode.value = self.wAcquMode
        return None

    def get_pixel_rate(self, camera_handle, dwPixelRate):
        dwPixelRate.value = self.dwPixelRate
        return None

    def set_pixel_rate(self, camera_handle, dwPixelRate):
        self.dwPixelRate = dwPixelRate
        return None

    def get_delay_exposure_time(self, camera_handle, dwDelay, dwExposure,
                                wTimeBaseDelay, wTimeBaseExposure):
        dwDelay.value = 0
        dwExposure.value = self.dwExposure
        wTimeBaseDelay.value = 1
        wTimeBaseExposure.value = 1
        return None

    def set_delay_exposure_time(self, camera_handle, dwDelay, dwExposure,
                                wTimeBaseDelay, wTimeBaseExposure):
        self.dwExposure = dwExposure
        return None

    def get_roi(self, camera_handle, wRoiX0, wRoiY0, wRoiX1, wRoiY1):
        wRoiX0.value = self.wRoiX0
        wRoiY0.value = self.wRoiY0
        wRoiX1.value = self.wRoiX1
        wRoiY1.value = self.wRoiY1
        return None

    def set_roi(self, camera_handle, wRoiX0, wRoiY0, wRoiX1, wRoiY1):
        self.wRoiX0 = wRoiX0
        self.wRoiY0 = wRoiY0
        self.wRoiX1 = wRoiX1
        self.wRoiY1 = wRoiY1
        return None

    def get_camera_name(self, camera_handle, name_string, name_len):
        name_string.value = self.name.encode('ascii')

    def reset_settings_to_default(self, *args, **kwargs):
        return None

    def set_recording_state(self, camera_handle, state):
        self.recording_state = state

    def remove_buffer(self, *args, **kwargs):
        raise NotImplementedError()

    def cancel_images(self, *args, **kwargs):
        return None

    def free_buffer(self, camera_handle, buf):
        return None

    def set_timestamp_mode(self, *args, **kwargs):
        raise NotImplementedError()

    def set_sensor_format(self, camera_handle, wSensor):
        self.wSensor = wSensor
        return None

    def set_trigger_mode(self, camera_handle, wTriggerMode):
        self.wTriggerMode = wTriggerMode
        return None

    def force_trigger(self, *args, **kwargs):
        raise NotImplementedError()

    def set_recorder_submode(self, camera_handle, wRecSubmode):
        self.wRecSubmode = wRecSubmode
        return None

    def set_acquire_mode(self, camera_handle, wAcquMode):
        self.wAcquMode = wAcquMode
        return None

    def set_storage_mode(self, camera_handle, wStorageMode):
        self.wStorageMode = wStorageMode
        return None

    def reboot_camera(self, *args, **kwargs):
        raise NotImplementedError()

    def reset_dll(self, *args, **kwargs):
        raise NotImplementedError()

dll = MockedPcoApi()