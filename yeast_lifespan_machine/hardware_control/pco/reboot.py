import ctypes as C
dll = C.oledll.LoadLibrary("SC2_Cam")
dll.open_camera = dll.PCO_OpenCamera
dll.open_camera.argtypes = [C.POINTER(C.c_void_p), C.c_uint16]
camera_handle = C.c_void_p(0)
dll.open_camera(camera_handle, 0)

dll.reboot_camera = dll.PCO_RebootCamera
dll.reboot_camera.argtypes = [C.c_void_p]
dll.reboot_camera(camera_handle)
