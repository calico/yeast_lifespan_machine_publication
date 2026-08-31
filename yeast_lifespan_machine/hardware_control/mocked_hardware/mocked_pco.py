
from .mocked_interfaces import mocked_pco_api
from .. import pco
from ..pco import *

pco.dll = mocked_pco_api.MockedPcoApi()

class Camera(Camera):
    pass

if __name__ == '__main__':
    import matplotlib.pyplot as plt
    camera = Camera(verbose=True, very_verbose=True)
    # Half-assed edge testing; give randomized semi-garbage inputs, hope
    # the plane don't crash.
    blank_frames = 0
    for i in range(10):
        # Random exposure time, biased towards shorter exposures
        exposure = min(np.random.randint(1e2, 1e7, size=40))
        # Random ROI, potentially with some/all limits unspecified.
        roi = {
            'top': np.random.randint(low=-2000, high=3000),
            'bottom': np.random.randint(low=-2000, high=3000),
            'left': np.random.randint(low=-2000, high=3000),
            'right': np.random.randint(low=-2000, high=3000)}
        # Delete some keys/vals
        roi = {k: v for k, v in roi.items() if v > -10}
        camera.apply_settings(exposure_time_microseconds=exposure,
                              region_of_interest=roi)
        num_buffers = np.random.randint(1, 16)
        camera.arm(num_buffers=num_buffers)
        print("Allocating memory...")
        images = np.zeros((np.random.randint(1, 5),
                           camera.height,
                           camera.width),
                          dtype=np.uint16)
        print("Done allocating memory.")
        print("Expected time:",
              images.shape[0] *
              1e-6 * max(camera.rolling_time_microseconds,
                         camera.exposure_time_microseconds))
        start = time.perf_counter()
        camera.record_to_memory(num_images=images.shape[0], out=images,
                                first_trigger_timeout_seconds=5)
        print("Elapsed time:", time.perf_counter() - start)
        print(images.min(axis=(1, 2)), images.max(axis=(1, 2)),
              images.shape)
        if not 0 < images.min() < images.max():
            blank_frames += 1
            print('Blank frame received (%d total)' % blank_frames)
        camera.disarm()
        plt.imshow(images[0])
        plt.show()
    camera.close()

