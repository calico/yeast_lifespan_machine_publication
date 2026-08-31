import numpy as np
from yeast_lifespan_machine.utils import napari_in_subprocess

class Display(napari_in_subprocess._NapariDisplay):
    """This is a barebones example of a simplified napari viewer.

    The idea is to expose a subset of napari's rich, deep API as a shallow,
    simple API that concurrency_tools.ObjectInSubprocess can handle.

    We encourage you to define your own version of this class to suit your
    purposes. The only requirement is that it has a `close` method.
    """

    def show_image(self, im):
        if not hasattr(self, 'image'):
            self.image = self.viewer.add_image(im)
        else:
            ## Reset sliders before showing image
            # If we show an image that is smaller than where
            # the slider is currently set, we get some wierd behavior.
            # So we will just reset them all to 0 to start for each new image...
            for aix in range(len(self.image.data.shape)-2):
                self.set_displayed_index(aix, 0)
            ## Remove all singlet dimensions.
            # Napari removes the slider bars from singlet dimensions.
            # This is fine, but it causes a memory leak when this happens repeatedly. 
            # We can just pad the singlet dim with 0s and force the slider bar to stay.
            # This might be slow with very large multi-dimensional arrays, but I didn't 
            # notice any peformance decline for (1, 2048, 2048) arrays. 
            # We can probably remove this if napari solves this issue.
            padding = tuple(
                (0, 1)
                if d == 1
                else (0, 0)
                for d in im.shape
            )
            im  = np.pad(im, padding)
            self.image.data = im
            self.reset_contrast()

    def update_image_slice(self, im, slicer):
        self.image.data[slicer] = im
        self.reset_contrast()
        
    def reset_contrast(self, slicer=None):
        im = self.image.data[slicer]
        # Use native Python numbers: for integer dtypes (camera data is uint16),
        # im.min()-1 would underflow (0 -> 65535) and im.max()+1 overflow, giving
        # non-monotonic contrast limits that napari rejects. Stay within the data
        # range and guard a uniform image so the limits are strictly increasing.
        lo, hi = im.min().item(), im.max().item()
        if hi <= lo:
            lo, hi = lo - 1, hi + 1
        self.viewer.layers[0].contrast_limits = (lo, hi)

    def set_displayed_index(self, axis, idx):
        try:
            assert 0 <= axis < (len(self.image.data.shape) - 2)
            assert 0 <= idx < self.image.data.shape[axis]
        except AssertionError:
            raise ValueError(
                f"axis: {axis} does not work with {self.image.data.shape}"
            )
        self.viewer.dims.set_point(axis, idx)

class MockedDisplay(Display):
    def __init__(self, *args, **kwargs):
        pass

    def show_image(self, im):
        pass

    def close(self):
        pass

    def update_image_slice(self, im, slicer):
        pass

    def reset_contrast(self, slicer=None):
        pass

    def set_displayed_index(self, axis, idx):
        pass
        
if __name__ == '__main__':
    from yeast_lifespan_machine.utils.concurrency_tools import SharedNDArray
    import numpy as np
    display = napari_in_subprocess.display(Display)

    input('Enter to show image')
    shape = (1, 3, 2048, 2048)
    i = SharedNDArray(shape, dtype='uint16')
    i[:, :, :] = np.random.randint(0, int(2e8-1), shape).astype('uint16')
    display.show_image(i)
    i[:, :, :] = np.random.randint(0, int(2e16-1), shape).astype('uint16')
    display.show_image(i)

    # input('Enter to show another image of same shape')
    # shape = (10, 3, 2048, 2048)
    # i = SharedNDArray(shape, dtype='uint16')
    # i[:, :, :] = np.random.randint(0, int(1e16-1), shape).astype('uint16')
    # display.show_image(i)

    # input('Enter to change shape')
    # shape = (1, 3, 2048, 2048)
    # i = SharedNDArray(shape, dtype='uint16')
    # i[:, :, :] = np.random.randint(0, int(1e16-1), shape).astype('uint16')
    # display.show_image(i)

    # input('Enter to change shap and move index')
    # shape = (10, 3, 2048, 2048)
    # i = SharedNDArray(shape, dtype='uint16')
    # i[:, :, :] = np.random.randint(0, int(1e16-1), shape).astype('uint16')
    # display.show_image(i)
    # display.set_displayed_index(0, 0)
    # display.set_displayed_index(1, 0)
    # input('Enter to move index')
    # display.set_displayed_index(0, 5)
    # display.set_displayed_index(1, 2)
    # input('Enter to show smaller image now...')
    # shape = (1, 1, 256, 256)
    # i = SharedNDArray(shape, dtype='uint16')
    # i[:, :, :] = np.random.randint(0, int(1e16-1), shape).astype('uint16')
    # display.show_image(i)

    input('Enter to close display...')