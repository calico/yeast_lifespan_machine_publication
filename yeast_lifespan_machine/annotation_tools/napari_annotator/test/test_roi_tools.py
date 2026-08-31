import unittest

from yeast_lifespan_machine.annotation_tools.napari_annotator.roi_tools import *

def create_filled_shape(radius=40):
    a = np.zeros((256, 256)).astype('uint8')
    cx, cy = 128, 128 # The center of circle
    y, x = np.ogrid[-radius: radius, -radius: radius]
    index = x**2 + y**2 <= radius**2
    a[cy-radius:cy+radius, cx-radius:cx+radius][index] = 255
    return a

def create_empty_shape():
    c1 = create_filled_shape(40)
    c2 = create_filled_shape(37)
    return c2-c1

class Dummy(object):
    def __init__(self):
        pass

class DummyLayer(object):
    def __init__(self):
        self.data = create_empty_shape()
        self.dims = Dummy()
        self.dims.indices = (0, 0, slice(None), slice(None))
        while len(self.data.shape) < len(self.dims.indices):
            self.data = np.expand_dims(self.data, axis=0)
        self.selected_label = 1

    def refresh(self,):
        pass

class TestRoiTools(unittest.TestCase):

    def test_shape_to_contour(self):
        x = shape_to_contour(create_empty_shape())
        self.assertIsInstance(x, list)
        for c in x:
            self.assertIsInstance(c, np.ndarray)

    def test_fill_polygon(self):
        c = create_empty_shape()
        filled = fill_polygon(c)
        self.assertGreater(filled.sum(), c.sum())

    def test_mouse_drag_callback(self):
        layer = DummyLayer()
        event = Dummy()
        event.type = 'mouse_move'
        cb_generator = fill_callback(layer, event)
        self.assertIs(next(cb_generator), None) ## first click
        for i in range(5):
            self.assertIs(next(cb_generator), None)
        event.type = 'mouse_released'
        with self.assertRaises(StopIteration):
            next(cb_generator)

    def test_np_array_to_contours(self):
        test_a = np.zeros((5, 3, 2, 256, 256))
        test_indices = [(0, 0, 0), (3, 0, 1), (4, 2, 0)]
        for t, c, z in test_indices:
            test_a[t, c, z, :, :] = create_filled_shape()
        contours = np_array_to_contours(test_a)
        self.assertEqual(len(contours), len(test_indices))
        for (t, c, z, y, x), v in contours.items():
            self.assertIn((t, c, z), test_indices)

    def test_untile_array(self):
        test_a = np.random.randint(0, 255, size=(5, 3, 2, 256, 256))
        tiled = tile(test_a)
        untiled = untile(tiled, original_shape=test_a.shape, tiled_dim=1)
        assert untiled.shape == test_a.shape
        assert np.all(untiled==test_a)

if __name__ == '__main__':
    unittest.TestLoader.sortTestMethodsUsing = None
    unittest.main(failfast=True)