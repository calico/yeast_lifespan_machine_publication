import numpy as np
import cv2

def shape_to_contour(data):
    contours, _ = cv2.findContours(data.astype('uint8'),
                                   cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    return contours

def fill_polygon(data, fill_value=10):
    '''
        Take xy contour and, if closed, returned a filled mask.

        Filled with value in fille_value.
    '''
    contours = shape_to_contour(data.astype('uint8'))
    imgs = []
    for c in contours:
        img = np.zeros_like(data)
        imgs.append(cv2.fillPoly(img, [c], color=fill_value))
    imgs = np.asarray(imgs)
    return imgs.max(axis=0)

def fill_callback(layer, event):
    '''
    Callback for QT mouse drag events.

    Use:

    napari.viewer.label['label_layer'].mouse_drag_callbacks.append(fill_callback)
    '''

    # on press
    yield
    while event.type == 'mouse_move': # on move
        active_data = layer.data[layer._slice_indices].copy()
        if np.any(active_data):
            layer.data[layer._slice_indices] = fill_polygon(
                active_data, layer.selected_label)
            layer.refresh()
        yield
    ## After release

def np_array_to_contours(ndarray, original_shape=None):
    ''' Take a ndarray and return contours on each 2d slice.

        Returns a dictionary:
            keys = tuple(i1, i2, i3, shape-2, shape-1)
    '''
    if original_shape is not None:
        if ndarray.shape != original_shape:
            ndarray = untile(ndarray, original_shape, tiled_dim=1)
    assert ndarray.ndim == 5, 'Only dealing with 5d stacks for now'
    ## I know I can be smarter about this and handle any array shape,
    ## but not today...
    collected_contours = {}
    for i, a in enumerate(ndarray):
        for j, b in enumerate(a):
            for k, c in enumerate(b):
                if np.any(c):
                    contours = shape_to_contour(c)
                    for con in contours:
                        indices = (i, j, k, c.shape[-2], c.shape[-1])
                        collected_contours[indices] = con
    return collected_contours

def untile(a, original_shape, tiled_dim=1):
    ''' Untile an array back to an original shape

    Only handling zdim<1> tiled along xdim for now.
    '''
    return np.concatenate(
        tuple(
            a[
                :,
                np.newaxis,
                :,
                :,
                i*original_shape[-1]:i*original_shape[-1]+original_shape[-1]
            ]
            for i in range(original_shape[tiled_dim])
        ),
        axis=tiled_dim
    )

def tile(a):
    ''' Tile z dimension <1> along x dim <-1>'''
    ZDIM_INDEX = 1
    nz = a.shape[ZDIM_INDEX]
    return np.concatenate(tuple(a[:, zi, :, :, :] for zi in range(nz)), axis=-1)




