import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude
from yeast_lifespan_machine.utils.hyperstack_compression import eight_bit_by_channel

try:
    from tqdm import tqdm
except ImportError:
    tqdm is None

def montage_stack(stack_TZCYX):
    ''' Take a 5D stack and montage z-slices in X and channels in Y'''
    stack_TCYX = np.concatenate(
        [
            stack_TZCYX[:, z, :, :, :] for z in range(stack_TZCYX.shape[1])
        ],
        axis=-1
    )
    stack_TYX = np.concatenate(
        [
            stack_TCYX[:, c, :, :] for c in range(stack_TCYX.shape[1])
        ],
        axis=-2
    )
    return stack_TYX

def decimated_gradient_magnitude(img, sigma, dec_factor=1):
    x_img = img[::dec_factor, :].astype(np.float64)
    y_img = img[:, ::dec_factor].astype(np.float64)
    x_gradient = gaussian_filter(x_img, order=(0,1), sigma=(0, sigma))
    y_gradient = gaussian_filter(y_img, order=(1,0), sigma=(sigma, 0))
    gradient_mag = np.sqrt(x_gradient[:, ::dec_factor]**2 +
                           y_gradient[::dec_factor, :]**2)
    return gradient_mag

def grad_mags_from_array(tif_3d, dec_factor=8):
    grad_mags = []
    thresholded = []
    for s in range(tif_3d.shape[0]):
        if tif_3d[s, :, :].max() == np.finfo(np.float32).eps or tif_3d[s, :, :].max() == np.nan:
            grad_mags.append(np.inf)
            thresholded.append(np.inf)
            continue
        img = tif_3d[s, :, :]/np.percentile(tif_3d[s, :, :], 50)
        grad_mag = decimated_gradient_magnitude(
            img, dec_factor=dec_factor, sigma=3)
        threshold = np.sum(grad_mag > grad_mag.mean())
        grad_mags.append(grad_mag.mean())
        thresholded.append(threshold)
    return (grad_mags, thresholded)

def find_best_focus(tif_3d, dec_factor=8):
    """ Find the best focused slice in a 3D stack of images.

    If a slice is all 0s or NaNs, it will be ignored.
    """
    if tif_3d.max() == np.finfo(np.float32).eps or tif_3d.max() == np.nan:
        raise ValueError('All 0s or NaNs in the image stack')
    tif_3d = tif_3d.astype(np.float32) + np.finfo(np.float32).eps
    grad_mags, thresholded = grad_mags_from_array(tif_3d, dec_factor)
    loc = np.argmin(thresholded)
    return loc

def tile(img, ncols=10):
    """ Tile first dimension of an ndarray into the last two dimensions

    e.g. (20, 5, 1, 10, 10) -> (5, 1, 20, 100).
    """
    nrows = img.shape[0] // ncols +1
    if img.shape[0]%ncols == 0:
        nrows-=1
    num_pad = np.prod((nrows, ncols)) - img.shape[0]
    pad_with = ((0, num_pad), *((0, 0) for i in img.shape[1:]))
    img = np.pad(img, pad_with, mode='constant', constant_values=0)
    img = img.reshape((nrows,  ncols, *img.shape[1:]))
    img = np.concatenate(img, axis=-2)
    img = np.concatenate(img, axis=-1)
    return img

def return_non_zero_indices(x):
    """
    Return the index of the last non-zero element in the array.

    Example:
    a = [0, 0, 1, 0, 0, 1, 1, 0]
    return_non_zero_indices(a):
        [0, 0, 2, 2, 2, 5, 6, 6]
    """
    assert len(x.shape) == 1, 'Expecting a 1D array'
    curr_idx = 0
    res_arr = np.zeros((len(x)), dtype='uint16')
    for idx, val in enumerate(x):
        if val:
            curr_idx = idx
        res_arr[idx] = curr_idx
    return res_arr

def select_timepoints_from_each_channel_with_signal(stack_tcyx):
    """" Given a 4D stack in TCYX order, 
    Return a 4D stack of the same shape where timepoints from each channel 
    have beeen repeated/tiled into the timepoints with missing signal.

    Example:
    ```
        from yeast_lifespan_machine.utils import stack_utils

        ## Repeat the middle slice of BF into the other channels
        stack_tzcyx[:, :, 0, :, :] = stack_tzcyx[:, 1:2, 0, :, :]
        ## Now we can max project the stack and not worry about the BF channel
        stack_tcyx = stack_tzcyx.max(axis=1)
        ## Now we can select the timepoints from each channel with signal
        stack_tcyx = stack_utils.select_timepoints_from_each_channel_with_signal(stack_tcyx)
        ## Now you can rescale each channel in the stack independently to an 8-bit image
        stack_tcyx = stack_utils.eight_bit_by_channel(
            stack_tcyx, 
            'XYCT', 
            minc=[100, 100, 100],  
            maxc=[20000, 1000, 1000], 
            perctile=False
        )
        ## Now you can montage the 4D stack into a 3D stack with channels tiled in X
        stack_tyx = stack_utils.montage_stack(stack_tcyx[:, :, None, :, :])

        ## This can be displayed in jupyter
        from yeast_lifespan_machine.utils import jupyter_utils
        jupyter_utils.display_animation(stack_tyx)

    ```
    """
    assert len(stack_tcyx.shape) == 4, 'Expecting a 4D stack in TCYX Order'
    stacks = []
    for cidx in range(stack_tcyx.shape[1]):
        stack_tyx = stack_tcyx[:, cidx, :, :]
        ## Find the fluorescent frames
        fluor_frames = return_non_zero_indices(stack_tyx.max(axis=(-2, -1)).astype(bool).astype(int))
        stack_tyx = stack_tyx[fluor_frames]
        stacks.append(stack_tyx[:, None, :, :])
    return np.concatenate(stacks, axis=1)

def focus_stack(stack_4d, dec_factor=8):
    """ Take a 4D stack and return a 3D stack of 
    the most focused slice along the 1st dim."""
    assert len(stack_4d.shape) == 4, (
        f"4-dim array required! Yours was {len(stack_4d.shape)}-dim (shape: {stack_4d.shape})"
    )
    if tqdm is None:
        focus_idxs = [find_best_focus(stack, dec_factor) for stack in stack_4d]
    else:
        focus_idxs = [find_best_focus(stack, dec_factor) for stack in tqdm(stack_4d)]
    return np.asarray([stack[i] for i, stack in zip(focus_idxs, stack_4d)])


class FocusFinder:
    def __init__(self, *args, **kwargs):
        pass

    def find_best_focus(self, *args, **kwargs):
        focus_idx = find_best_focus(*args, **kwargs)
        return focus_idx
    
    def close(self):
        pass

def to_tzcyx(stack):
    """ tifffile will compress singlet dimension when imagej=True."""
    if stack.ndim == 5:
        return stack
    elif stack.ndim == 4:
        ## Assume that we are missing the C dimension
        return stack[:, :, np.newaxis, :, :]
    elif stack.ndim == 3:
        ## Assume that we are missing the Z and C dimensions
        return stack[:, np.newaxis, np.newaxis, :, :]

if __name__ == '__main__':
    import numpy as np
    from . import concurrency_tools as ct
    f = FocusFinder()
    img = np.random.randint(0, int(1e16-1), (3, 1000, 1000))
    print(f'Focus idx of this random stack was {f.find_best_focus(img)}')

    f = ct.ObjectInSubprocess(FocusFinder)

    img = ct.SharedNDArray((3, 1000, 1000))
    img[:,:,:] = np.random.randint(0, int(1e16-1), img.shape)
    print(f'Focus idx of this random stack was {f.find_best_focus(img)}')
