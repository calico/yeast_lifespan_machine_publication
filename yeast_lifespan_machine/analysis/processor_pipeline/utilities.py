import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter, gaussian_gradient_magnitude
from skimage.feature import peak_local_max

def match_template_to_image(image,
                            template,
                            min_distance=100,
                            threshold_rel=0.1,
                            window=None):
    if window is None:
        image = image
    else:
        image = image[window[0]:window[1], window[2]:window[3]]

    image = image / np.percentile(image, 50)
    template = template / np.percentile(template, 50)
    return peak_local_max(fftconvolve(image - np.mean(image),
                                      template[::-1, ::-1] -
                                      np.mean(template), 'same'),
                          min_distance=min_distance,
                          threshold_rel=threshold_rel)


def display(
        image,
        display_min,
        display_max,
        modify_original=False): # copied from Bi Rico
    # Here I set copy=True in order to ensure the original image is not
    # modified. If you don't mind modifying the original image, you can
    # set copy=False or skip this step.
    if not modify_original:
        image = np.array(image, copy=True)
    image.clip(display_min, display_max, out=image)
    image -= display_min
    np.floor_divide(image, (display_max - display_min + 1) / 256,
                    out=image, casting='unsafe')
    return image.astype(np.uint8)

def convert_to_eight_bit(
        image,
        display_min=None,
        display_max=None,
        modify_original=False):
    if display_min is None:
        display_min = 0
    if display_max is None:
        display_max = 2**16-1
    lut = np.arange(2**16, dtype='uint16')
    lut = display(lut,
            display_min,
            display_max,
            modify_original=modify_original)
    return np.take(lut, image)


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
        img = tif_3d[s, :, :]/np.percentile(tif_3d[s, :, :], 50)
        grad_mag = decimated_gradient_magnitude(
            img, dec_factor=dec_factor, sigma=3)
        threshold = np.sum(grad_mag > grad_mag.mean())
        grad_mags.append(grad_mag.mean())
        thresholded.append(threshold)
    return (grad_mags, thresholded)

def find_best_focus(tif_3d, dec_factor=8):
    tif_3d = tif_3d.astype(np.float32)
    grad_mags, thresholded = grad_mags_from_array(tif_3d, dec_factor)
    loc = np.argmin(thresholded)
    return loc

def _iteration_on_catcher_finding(img, rough_locations, **kwargs):
    ''' Given a 2D image and a list of possible peaks, find new peaks
        using the average of the images found @ the possible peak coords.
    '''
    average_match = _get_averaged_catcher(img, rough_locations)
    return match_template_to_image(
        img,
        average_match,
        **kwargs
)

def _get_averaged_catcher(img, rough_locations, patch_size=256):
    ''' Get the average of an img from a list of coordates.
    '''
    stack = np.stack(
        [
            img[
                yx[0]-patch_size//2:yx[0]+patch_size//2,
                yx[1]-patch_size//2:yx[1]+patch_size//2,
               ]
            for yx in rough_locations
            if (
                (patch_size//2 < yx[0] < (img.shape[0] - patch_size//2)) &
                (patch_size//2 < yx[1] < (img.shape[1] - patch_size//2))
            )
        ]
    )
    average_match = np.median(stack, axis=0)
    return average_match

def iterative_catcher_finder(img, template, num_interations=1, debug=False, **kwargs):
    '''
    Given an 2D image (`img`) and a 2D template (`template`), loop `num_interations` times
    finding the best match for the template.

    During each loop, the original patches matching the template are averaged and used to
    refine the locations of the catcher-like objects in the image.
    '''
    possible_locations = match_template_to_image(
        img,
        template,
        **kwargs
    )
    if debug:
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(img, cmap='gray')
        fig2, axes = plt.subplots(ncols=num_interations, figsize=(2*num_interations, 2))

    for i in range(num_interations):
        possible_locations = _iteration_on_catcher_finding(img, possible_locations)
        if debug:
            ax.scatter(
                possible_locations[:, 1],
                possible_locations[:, 0],
                label=f"Iteration - {i:d}"
            )
            axes.ravel()[i].imshow(
                _get_averaged_catcher(img, possible_locations)
            )
            axes.ravel()[i].set_title(f"Iteration - {i:d}")
    if debug:
        ax.legend()
        plt.show()
    return possible_locations
