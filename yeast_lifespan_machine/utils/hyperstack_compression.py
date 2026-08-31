from functools import reduce
import json
import math
from operator import mul
import warnings


import cv2
import numpy as np
import piexif
import piexif.helper
from PIL import Image
import skimage
from yeast_lifespan_machine.utils import tifffile

from yeast_lifespan_machine.analysis.processor_pipeline.utilities import convert_to_eight_bit

Image.MAX_IMAGE_PIXELS = None ## TODO is this safe?

def save_hyperstack_as_jpg(hyperstack, jpg_path, order='XYCZT', jpg_quality=86):
    if hyperstack.dtype != np.uint8 and hyperstack.dtype != np.uint16:
        raise ValueError('We only support 8 or 16 bit images')
    min_max = [(int(c_stack.min()), int(c_stack.max())) for c_stack in
               split_stack(hyperstack, split_by='c', stack_order=order)]
    if hyperstack.dtype == np.uint16:
        hyperstack = eight_bit_by_channel(hyperstack, stack_order=order)
    md = {'stack_shape': hyperstack.shape, 'stack_order': order,
          'min_max': min_max, 'tile_type':2}
    to_jpg = tile_hyperstack(hyperstack)
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), jpg_quality]
    cv2.imwrite(jpg_path, to_jpg, encode_param)
    exif_dict = piexif.load(jpg_path)
    user_comment = piexif.helper.UserComment.dump(json.dumps(md))
    exif_dict["Exif"][piexif.ExifIFD.UserComment] = user_comment
    exif_bytes = piexif.dump(exif_dict)
    piexif.insert(exif_bytes, jpg_path)

def load_tiled_jpg_as_hyperstack(jpg_path):
    orig_shape = _read_original_shape(jpg_path)
    tile_type = _read_tile_type(jpg_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tiled_img = cv2.imread(jpg_path, cv2.IMREAD_GRAYSCALE)
    if tile_type == 1:
        return untile_old(tiled_img, orig_shape)
    else:
        return untile(tiled_img, orig_shape)

def split_stack(stack, split_by='C', stack_order="XYCZT"):
    idx = stack_order.lower()[::-1].find(split_by.lower())
    substacks = []
    for n in range(stack.shape[idx]):
        indexer = tuple(slice(n, n+1)
                            if i==idx else slice(None, None)
                                for i in range(len(stack.shape)))
        substacks.append(stack[indexer])
    return substacks

def eight_bit_by_channel(stack, stack_order='XYCZT', minc=None, maxc=None,
                         perctile=True):
    c_idx = stack_order.lower()[::-1].find('c')
    if minc is None:
        minc = [0 for i in range(stack.shape[c_idx])]
    if maxc is None:
        maxc = [100 for i in range(stack.shape[c_idx])]
    if len(maxc) != stack.shape[c_idx] or len(minc) != stack.shape[c_idx]:
        raise ValueError('`minc` and `maxc` lengths must match number of channels')
    if perctile:
        substack = [convert_to_eight_bit(
            c_stack,
            display_min=np.uint16(round(np.percentile(c_stack, minc[i]))),
            display_max=np.uint16(round(np.percentile(c_stack, maxc[i]))))
                   for i, c_stack in enumerate(
                       split_stack(stack, split_by='c',
                                   stack_order=stack_order))]
    else:
        substack = [convert_to_eight_bit(
            c_stack,
            display_min=minc[i],
            display_max=maxc[i])
                   for i, c_stack in enumerate(
                       split_stack(stack, split_by='c',
                                   stack_order=stack_order))]
    return np.concatenate(substack, axis=c_idx)

def tile_hyperstack(im):
    """in XYCZT order"""
    if len(im.shape) != 5:
        raise ValueError(
            f'We can only handle hyperstacks with 5 dimensions.'
            f' You array had a shape of {im.shape}')

    im_shape = im.shape
    height = reduce(mul, im_shape[:-1], 1)
    num_row = reduce(mul, im_shape[:-2], 1)
    max_row = 65535 // im_shape[3]
    num_col = int(math.ceil(num_row / max_row))
    new_num_row = int(math.ceil(num_row / num_col))
    num_padding = (new_num_row * num_col - num_row) * im_shape[3]
    if num_padding > 0:
        padding = np.zeros((num_padding, im_shape[4]), dtype=im.dtype)
        im = im.reshape(-1, im_shape[4])
        im = np.concatenate((im, padding), axis=0)
    im = im.reshape(new_num_row, num_col, *im_shape[3:])
    im = np.transpose(im, (0, 2, 1, 3))
    im = im.reshape(new_num_row * im_shape[3], num_col * im_shape[4])
    return im

def untile(im, shape):
    """Shape is the original image shape"""
    h, w = shape[3:]
    size = reduce(mul, shape, 1)
    num_row = im.shape[0] // h
    num_col = im.shape[1] // w
    im = im.reshape(num_row, h, num_col, w)
    im = np.transpose(im, (0, 2, 1, 3))
    if size < im.size:
        im = im.ravel()[:size].reshape(*shape)
    im = im.reshape(*shape)
    return im

def untile_old(tiled_tif, original_shape, cols=None):
    if cols is None:
        cols = (original_shape[0]*original_shape[-2])//tiled_tif.shape[0]
    hyperstack = np.zeros(original_shape, dtype=tiled_tif.dtype)
    for z in range(original_shape[1]):
        for c in range(original_shape[2]):
            for t in range(original_shape[0]):
                col = t % cols
                x_start = (z*original_shape[2]*cols*original_shape[-1] +
                           c*cols*original_shape[-1] +
                           col*original_shape[-1])
                x_end = x_start + original_shape[-1]
                y_start = (t//cols)*original_shape[-2]
                y_end = y_start + original_shape[-2]
                tile = tiled_tif[y_start:y_end, x_start:x_end]
                hyperstack[t, z, c, :, :] = tile
                tiled_tif[y_start:y_end, x_start:x_end]=0
    return hyperstack

def _read_original_shape(jpg_path):
    exif_dict = piexif.load(jpg_path)
    try:
        md = json.loads(piexif.helper.UserComment.load(
            exif_dict["Exif"][piexif.ExifIFD.UserComment]))
        return tuple(md['stack_shape'])
    except KeyError:
        raise IOError('Image does not have stack stored in metadata')

def _read_original_order(jpg_path):
    exif_dict = piexif.load(jpg_path)
    try:
        md = json.loads(piexif.helper.UserComment.load(
            exif_dict["Exif"][piexif.ExifIFD.UserComment]))
        if 'stack_oder' in md:
            return md['stack_oder']
        return md['stack_order']
    except KeyError:
        raise IOError('Image does not have stack stored in metadata')

def _read_tile_type(jpg_path):
    exif_dict = piexif.load(jpg_path)
    md = json.loads(piexif.helper.UserComment.load(
        exif_dict["Exif"][piexif.ExifIFD.UserComment]))
    if 'tile_type' in md:
        return md['tile_type']
    else:
        return 1

def _cols_needed_per_channel(hyperstack):
    '''calculate how many columns we need for a time series.

        jpgs have a max height, so we need to make sure t*y < 65535
    '''
    max_pixels = 65535
    pixels_needed = (hyperstack.shape[-2]*hyperstack.shape[0])
    ncols = pixels_needed // max_pixels + 1
    return ncols
