import os
import re

import numpy as np
from yeast_lifespan_machine.utils import tifffile

from . import hyperstack_compression

class StackOpener():

    def __init__(self, path=None, stack_order=None, c_to_skip=None,
                 z_to_skip=None, channels=None, slices=None):

        self.stack = None
        self.substacks = []
        self.concatenated = None

        self.path = path
        self.channels = channels
        self.c_to_skip = c_to_skip
        self.z_to_skip = z_to_skip
        if self.c_to_skip is None:
            self.c_to_skip = []
        if self.z_to_skip is None:
            self.z_to_skip = []
        self.slices = slices
        self.stack_order = stack_order

    def open(self):
        '''
        Loads image stack and determines the order of images in the stack.
        '''

        if self.path is None:
            raise ValueError("Must specify a path to the image.")

        name, ext = os.path.splitext(os.path.basename(self.path))

        if re.match(r'\.tiff?', ext):
            with tifffile.TiffFile(self.path) as tif:
                metadata = tif.imagej_metadata
                if metadata is not None and self.stack_order is None:
                    self.stack_order = metadata.get('stack_order')
                self.stack = tif.asarray()

            if self.stack_order is None:
                self.stack_order = 'xyczt'

            if metadata is not None:
                # If there is metadata, the order returned by
                #asarray() is always tzcyx.
                if self.stack_order == 'xyzct':
                    self.stack = np.swapaxes(self.stack, 1, 2)

                # Remove singleton channel(s).
                elif (self.stack_order == 'xyzt' or
                        self.stack_order == 'xyct' or
                        self.stack_order == 'xyt'):
                    self.stack = np.squeeze(self.stack)
        elif re.match(r'\.jpe?g', ext):
            self.stack = (
                hyperstack_compression.load_tiled_jpg_as_hyperstack(
                    self.path))
            self.stack_order = (
                hyperstack_compression._read_original_order(self.path))
        else:
            raise ValueError(f"Don't recognize image type {self.path}")
        self.stack_order = self.stack_order.lower()
        # self.indexer = self.generate_indexer(self.stack_order)
        return self

    def split_stack(self, stack=None, split_by='C', stack_order=None):
        if stack_order is None:
            stack_order = self.stack_order
        if stack is None:
            stack = self.stack
        idx = stack_order.lower()[::-1].find(split_by.lower())
        substacks = []
        for n in range(stack.shape[idx]):
            indexer = (slice(n, n+1) if i==idx else slice(None, None)
                       for i in range(len(stack.shape)))
            substacks.append(stack[tuple(indexer)])
        return substacks

    def crop_stack(self, cropped_size=None, crop_in='x', stack=None,
                   stack_order=None):
        if stack is None:
            stack = self.stack
        if cropped_size is None:
            return stack
        if stack_order is None:
            stack_order = self.stack_order
        if stack is None:
            stack = self.stack
        idx = stack_order.lower()[::-1].find(crop_in.lower())
        original = self.get_dim_size(
            stack=stack, stack_order=stack_order, dim=crop_in)
        assert cropped_size <= original, "Don't use this to pad the stack (yet)" ## TODO(nhthayer)
        to_ = int(round(np.floor(original/2 - cropped_size/2)))
        from_ = int(round(np.floor(original/2 + cropped_size/2)))
        indexer = (slice(to_, from_) if i==idx else slice(None, None)
                   for i in range(len(stack.shape)))
        return stack[tuple(indexer)]

    def get_dim_size(self, dim='c', stack_order=None, stack=None):
        if stack_order is None:
            stack_order = self.stack_order
        if stack is None:
            stack = self.stack
        idx = stack_order.lower()[::-1].find(dim.lower())
        return stack.shape[idx]

    def get_tiled(self, contrasts=None, c_to_skip=None, z_to_skip=None,
                  crop_x=None, crop_y=None):
        if c_to_skip is None:
            c_to_skip = self.c_to_skip
        if z_to_skip is None:
            z_to_skip = self.z_to_skip
        if contrasts is None:
            contrasts = [(0, 100) for c in range(self.get_dim_size('c'))]
        else:
            if len(contrasts) != self.get_dim_size('c'):
                raise ValueError(
                    '`contrasts` length must match number of channels')
        try:
            cropped_stack = self.crop_stack(cropped_size=crop_x, crop_in='x')
            cropped_stack = self.crop_stack(
                cropped_size=crop_y, crop_in='y', stack=cropped_stack)
        except AssertionError:
            print(f'Unable to crop tiles to {crop_x}x{crop_y} from stack with '
                  f'original shape: {self.stack.shape}')
            cropped_stack = self.stack
        channels = self.split_stack(split_by='C', stack=cropped_stack)
        channels_to_show = []
        for c, channel in enumerate(channels):
            if c in c_to_skip:
                continue
            c_min, c_max = contrasts[c]
            if c_min <= 100:
                c_min = np.percentile(channel, c_min)
            if c_max <= 100:
                c_max = np.percentile(channel, c_max)
            channel = lut_display(
                channel,
                np.uint16(round(c_min)),
                np.uint16(round(c_max)))
            channels_to_show.append(channel)
        xyzt = np.concatenate(channels_to_show, axis=-2).squeeze()
        z_planes = self.split_stack(
            stack=xyzt,
            split_by='Z',
            stack_order='XYZT')
        z_planes = [z_stack for z, z_stack in enumerate(z_planes)
                    if z not in z_to_skip]
        xyt = np.concatenate(z_planes, axis=-1)
        self.concatenated = xyt.squeeze()
        return self.concatenated

    def get_contrasted_tiled(self, minc=None, maxc=None, **kwargs):
        '''
        Wrapper around `get_tiled` method.
        '''
        if minc is None:
            minc = 0
        if maxc is None:
            maxc = 100
        if isinstance(minc, int) or isinstance(minc, float):
            contrasts = [(minc, maxc) for c in range(self.get_dim_size('c'))]
            return self.get_tiled(contrasts=contrasts, **kwargs)
        else:
            if len(minc) != len(maxc):
                raise ValueError('minc and maxc must be the same length!')
            if len(minc) != self.get_dim_size('c'):
                raise ValueError('minc and maxc must be the length of the '
                                 'number of channels in the stack !')
            return self.get_tiled(contrasts=list(zip(minc, maxc)), **kwargs)


def lut_display(image, display_min, display_max):
    lut = np.arange(2**16, dtype='uint16')
    lut = display(lut, display_min, display_max)
    return np.take(lut, image)

def display(image, display_min, display_max):
    #http://stackoverflow.com/q/14464449/513688

    # copied from Bi Rico
    # Here I set copy=True in order to ensure the original image is not
    # modified. If you don't mind modifying the original image, you can
    # set copy=False or skip this step.
    image = np.array(image, copy=True)
    image.clip(display_min, display_max, out=image)
    image -= display_min
    np.floor_divide(image, (display_max - display_min + 1) / 256,
                    out=image, casting='unsafe')
    return image.astype(np.uint8)
