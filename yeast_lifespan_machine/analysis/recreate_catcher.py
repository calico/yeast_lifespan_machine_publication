import json
import os
import re

import pandas as pd
from tqdm import tqdm
import numpy as np


import yeast_lifespan_machine as ylm
from yeast_lifespan_machine.utils import stack_registration
from yeast_lifespan_machine.analysis.processor_pipeline import processor
from yeast_lifespan_machine.utils import config

defaults = config.CONFIG


class RecreatedCatcher:
    def __init__(self, catcher):
        """Given a catcher database object. Recreate the stack."""
        self.catcher = catcher
        self.processor = processor.Processor(
            self.catcher.experiment.name, pos_idx=self.catcher.position_number
        )
        self.processor_data = self.get_processor_data()

        self.x, self.y = re.search("x([0-9]+)_?y([(0-9]+)", self.catcher.name).groups()
        self.x, self.y = int(self.x), int(self.y)
        self.y, self.x = self.processor.get_absolute_catcher_coords(y=self.y, x=self.x)

    def get_processor_data(self):
        """Load the processor data."""
        if self.catcher.processor_data is not None:
            # Newer versions have data storedd in the database
            self.processor_data = json.loads(self.catcher.processor_data.data)
        else:
            # Older versions have processing data stored on disk
            log_path = os.path.join(
                defaults.get("PROCESSOR_PIPELINE_RESULTS_DIR"),
                self.catcher.experiment.name,
                "processor_logs",
                f"Pos{self.catcher.position_number:d}.json",
            )
            with open(log_path) as log_fin:
                log = json.load(log_fin)
            log["drifts_yx"] = log["drifts"]
            self.processor_data = log
        return self.processor_data

    def get_imaged_timepoints(self, how="all"):
        """Get an array of the timepoints that have been imaged.

        args:
            how <str> [all|any] | If "all", then returns the timepoints where
                all channels were images. If "any" then returns the timepoints
                where any channel was imaged.

        returns:
            list of timepoints that were imaged according to `how`.
        """
        assert how in ["all", "any"], f"how={how}??"
        a = self.catcher.experiment.get_img_to_bool()[
            self.catcher.position_number, :, :, :
        ]
        a = a.max(axis=0)  # project along z axis
        if how == "all":
            a = a.min(axis=0)  # take min along c axis
        elif how == "any":
            a = a.max(axis=0)  # take max along c axis
        else:
            raise NotImplementedError(f"how={how} has not been implemented")
        # Return timepoints that are True
        a = np.where(a)[0].tolist()
        t = self.shape[0]
        return [i for i in a if i < t]

    def _handle_idx(self, idx):
        if isinstance(idx, list):
            for i in idx:
                assert isinstance(i, int), "Fancy indexing must use a list of ints!"
            return idx
        elif idx is None:
            return slice(None, None, None)
        elif isinstance(idx, int):
            return [idx]
        elif isinstance(idx, slice):
            return idx
        else:
            raise ValueError("Indexes must be slices or ints!")

    def load_stack(self, t_idx=None, z_idx=None, c_idx=None, y_idx=None, x_idx=None):
        t_idx = self._handle_idx(t_idx)
        z_idx = self._handle_idx(z_idx)
        c_idx = self._handle_idx(c_idx)
        y_idx = self._handle_idx(y_idx)
        x_idx = self._handle_idx(x_idx)

        drifts = np.asarray(self.processor_data["drifts_yx"])[t_idx]
        dy, dx = drifts[:, 0], drifts[:, 1]
        padding_pixels = 512
        dy = self.y + np.round(dy)
        dx = self.x + np.round(dx)

        h, w = 256, 256
        top = dy - h // 2
        bottom = dy + h // 2
        left = dx - w // 2
        right = dx + w // 2

        t = int(round(top.min()))
        b = int(round(bottom.max()))
        l = int(round(left.min()))
        r = int(round(right.max()))

        # Handle cases where <0 or greater than 2048
        t_ = max(0, t)
        b_ = min(b, self.processor.img_loader.local_paths.IMAGE_SHAPE[0])
        l_ = max(0, l)
        r_ = min(r, self.processor.img_loader.local_paths.IMAGE_SHAPE[1])

        # Load the images
        img = self.processor.img_loader[
            self.catcher.position_number,
            t_idx,
            z_idx,
            c_idx,
            t_:b_,
            l_:r_,
        ]

        # Reshape to apply drifts
        original_shape = (1,) if len(img.shape) == 2 else img.shape[:-2]
        original_shape = img.shape
        num_image = 1 if len(original_shape) == 2 else np.prod(original_shape[:-2])
        to_register_shape = (num_image,) + original_shape[-2:]
        img = img.reshape(to_register_shape)
        stack_registration.apply_registration_shifts(
            img, drifts.repeat(img.shape[0] // original_shape[0], axis=0)
        )
        img = img.reshape(original_shape)
        # Crop the image down to the the standard FOV around catcher
        img = img[
            ...,
            self.y - t_ - h // 2 : self.y - t_ + h // 2,
            self.x - l_ - w // 2 : self.x - l_ + w // 2,
        ]
        # Rotate the image to the way we expected it to be oriented
        img = np.rot90(img, k=self.processor.img_loader.rotation // 90, axes=(-2, -1))
        # Crop the image down as requested
        img = img[..., y_idx, x_idx]
        return img

    @property
    def shape(self):
        p, t, z, c = self.processor.img_loader.loaded_images.shape
        return (t, z, c, 256, 256)

    def __getitem__(self, *args):
        assert ... not in args[0], "Sorry, we are not that fancy yet!"
        return self.load_stack(*args[0])


if __name__ == "__main__":
    ## I grabbed the nearest catcher from the new processor versions
    catcher = ylm.db.models.ProcessedCatcher.objects.get(id=3159371)
    recreated_stack = RecreatedCatcher(catcher)

    ## You can also connect two reacreated catchers to use the same loader
    ## this way loading the second one can be faster if creating it was
    ## dominated by file loading time.
