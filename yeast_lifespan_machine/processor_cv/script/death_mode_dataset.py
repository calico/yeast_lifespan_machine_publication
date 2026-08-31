import torch.utils.data as data
from os.path import join
import numpy as np
import cv2
import torch
from yeast_lifespan_machine.utils.hyperstack_compression import (
    load_tiled_jpg_as_hyperstack,
)
from yeast_lifespan_machine.processor_cv.script.util import slice_img


def load_table(filepath):
    array = np.loadtxt(filepath, delimiter="\t")
    return torch.from_numpy(array)


def read_jpg_images(filename):
    im = cv2.imread(filename, -1)
    if im.ndim == 3 and im.shape[2] == 3:
        im = np.ascontiguousarray(im[:, :, 1])

    # width = im.shape[1]
    # height = im.shape[0]
    # assert height % width == 0, "height must be mulitple of width"
    # im = im.reshape((-1, width, width))
    im = im.astype(np.float32)
    im /= 255.0
    return im


def read_img(fname, z, c):
    try:
        im = load_tiled_jpg_as_hyperstack(fname)
        im = im.astype(np.float32)
        im /= 255.0
        im = im[:, z, c]
    except Exception:
        im = read_jpg_images(fname)
    return im


class ImgDataset(data.Dataset):
    """simple data set iterator the meta file is a pandas dataframe
    must have a column called 'id' and 'target' if target is to be
    returned
    """

    def __init__(self, image_dir, meta, input_transform=None):
        super(ImgDataset, self).__init__()
        self.meta = meta
        self.input_transform = input_transform
        self.image_dir = image_dir

    def __getitem__(self, index):
        row = self.meta.iloc[index]
        filepath = join(self.image_dir, row["id"])
        input = read_jpg_images(filepath)
        target = None
        if "target" in self.meta.columns:
            target = row["target"]
        if self.input_transform:
            input, target = self.input_transform(input, target)

        result = {}
        if target is None:
            result = {"id": row["id"], "input": input}
        else:
            result = {"id": row["id"], "input": input, "target": target}
        if "idx" in row:
            result["idx"] = row["idx"]
        return result

    def __len__(self):
        return self.meta.shape[0]


class DeathModeDataset(data.Dataset):
    """simple data set iterator the meta file is a pandas dataframe
    must have a column called 'id' and 'target' if target is to be
    returned
    """

    def __init__(self, image_dir, meta, offset=30, input_transform=None):
        super(DeathModeDataset, self).__init__()
        self.meta = meta
        self.input_transform = input_transform
        self.image_dir = image_dir
        self.offset = offset
        self.sample_col = "sample_id"
        if "jpg_name" in self.meta.columns:
            self.sample_col = "jpg_name"
        self.start_col = "start"
        if "frame_start" in self.meta.columns:
            self.start_col = "frame_start"
        self.end_col = "end"
        if "frame_stop" in self.meta.columns:
            self.end_col = "frame_stop"

    def __getitem__(self, index):
        row = self.meta.iloc[index]
        filepath = join(self.image_dir, row[self.sample_col])
        # im = read_jpg_images(filepath)
        z = row["z"]
        c = row["c"]
        im = read_img(filepath, z, c)
        im_width = im.shape[1]
        im = im.reshape(-1, im_width, im_width)
        # s = row[self.start_col]
        # e = min(row[self.end_col] + self.offset, im.shape[0])
        # s = max(row[self.end_col] - self.offset, s)
        # size = e - s
        # im_list = []
        # if self.offset -size > 0:
        # im_list.append(torch.zeros((self.offset - size, im_width,
        # im_width)))
        # im_list.append(im[s:e])
        input_img = slice_img(im, row[self.end_col], self.offset)

        target = None
        if self.input_transform:
            input_img, target = self.input_transform(input_img, target)

        # print(input_img.shape, flush=True)
        if target is None:
            return {"idx": index, "id": row[self.sample_col], "input": input_img}
        else:
            return {
                "idx": index,
                "id": row[self.sample_col],
                "input": input_img,
                "target": target,
            }

    def __len__(self):
        return self.meta.shape[0]
