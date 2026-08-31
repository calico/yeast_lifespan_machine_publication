from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import os
import pickle
import re

import torch.utils.data as data
import numpy as np
import pandas as pd

import torch
import cv2
from yeast_lifespan_machine.utils.hyperstack_compression import (
    load_tiled_jpg_as_hyperstack,
)

from tqdm import tqdm


def read_pickled_images(img_pickle, limit=-1):
    imgs = []
    coded_imgs = pickle.load(open(img_pickle, "rb"))
    for i, jpg in enumerate(coded_imgs):
        img = cv2.imdecode(jpg, 0).astype(np.float32)
        img /= 255
        imgs.append(torch.from_numpy(img).unsqueeze(0))
        if limit > 0 and i == limit - 1:
            break
    img_stack = torch.cat(imgs, dim=0)
    return img_stack


def read_jpg_images(filename, limit=-1):
    im = cv2.imread(filename)
    if im.ndim == 3 and im.shape[2] == 3:
        im = np.ascontiguousarray(im[:, :, 1])

    width = im.shape[1]
    height = im.shape[0]
    assert height % width == 0, "height must be mulitple of width"
    im = im.reshape((-1, width, width))
    if limit > 0:
        im = im[:limit]
    im = im.astype(np.float32)
    im /= 255
    return im


def get_z_and_channel(filename):
    m = re.search(r"c(\d+)z(\d+)_x", filename)
    if m:
        return int(m.group(1)), int(m.group(2))
    return [-1], [-1]


def read_hyperstack(filename):
    im = load_tiled_jpg_as_hyperstack(filename)
    im = im.astype(np.float32)
    im /= 255.0
    return torch.from_numpy(im)


def read_img(fname, limit=-1, z_slices=[], channels=[]):
    is_hyperstack = False
    if fname.endswith(".pkl"):
        im = read_pickled_images(fname, limit)
    else:
        try:
            is_hyperstack = True
            im = load_tiled_jpg_as_hyperstack(fname)
            im = im.astype(np.float32)
            im /= 255.0
            if limit > 0:
                im = im[:limit]
            if z_slices:
                im = im[:, z_slices, channels]
        except Exception:
            im = read_jpg_images(fname, limit)
            if im.ndim == 3:
                t, h, w = im.shape
                im = im.reshape(t, 1, 1, h, w)
            else:
                t, h, w, c = im.shape
                im = np.transpose(im, (0, 3, 1, 2))
                im = im.reshape(t, -1, 1, h, w)
        im = torch.from_numpy(im)

    return im, is_hyperstack


class BuddingDataset(data.Dataset):
    """define the Dataset class"""

    def __init__(
        self,
        ids,
        data_dir,
        input_transform=None,
        z_slices=[],
        channels=[],
        img_aug=None,
    ):
        super(BuddingDataset, self).__init__()
        self.ids = ids
        self.input_transform = input_transform
        self.data_dir = data_dir
        self.z_slices = z_slices
        self.channels = channels
        self.img_aug = img_aug

    def __getitem__(self, index):
        fname = self.ids[index]
        limit = -1

        data, is_hyperstack = read_img(
            os.path.join(self.data_dir, fname),
            limit,
            z_slices=self.z_slices,
            channels=self.channels,
        )

        z_slices = (
            self.z_slices if self.z_slices else np.arange(data.shape[1], dtype=np.int32)
        )
        channels = (
            self.channels if self.channels else np.arange(data.shape[2], dtype=np.int32)
        )
        if not is_hyperstack:
            z_slices, channels = get_z_and_channel(fname)

        if self.input_transform:
            if is_hyperstack:
                shape = data.shape
                # TODO change to reshape for 1.0
                data = data.view(-1, *shape[-2:])
                data, _ = self.input_transform(data, None)
                new_shape = data.shape
                # TODO change to reshape for 1.0
                data = data.view(*shape[:-2], *new_shape[1:])
            else:
                data, _ = self.input_transform(data, None)

        # TODO this is odd, need to unify the augmentaiton in terms of
        # Channel first or channel last
        # using the image augmentation package
        if self.img_aug:
            # TODO change to reshape for 1.0
            data = data.numpy()
            shape = data.shape
            data = data.reshape(-1, *shape[-2:])
            data = np.transpose(data, (1, 2, 0))
            # data, _ = self.img_aug(image=data)['image']
            data, _ = self.img_aug(data, None)
            data = np.transpose(data, (2, 0, 1))
            new_shape = data.shape
            data = data.reshape(*shape[:-2], *new_shape[1:])
            data = torch.from_numpy(data)

        # print(z_slices, flush=True)
        data_item = {
            "img_stack": data,
            "file_name": fname,
            "z_slices": z_slices,
            "channels": channels,
        }
        return data_item

    def __len__(self):
        return len(self.ids)


def from_np_array(s):
    s = re.sub("[\[\]\n]", "", s)
    s = re.sub(" +", " ", s)
    s = re.sub("^ +", "", s)
    val = np.array([int(x) for x in s.split(" ")])
    return val


def get_angles(pos, i, d_model, base=10000):
    angle_rates = 1 / np.power(base, (2 * (i // 2)) / np.float32(d_model))
    return pos * angle_rates


def positional_encoding_0(position, d_model):
    angle_rads = get_angles(
        np.arange(position)[:, np.newaxis], np.arange(d_model)[np.newaxis, :], d_model
    )

    # apply sin to even indices in the array; 2i
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])

    # apply cos to odd indices in the array; 2i+1
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

    pos_encoding = angle_rads[np.newaxis, ...]

    return pos_encoding


def positional_encoding_ts(ts, d_model, base=10000):
    angle_rads = get_angles(
        ts[:, np.newaxis], np.arange(d_model)[np.newaxis, :], d_model, base=base
    )

    # apply sin to even indices in the array; 2i
    angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])

    # apply cos to odd indices in the array; 2i+1
    angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

    pos_encoding = angle_rads.T

    return pos_encoding


class BuddingDataset_ts(data.Dataset):
    """define the Dataset class"""

    def __init__(
        self,
        ids,
        labels,
        data_dir,
        input_transform=None,
        img_aug=None,
        data_transform=None,
        extend=0,
        no_limit=False,
        extend_random=False,
        duo_transform=False,
        z_slices=[],
        channels=[],
        z_mode="all",
        timestamp_file=None,
        d_model=512,
        fake_ts=False,
        ts_divide=15,
        ts_encoding_base=10000,
    ):
        super(BuddingDataset_ts, self).__init__()
        self.ids = ids
        self.labels = labels
        self.input_transform = input_transform
        self.img_aug = img_aug
        self.data_transform = data_transform
        self.data_dir = data_dir
        self.extend = extend
        self.no_limit = no_limit
        self.extend_random = extend_random
        self.duo_transform = duo_transform
        self.z_slices = z_slices
        self.channels = channels
        self.z_mode = z_mode
        self.d_model = d_model
        ts_df = None
        if timestamp_file is not None:
            ts_df = pd.read_csv(timestamp_file, converters={"ts": from_np_array})
            ts_df = ts_df.set_index("exp")
        self.ts_df = ts_df
        self.fake_ts = fake_ts
        self.ts_divide = ts_divide
        self.ts_encoding_base = ts_encoding_base

    def get_exp_name(self, fname):
        """Get the experiment name."""
        return fname.split("/")[0]

    def __getitem__(self, index):
        fname = self.ids[index]
        limit = -1

        data, is_hyperstack = read_img(
            os.path.join(self.data_dir, fname),
            limit,
            z_slices=self.z_slices,
            channels=self.channels,
        )

        z_slices = (
            self.z_slices if self.z_slices else np.arange(data.shape[1], dtype=np.int32)
        )
        channels = (
            self.channels if self.channels else np.arange(data.shape[2], dtype=np.int32)
        )
        if not is_hyperstack:
            z_slices, channels = get_z_and_channel(fname)

        if self.input_transform:
            if is_hyperstack:
                shape = data.shape
                # TODO change to reshape for 1.0
                data = data.view(-1, *shape[-2:])
                data, _ = self.input_transform(data, None)
                new_shape = data.shape
                # TODO change to reshape for 1.0
                data = data.view(*shape[:-2], *new_shape[1:])
            else:
                data, _ = self.input_transform(data, None)

        # TODO this is odd, need to unify the augmentaiton in terms of
        # Channel first or channel last
        # using the image augmentation package
        if self.img_aug:
            # TODO change to reshape for 1.0
            data = data.numpy()
            shape = data.shape
            data = data.reshape(-1, *shape[-2:])
            data = np.transpose(data, (1, 2, 0))
            # data, _ = self.img_aug(image=data)['image']
            data, _ = self.img_aug(data, None)
            data = np.transpose(data, (2, 0, 1))
            new_shape = data.shape
            data = data.reshape(*shape[:-2], *new_shape[1:])
            data = torch.from_numpy(data)

        # print(z_slices, flush=True)
        data_item = {
            "img_stack": data,
            "file_name": fname,
            "z_slices": z_slices,
            "channels": channels,
        }

        if self.ts_df is not None:
            # assuming the
            exp = self.get_exp_name(fname)
            ts = self.ts_df.loc[exp, "ts"]
            pos_enc = positional_encoding_ts(
                ts / self.ts_divide, self.d_model, self.ts_encoding_base
            )
            pos_enc = pos_enc[:, : data.shape[0]]
            # pos_enc = pos_enc[:, :data.shape[1]]
            # data_item['pos_enc'] = pos_enc
            data_item["pos_enc"] = pos_enc.astype(np.float32)

        if self.fake_ts:
            pos_enc = positional_encoding_ts(
                np.arange(data.shape[1]), self.d_model, self.ts_encoding_base
            )
            data_item["pos_enc"] = pos_enc.astype(np.float32)

        return data_item

    def __len__(self):
        return len(self.ids)


def stack_image(im):
    """input in ntchw format."""
    mid = im
    left = np.concatenate([im[:, 0:1], im[:, :-1]], axis=1)
    right = np.concatenate([im[:, 1:], im[:, -1:]], axis=1)
    stack_im = np.concatenate([left, mid, right], axis=2)
    return torch.from_numpy(stack_im)


def hyperstack_data_loader_wrapper(dataloader, stack=False):
    """A generator wrapper for the data loader to iterate over the z slices."""
    for data_item in tqdm(
        dataloader, desc="Predicting..."
    ):
        # im should be in ntzchw format
        img_stack = data_item["img_stack"]
        for b in range(img_stack.shape[0]):
            im = img_stack[b]
            z_slices = data_item["z_slices"][b]
            channels = data_item["channels"][b]
            for i, z in enumerate(z_slices):
                for j, c in enumerate(channels):
                    # returns ntzhw (n always be one)
                    im_slice = im[
                        None,
                        :,
                        i : (i + 1),
                        j,
                    ]
                    out = {
                        "img_stack": im_slice,
                        "z": [z],
                        "c": [c],
                        "file_name": data_item["file_name"],
                    }
                    if stack:
                        stack_im_slice = stack_image(im_slice)
                        out["stacked_image"] = stack_im_slice
                    for k, v in data_item.items():
                        if k not in out:
                            out[k] = v
                    yield out


class BudSegDataset(data.Dataset):
    """define the Dataset class"""

    def __init__(
        self,
        ids,
        labels,
        data,
        input_transform=None,
        return_id=False,
        extend=0,
        extend_random=True,
    ):
        super(BuddingDataset, self).__init__()
        self._ids = ids
        self._labels = labels
        self._input_transform = input_transform
        self._data = data
        self._return_id = return_id
        self._extend = extend
        self._extend_random = extend_random

    def __getitem__(self, index):
        fname = self._ids[index]
        if self._labels is not None:
            target = self._labels[index]
        data = self._data[index]
        limit = min(target.size(0) + np.random.randint(self._extend), data.size(0))
        data = data[:limit]
        if data.size(0) < target.size(0):
            target = target[: data.size(0)]
        if self._input_transform:
            data, target = self._input_transform(data, target)
        if self._return_id:
            return data, target, fname
        else:
            return data, target

    def __len__(self):
        return len(self._ids)


class CatcherDataset(data.Dataset):
    """define the Dataset class"""

    def __init__(
        self, ids, labels, data_dir, input_transform=None, limit=-1, return_id=False
    ):
        super(CatcherDataset, self).__init__()
        self.ids = ids
        self.labels = labels
        self.data_dir = data_dir
        self.input_transform = input_transform
        self.return_id = return_id
        self.limit = limit

    def __getitem__(self, index):
        fname = self.ids[index]
        if self.labels is not None:
            target = self.labels[index]

        data = read_img(os.path.join(self.data_dir, fname), self.limit)

        if self.input_transform:
            data, target = self.input_transform(data, target)
        if self.return_id:
            return data, target, fname
        else:
            return data, target

    def __len__(self):
        return len(self.ids)


class SimpleStackImgDataset(data.Dataset):
    """Simple versin of the stacked image dataset for testing only."""

    def __init__(self, image_dir, meta, input_transform=None):
        super(SimpleStackImgDataset, self).__init__()
        self.meta = meta
        self.input_transform = input_transform
        self.image_dir = image_dir

    def __getitem__(self, index):
        row = self.meta.iloc[index]
        filepath = os.path.join(self.image_dir, row["id"])
        image = cv2.imread(filepath, -1)
        image = image.reshape(-1, image.shape[1], image.shape[1])
        image = np.transpose(image, [1, 2, 0])
        image = self.input_transform(image=image)["image"]
        image = np.transpose(image, [2, 0, 1])
        mid = image
        left = np.concatenate([image[None, 0], image[:-1]], axis=0)
        right = np.concatenate([image[1:], image[None, -1]], axis=0)

        stacked_image = np.concatenate(
            [
                np.expand_dims(left, 1),
                np.expand_dims(mid, 1),
                np.expand_dims(right, 1),
            ],
            axis=1,
        )

        return {"id": row["id"], "image": mid, "stacked_image": stacked_image}

    def __len__(self):
        return self.meta.shape[0]
