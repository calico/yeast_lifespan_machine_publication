from __future__ import print_function
from __future__ import absolute_import
from __future__ import division

import argparse
import importlib
import json
import math
import os
import pickle
import re
import sys

import numpy as np
import pandas as pd

import cv2

# Use YLM's vendored tifffile (a pinned copy of tifffile 2020.7.4) instead
# of the pip-installed package. YLM made this vendoring decision so the
# whole tetrad ecosystem stays on a known-good tifffile API; using their
# module avoids breakage from upstream tifffile's 2024 removal of the
# `imsave` alias and `compress=` keyword.
from yeast_lifespan_machine.utils import tifffile

import torch
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn

from yeast_lifespan_machine.processor_cv.script.dataset import BuddingDataset

from yeast_lifespan_machine.processor_cv.script.transforms import Compose
from yeast_lifespan_machine.processor_cv.script.transforms import CenterCrop
from yeast_lifespan_machine.processor_cv.script.transforms import Normalize
from yeast_lifespan_machine.processor_cv.script.transforms import Resize
from yeast_lifespan_machine.processor_cv.script.transforms import stack_image

cudnn.benchmark = True
# check if gpu is available
cuda = torch.cuda.is_available()

if __name__ == "__main__":
    # Training settings
    parser = argparse.ArgumentParser(description="Mother cell segmentation")
    parser.add_argument("-batch_size", type=int, default=64, help="input batch size")
    parser.add_argument(
        "-pred_batch_size", type=int, default=128, help="predict batch size"
    )
    parser.add_argument("-cuda", action="store_true", help="use cuda?")
    parser.add_argument(
        "-nThread", type=int, default=0, help="number of threads for data loader to use"
    )
    parser.add_argument("-seed", type=int, default=13345, help="seed for random")
    parser.add_argument(
        "-model", type=str, default="model/model01.py", help="model definition"
    )
    parser.add_argument(
        "-checkpoint", type=str, default="model.pth", help="saved model checkpoint"
    )
    parser.add_argument(
        "-n_input_channel", type=int, default=3, help="number of input channels"
    )
    parser.add_argument("-data_dir", type=str, default="", help="data_dir")
    parser.add_argument("-out_dir", type=str, default="", help="output dir")
    parser.add_argument("-test_list", type=str, default="", help="test file list")
    parser.add_argument(
        "-slice_input", type=str, default=None, help="select the channels from input"
    )
    parser.add_argument(
        "-write_batch", type=int, default=1000, help="Write every number of samples"
    )
    parser.add_argument("-chunk_id", type=int, default=1, help="the chunk_id")
    parser.add_argument("-num_chunk", type=int, default=1, help="num of chunk")
    parser.add_argument(
        "-model_id",
        type=int,
        default=-1,
        help="which model to choose from the model string, only"
        "useful for slurm jobs",
    )
    parser.add_argument(
        "-mask_thr", type=float, default=0.02, help="threshold for mask"
    )
    parser.add_argument("-area_thr", type=float, default=25, help="threshold for area")
    parser.add_argument(
        "-output_type",
        type=str,
        default="mask",
        choices=["mask", "contour"],
        help="output type",
    )
    parser.add_argument("-z_slices", type=str, default="", help="Z slices to predict")
    parser.add_argument("-channels", type=str, default="", help="Channels to predict")
    parser.add_argument("-version", type=str, default="v1", help="Version of the model")
    parser.add_argument(
        "-hyperstack", action="store_true", help="The images are stocked in hyperstacks"
    )

    args = parser.parse_args()

    args.z_slices = [int(x) for x in args.z_slices.split(",") if x]
    args.channels = [int(x) for x in args.channels.split(",") if x]

    if args.model_id >= 0:
        model_list = json.loads(args.model)
        args.model = model_list[args.model_id][0]
        args.checkpoint = model_list[args.model_id][1]

    print(args)
    model_file = args.model.replace("/", ".")
    model_file = re.sub("\.py$", "", model_file)

    m = importlib.import_module(model_file)

    torch.manual_seed(args.seed)
    if cuda:
        torch.cuda.manual_seed(args.seed)

    test_list = pd.read_table(args.test_list, header=None)
    test_list.columns = ["id"]

    if args.num_chunk > 1:
        if args.chunk_id >= args.num_chunk:
            print(
                "chunk id %d out of the available number of chunks %d "
                % (args.chunk_id, args.num_chunk)
            )
            sys.exit(1)
        chunk_size = math.ceil(test_list.shape[0] / args.num_chunk)
        chunk_start = args.chunk_id * chunk_size
        chunk_end = min(chunk_start + chunk_size, test_list.shape[0])
        test_list = test_list.iloc[chunk_start:chunk_end]

    img_aug = Compose(
        [
            CenterCrop(144, 144, channel_last=True),
            Resize((m.sampleSize[1], m.sampleSize[2])),
            Normalize(mean=[0.5], std=[1], max_pixel_value=1),
        ]
    )

    print("===> Loading datasets")
    test_set = BuddingDataset(
        test_list["id"].values,
        args.data_dir,
        input_transform=None,
        z_slices=args.z_slices,
        channels=args.channels,
        img_aug=img_aug,
    )

    test_data_loader = DataLoader(
        dataset=test_set, num_workers=args.nThread, batch_size=1, shuffle=False
    )

    model = m.Net(args.n_input_channel)
    print("===> Reading the  model")
    checkpoint = torch.load(
        args.checkpoint, map_location="cuda:0" if cuda else "cpu", weights_only=True
    )
    print("===> Load the state dict")
    model.load_state_dict(checkpoint)
    print("===> Finish Reading the  model")

    model.eval()

    if cuda:
        model = model.cuda()

    def check_contours(contour_list, area_threshold):
        # check whether the contours minimum area is greater than threshold and
        # remove extra contours
        max_area = -1
        max_contour = None
        valid_contours = []
        if len(contour_list) > 0:
            for cntr in contour_list:
                M = cv2.moments(cntr)
                area = M["m00"]
                if max_area < area:
                    max_area = area
                    max_contour = cntr
        if max_area > area_threshold:
            valid_contours = [max_contour]
        return valid_contours

    def draw_mask(contour_list, width, height, convex=True):
        mask = np.zeros((height, width), dtype=np.uint8)
        draw_func = cv2.fillPoly
        if convex:
            draw_func = cv2.fillConvexPoly
        for cntr in contour_list:
            draw_func(mask, cntr, (1, 1, 1))
        return mask

    print("===> testing <===")
    if not os.path.exists(args.out_dir):
        os.makedirs(args.out_dir)

    chunk_count = 0
    result = {}

    for batch in test_data_loader:
        data = batch["img_stack"]
        for j in range(data.shape[0]):
            image = torch.from_numpy(stack_image(data[j]))
            im_shape = image.shape
            image = image.reshape(-1, *im_shape[-3:])
            num_mini_batch = math.ceil(image.shape[0] / args.pred_batch_size)
            prediction_list = []
            for i in range(num_mini_batch):
                s = i * args.pred_batch_size
                e = s + args.pred_batch_size
                img = image[s:e]
                if cuda:
                    img = img.cuda()

                prediction_list.append(model(img).data.cpu())

            prediction = torch.cat(prediction_list, dim=0).numpy()
            contour_list = []
            mask_list = []

            for i in range(prediction.shape[0]):
                pred = prediction[i].squeeze()
                mask = (pred > args.mask_thr).astype(np.uint8)
                # im, contours, hierarchy=cv2.findContours(mask,
                contours, hierarchy = cv2.findContours(
                    mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
                )
                valid_contours = check_contours(contours, args.area_thr)
                if args.output_type == "mask":
                    mask_list.append(
                        draw_mask(valid_contours, mask.shape[1], mask.shape[0])[None,]
                    )
                else:
                    contour_list.append(valid_contours)

            id_ = batch["file_name"][j]

            z = [int(x) for x in batch["z_slices"][j]]
            c = [int(x) for x in batch["channels"][j]]
            if args.output_type == "mask":
                outfile = os.path.basename(id_)
                outfile = re.sub("\.(jpg|png)$", ".tif", outfile, flags=re.I)
                outfile = os.path.join(args.out_dir, outfile)
                mask_img = np.concatenate(mask_list, 0)
                mask_img = mask_img.reshape(*im_shape[:-3], *mask_img.shape[-2:])
                metadata = {"z_slices": z, "channels": c}
                tifffile.imsave(
                    outfile, mask_img, imagej=True, compress=6, metadata=metadata
                )

            else:
                result[id_] = {"contour": contour_list, "z": z, "c": c}
                if len(result) >= args.write_batch:
                    contour_outfile = os.path.join(
                        args.out_dir,
                        "contour_%03d_%05d.pkl" % (args.chunk_id, chunk_count),
                    )
                    with open(contour_outfile, "wb") as f:
                        pickle.dump(result, f)
                    result = {}
                    chunk_count += 1

        if args.output_type == "contour":
            if len(result) > 0:
                contour_outfile = os.path.join(
                    args.out_dir, "contour_%03d_%05d.pkl" % (args.chunk_id, chunk_count)
                )
                with open(contour_outfile, "wb") as f:
                    pickle.dump(result, f)
