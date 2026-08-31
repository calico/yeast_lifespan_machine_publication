#!/usr/bin/env python
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import argparse
import importlib
import json
import math
import sys
import re
import time
import pickle


import numpy as np
import pandas as pd

import torch
from torch.autograd import Variable
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader

# import pyimage as pyimg
from yeast_lifespan_machine.processor_cv.script.dataset import BuddingDataset
from yeast_lifespan_machine.processor_cv.script.dataset import hyperstack_data_loader_wrapper

from yeast_lifespan_machine.processor_cv.script import img_aug

# Check for GPU
cuda = torch.cuda.is_available()

cudnn.benchmark = True


parser = argparse.ArgumentParser(description="Barebone testing scripts")
parser.add_argument(
    "-data", type=str, default="data.pkl", help="location of the data corpus"
)
parser.add_argument("-test_list", type=str, default="test.list", help="test list")
parser.add_argument("-batch_size", type=int, default=1, help="batch size")
parser.add_argument(
    "-model", type=str, default="model/model01.py", help="model definition"
)
parser.add_argument(
    "-checkpoint", type=str, default="lstm_model.pt", help="model checkpoint"
)
parser.add_argument(
    "-data_dir", type=str, default="/lustre/junxu/prj/yeast/tracking", help="data dir"
)
parser.add_argument(
    "-model_id",
    type=int,
    default=-1,
    help="which model to choose from the model string, only" "useful for slurm jobs",
)
parser.add_argument(
    "-nThread", type=int, default=0, help="number of threads to use for daa loading"
)
parser.add_argument(
    "-nTTA", type=int, default=1, help="number of test time augmentations"
)
parser.add_argument("-raw_out", type=str, default=None, help="save the raw result file")
parser.add_argument(
    "-hyperstack", action="store_true", help="The images are" "stocked in hyperstacks"
)
parser.add_argument("-z_slices", type=str, default="", help="Z slices to predict")
parser.add_argument("-channels", type=str, default="", help="Channels to predict")
parser.add_argument("-out_dim", type=int, default=1, help="number of output dimensions")
parser.add_argument(
    "-num_input_channel", type=int, default=3, help="number of input image channels"
)
parser.add_argument("-version", type=str, default="v1", help="Version of the model")
parser.add_argument("-chunk_id", type=int, default=1, help="the chunk_id")
parser.add_argument("-num_chunk", type=int, default=1, help="num of chunk")

args = parser.parse_args()

args.z_slices = [int(x) for x in args.z_slices.split(",") if x]
args.channels = [int(x) for x in args.channels.split(",") if x]

# model is a json string and need to be parsed
if args.model_id >= 0:
    model_list = json.loads(args.model)
    args.model = model_list[args.model_id][0]
    args.checkpoint = model_list[args.model_id][1]

model_file = args.model.replace("/", ".")
model_file = re.sub("\.py$", "", model_file)

# print(model_file)
m = importlib.import_module(model_file)


def transform_label(label, l2i, events=None):
    if events is not None:
        label.zero_()
        if len(events["b"]) > 0:
            label[torch.LongTensor(events["b"])] = 1
        return label.cumsum(0).float()
    else:
        return (label == l2i["b"]).cumsum(0).float()


def reshape_input(data, version="v1"):
    if version == "v1":
        data = data.contiguous().view(-1, *data.shape[-3:])
    return data


# TODO this function need to be updated for 1.0 to account or the new
# data shapes and orders
def predict(model, data_loader):
    """Runs the model on the given data."""
    model.eval()
    result = []

    for i, batch in enumerate(data_loader, 1):
        input_data = batch["img_stack"]
        input_data = reshape_input(input_data, args.version)
        z_slices = batch["z"]
        channels = batch["c"]
        ids = batch["file_name"]

        # TODO remove variable for torch 1.0
        inputs = Variable(input_data).cuda() if cuda else Variable(input_data)
        outputs = model(inputs)
        out = outputs.data.squeeze(1).cpu().numpy()

        z_slices_str = ":".join([str(int(x)) for x in z_slices])
        channels_str = ":".join([str(int(x)) for x in channels])

        result.append(
            {"prediction": out, "z": z_slices_str, "c": channels_str, "id": ids[0]}
        )

    return result


def avg_array(array_list):
    array_list = [x.reshape((1, *x.shape)) for x in array_list]
    return np.mean(array_list, axis=0)


def reset_seed():
    ts = int(time.time() * 100)
    torch.manual_seed(ts)
    np.random.seed(ts % (2**32 - 1))


def main():
    test_list = pd.read_csv(args.test_list, header=None).iloc[:, 0]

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
        test_list = test_list.iloc[chunk_start:chunk_end].reset_index(drop=True)

    print("number of test samples %s " % len(test_list))

    test_meta = {"id": test_list, "label": None}
    assert hasattr(m, "jitterFunc"), 'model should have "jitterFunc" attribute'
    jitter = m.jitterFunc

    warp = img_aug.WarpAffine(m.sampleSize[1], m.sampleSize[2], jitter, 0, False, False)
    img_tfm_list = [img_aug.CenterCrop(144, 144), warp, img_aug.GCN()]

    img_tfm = img_aug.Compose(img_tfm_list)

    test_set = BuddingDataset(
        test_meta["id"],
        args.data_dir,
        img_aug=img_tfm,
        z_slices=args.z_slices,
        channels=args.channels,
    )

    test_data_loader = DataLoader(
        dataset=test_set, num_workers=args.nThread, batch_size=1, shuffle=False
    )

    # print(args.checkpoint)
    state_dict = torch.load(
        args.checkpoint, map_location="cuda:0" if cuda else "cpu", weights_only=True
    )

    model_args = dict(
        out_dim=args.out_dim, dropout=0, num_input_channel=args.num_input_channel
    )
    model = m.Net(**model_args)

    model.load_state_dict(state_dict)
    if cuda:
        model.cuda()

    model.batch_size = 1  # to make sure we process all the data
    all_result = []
    avg_result = []

    # TODO This should be changed to store the result in the disk to avoid
    # using too much memory
    for i in range(args.nTTA):
        print("\ntesting round %d\n" % i)
        reset_seed()
        result = predict(model, hyperstack_data_loader_wrapper(test_data_loader))
        all_result.append(result)

    if len(all_result) > 1:
        for i in range(len(all_result[0])):
            item0 = all_result[0][i]
            prediction = [item0["prediction"][None,]]
            for j in range(1, len(all_result)):
                prediction.append(all_result[j][i]["prediction"][None,])
            avg_prediction = np.concatenate(prediction, axis=0).mean(axis=0)
            avg_item = item0
            avg_item["prediction"] = avg_prediction
            avg_result.append(avg_item)
    else:
        avg_result = result

    with open(args.raw_out, "wb") as f:
        pickle.dump(avg_result, f)


if __name__ == "__main__":
    main()
