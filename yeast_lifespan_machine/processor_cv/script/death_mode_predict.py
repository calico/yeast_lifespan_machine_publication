from __future__ import print_function
from __future__ import absolute_import
from __future__ import division

import argparse
import importlib
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.data import DataLoader
import torch.backends.cudnn as cudnn

from yeast_lifespan_machine.processor_cv.script.util import Transpose, Resize, CropInput
from yeast_lifespan_machine.processor_cv.script.death_mode_dataset import DeathModeDataset
from yeast_lifespan_machine.processor_cv.script import img_aug

cudnn.benchmark = True
# check if gpu is available
cuda = torch.cuda.is_available()
if __name__ == "__main__":
    # Training settings
    parser = argparse.ArgumentParser(description="Death mode prediction")
    parser.add_argument("-seed", type=int, default=13345, help="seed for random")
    parser.add_argument(
        "-model", type=str, default="model/model01.py", help="model definition"
    )
    parser.add_argument(
        "-checkpoint", type=str, default="model.pth", help="saved model checkpoint"
    )
    parser.add_argument("-data_dir", type=str, default="", help="data_dir")
    parser.add_argument("-out_dir", type=str, default="", help="output dir")
    parser.add_argument(
        "-out_prefix", type=str, default="prediction.txt", help="output file"
    )
    parser.add_argument(
        "-offset",
        type=int,
        default=30,
        help="number of frames around the death position",
    )
    parser.add_argument(
        "-model_id",
        type=int,
        default=-1,
        help="which model to choose from the model string, only"
        "useful for slurm jobs",
    )
    parser.add_argument("-cuda", action="store_true", help="use cuda?")
    parser.add_argument("-test_list", type=str, default="", help="test file list")
    parser.add_argument(
        "-write_batch", type=int, default=1000, help="Write every number of samples"
    )
    parser.add_argument("-chunk_id", type=int, default=1, help="the chunk_id")
    parser.add_argument("-num_chunk", type=int, default=1, help="num of chunk")
    parser.add_argument("-version", type=str, default="v1", help="Version of the model")
    parser.add_argument(
        "-hyperstack", action="store_true", help="The images are stocked in hyperstacks"
    )
    parser.add_argument(
        "-n_input_channel", type=int, default=1, help="number of input channels"
    )
    parser.add_argument(
        "-nThread", type=int, default=0, help="number of threads to use for daa loading"
    )
    parser.add_argument("-batch_size", type=int, default=16, help="batch size")

    opt = parser.parse_args()

    if opt.model_id >= 0:
        model_list = json.loads(opt.model)
        opt.model = model_list[opt.model_id][0]
        opt.checkpoint = model_list[opt.model_id][1]

    print(opt)
    model_file = opt.model.replace("/", ".")
    model_file = re.sub("\.py$", "", model_file)

    m = importlib.import_module(model_file)

    torch.manual_seed(opt.seed)
    if cuda:
        torch.cuda.manual_seed(opt.seed)

    tlist = pd.read_csv(opt.test_list)
    tlist["mode1_prob"] = 0.0
    tlist["mode2_prob"] = 0.0
    tlist["predicted_mode"] = "-1"

    tlist_x = tlist[tlist["event_type"].isin({"x", "wx"})].copy()

    if opt.num_chunk > 1:
        if opt.chunk_id >= opt.num_chunk:
            print(
                "chunk id %d out of the available number of chunks %d "
                % (opt.chunk_id, opt.num_chunk)
            )
            sys.exit(1)
        chunk_size = math.ceil(tlist_x.shape[0] / opt.num_chunk)
        chunk_start = opt.chunk_id * chunk_size
        chunk_end = min(chunk_start + chunk_size, tlist_x.shape[0])
        tlist_x = tlist_x.iloc[chunk_start:chunk_end]

    # tlist_x = tlist_x.iloc[:64]

    ###data augmentation
    def jitterFunc(srcWidth, srcHeight, outWidth, outHeight):
        return img_aug.getJDTransform3(
            srcWidth,
            srcHeight,
            outWidth,
            outHeight,
            0.88,
            1.12,
            0.88,
            1.12,
            True,
            math.pi / 12,
        )

    if m.jitterFunc is not None:
        jitter = m.jitterFunc
    else:
        jitter = jitterFunc

    warp = img_aug.WarpAffine(m.sampleSize[1], m.sampleSize[2], jitter, 0, False, False)

    # transform_ops = [warp, tfm.GCN(), Squeeze()]
    # transform_ops = [Transpose(1, 2, 0), warp, img_aug.GCN(channel_last=True),
    transform_ops = [
        Transpose(1, 2, 0),
        Resize(m.sampleSize[1], m.sampleSize[2]),
        img_aug.GCN(channel_last=True),
        Transpose(2, 0, 1),
    ]

    transform_ops = [CropInput(144, 144)] + transform_ops

    img_tfm = img_aug.Compose(transform_ops)

    print("===> Constructing loader")
    test_set = DeathModeDataset(
        opt.data_dir, tlist_x, offset=opt.offset, input_transform=img_tfm
    )

    testing_data_loader = DataLoader(
        dataset=test_set,
        num_workers=opt.nThread,
        batch_size=opt.batch_size,
        shuffle=False,
    )

    print("===> Reading the  model")
    # model = m.Net(opt.n_input_channel, 2, "res18")
    model = m.Net(opt.n_input_channel, 2, "res34")
    checkpoint = torch.load(
        opt.checkpoint, map_location="cuda:0" if cuda else "cpu", weights_only=True
    )
    model.load_state_dict(checkpoint)

    model.eval()

    if cuda:
        model = model.cuda()

    def prepare_data(inp, to_gpu):
        if to_gpu:
            if isinstance(inp, list):
                inp = [_.cuda() for _ in inp]
            else:
                inp = inp.cuda()

        if isinstance(inp, list):
            inp = [Variable(_) for _ in inp]
        else:
            inp = Variable(inp)
        return inp

    print("===> testing <===")
    # classes = ['1', '1.5', '2']
    classes = ["2", "1"]
    if not os.path.exists(opt.out_dir):
        os.path.makedirs(opt.out_dir)

    if opt.num_chunk > 1:
        opt.out_prefix = "%s_%s" % (opt.out_prefix, opt.chunk_id)

    with open(os.path.join(opt.out_dir, opt.out_prefix + ".txt"), "w") as f:
        for batch in tqdm(testing_data_loader):
            obs = prepare_data(batch["input"], cuda)
            with torch.no_grad():
                prediction = F.softmax(model(obs).data.cpu(), dim=1)

            prediction = prediction.cpu()

            for i in range(prediction.size(0)):
                file_id = batch["id"][i]
                pred = prediction[i]
                cls = classes[np.argmax(pred)]
                idx = batch["idx"][i].item()
                f.write(
                    "%s\t%s\t%.3f\t%.3f\t%s\n" % (idx, file_id, pred[0], pred[1], cls)
                )
                # TODO(Jun xu) change to the correct order
                tlist_x.iloc[idx, tlist_x.columns.get_loc("mode1_prob")] = pred[
                    1
                ].item()
                tlist_x.iloc[idx, tlist_x.columns.get_loc("mode2_prob")] = pred[
                    0
                ].item()
                tlist_x.iloc[idx, tlist_x.columns.get_loc("predicted_mode")] = cls

    tlist_x.to_csv(
        os.path.join(opt.out_dir, opt.out_prefix + ".csv"),
        float_format="%0.3f",
        index=False,
    )

    tlist.loc[tlist_x.index, "mode1_prob"] = tlist_x["mode1_prob"]
    tlist.loc[tlist_x.index, "mode2_prob"] = tlist_x["mode2_prob"]
    tlist.loc[tlist_x.index, "predicted_mode"] = tlist_x["predicted_mode"]
    tlist.to_csv(os.path.join(opt.out_dir, opt.out_prefix + "_full.csv"), index=False)
