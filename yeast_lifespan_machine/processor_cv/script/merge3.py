#!/usr/bin/env python
import argparse
import collections
from operator import itemgetter
import os
import pickle
import re

import numpy as np
import pandas as pd

# from numba import double
# from numba.decorators import jit, autojit

# from lifelines import KaplanMeierFitter
# import matplotlib

# matplotlib.use("agg")
# %matplotlib inline
# from matplotlib import pyplot as plt
# import seaborn as sns

import peakutils

_SEP_ = ":::"

print("Starting...")
parser = argparse.ArgumentParser(
    description="generate jobs for preprocessing of the images"
)
parser.add_argument("-result_dir", type=str, default=None, help="result dir")
parser.add_argument(
    "-out_file",
    type=str,
    default=None,
    help="working directory, default current directory",
)
parser.add_argument(
    "-cnt_file", type=str, default="bud_cnt.hdf5", help="output the cnts in hdf format"
)
parser.add_argument(
    "-dw_file",
    type=str,
    default="dw_event.pkl",
    help="output the death/washout event in hdf format",
)
parser.add_argument(
    "-map_to_condition",
    type=str,
    default="False",
    help="whether tomap the sample ids to conditin",
)
parser.add_argument(
    "-death_thr", type=float, default=0.2, help="cutoff for death event threshold"
)
parser.add_argument(
    "-washout_thr", type=float, default=0.2, help="cutoff for washout event threshold"
)
parser.add_argument(
    "-min_peak_dist", type=int, default=20, help="minimum peak distances"
)
parser.add_argument(
    "-olap_thr",
    type=int,
    default=15,
    help="overlapping death washout peak distance threshold",
)
parser.add_argument(
    "-restart_thr",
    type=int,
    default=50,
    help="if washout event happens within restart_thr, a additional event"
    "will be counted",
)
args = parser.parse_args()


def read_prediction(fname):
    with open(fname, "rb") as f:
        pred = pickle.load(f)
    sample_id = pred["id"]
    rslt_list = pred["prediction"]
    rslt_tensor_list = rslt_list[0]

    if isinstance(rslt_tensor_list, list):
        for i in range(1, len(rslt_list)):
            for j in range(len(rslt_tensor_list)):
                rslt_tensor_list[j] += rslt_list[i][j]

        for j in range(len(rslt_tensor_list)):
            rslt_tensor_list[j] /= len(rslt_list)

        sample_id = [s.replace(".pkl", "") for s in sample_id]
        sample_id = [s.replace(".jpg", "") for s in sample_id]
        return sample_id, rslt_tensor_list

    return sample_id, rslt_list


def read_prediction_v2(fname):
    with open(fname, "rb") as f:
        pred = pickle.load(f)

    sample_id_list = []
    rslt_tensor_list = []
    for item in pred:
        # hack to use ':::' as separator, the file name should not containt it
        sample_id = _SEP_.join([item["id"], item["z"], item["c"]])
        sample_id_list.append(sample_id)
        rslt_tensor_list.append(item["prediction"])

        sample_id = [s.replace(".pkl", "") for s in sample_id]
        sample_id = [s.replace(".jpg", "") for s in sample_id]

    return sample_id_list, rslt_tensor_list


def read_prediction_list(flist, version="v2"):
    rslt = collections.defaultdict(list)
    for f in flist:
        if version == "v2":
            prediction = read_prediction_v2(f)
        else:
            prediction = read_prediction(f)
        for sid, tensor in zip(*prediction):
            rslt[sid].append(tensor)
    return rslt


def avg_array(array_list):
    tmp = [x[None:] for x in array_list]
    tmp = np.concatenate(tmp, axis=0)
    return np.mean(tmp, axis=0)


def avg_prediction(prediction_dict):
    return {k: avg_array(v).squeeze() for k, v in prediction_dict.items()}


def get_bud_count_prediction(fname):
    sample_id, rslt_tensor_list = read_prediction(fname)
    budcnt = {sid: rslt.flatten() for sid, rslt in zip(sample_id, rslt_tensor_list)}
    return budcnt


def compute_counts(prediction_dict, file_name=None):
    max_prediction_len = max([x.shape[0] for x in prediction_dict.values()])
    cnts = np.zeros((len(prediction_dict), max_prediction_len), dtype=np.float32)
    colnames = []
    for j, (k, v) in enumerate(prediction_dict.items()):
        v = v.reshape(-1).astype(np.float32)
        colnames.append(k)
        cnts[j, : len(v)] = v
        if len(v) < cnts.shape[1]:
            cnts[j, len(v) :] = v[-1]
        j += 1
    df = pd.DataFrame(data=cnts, index=colnames)
    if file_name:
        df.to_hdf(path_or_buf=file_name, key="bud_cnt")
    return df


def compute_budding_prob(cnts):
    """Undo the cumsum to get individual budding probability for each frame."""
    cnts_np = cnts.values
    cnts_np[:, 1:] -= cnts_np[:, :-1]
    return pd.DataFrame(data=cnts_np, index=cnts.index)


def compute_cnt_qc(x):
    if x.ndim == 2:
        x = np.sort(x, axis=1)
        x_sum = np.sum(x, axis=1).reshape((-1, 1))
        y = x_sum - np.cumsum(x, axis=1)
        x[:, 1:] -= x[:, :-1]
        area = np.sum(y * x, axis=1).reshape((-1, 1)) / x_sum
    elif x.ndim == 1:
        x = np.sort(x)
        x_sum = np.sum(x)
        y = x_sum - np.cumsum(x)
        x[1:] -= x[:-1]
        area = np.sum(y * x) / x_sum
    else:
        raise ValueError("input array dim must be 1 or 2")
    return area.squeeze()


def compute_cnt_qc_by_event(df, budding_prob_df):
    if len(df) == 0:
        # No called events (e.g. a short experiment or one with no detected
        # budding). ``DataFrame.apply(..., axis=1)`` on an empty frame returns an
        # empty DataFrame, not a Series, which cannot be assigned to a single
        # column — so set an empty column explicitly and return it.
        df["count_qc_event"] = pd.Series(dtype=float, index=df.index)
        return df["count_qc_event"]
    count_qc_event = df.apply(
        lambda r: compute_cnt_qc(
            budding_prob_df.loc[r["sid"], r["start"] : r["end"]].values
        ),
        axis=1,
    )
    df["count_qc_event"] = count_qc_event
    return count_qc_event


def budding_location(cnt):
    cnt = np.round(cnt.reshape(-1)).astype(np.int16)
    # cnt_1 = np.zeros_like(cnt)
    # cnt_1[1:] = cnt[:-1]
    return cnt[1:] - cnt[:-1] == 1


def calc_rate(v, window_size=3):
    """calculate the rate of budding from a bud location boolean vector."""
    locs = np.where(v)[0]
    if len(locs) <= window_size:
        return [len(locs) / len(v)]
    else:
        return [
            window_size / (locs[i + window_size] - locs[i])
            for i in range(len(locs) - window_size)
        ]


def compute_budding_rates(cnt_dict, prediction_df, window_size=3):
    budding_loc_dict = {k: budding_location(v) for k, v in cnt_dict.items()}
    result = []
    result_str = []
    for _, row in prediction_df.iterrows():
        sid = row["sid"]
        start = row["start"]
        end = row["end"]
        budding_loc = budding_loc_dict[sid][start:end]
        rates = calc_rate(budding_loc)
        tmp = {col: row[col] for col in prediction_df.columns}
        tmp["budding_rate_list"] = rates
        rates_str = ",".join(["%0.3g" % r for r in rates])
        result.append(tmp)
        result_str.append(rates_str)
    prediction_df["budding_rate_list"] = result_str
    return result


def save_dw_prediction(prediction_dict, peaks_dict, file_name):
    output = collections.defaultdict(dict)
    for sid, prediction in prediction_dict.items():
        output[sid]["raw_x"] = prediction[:, 0]
        output[sid]["raw_w"] = prediction[:, 1]
        output[sid]["x_peaks"] = peaks_dict[sid]["x"]
        output[sid]["w_peaks"] = peaks_dict[sid]["w"]
    with open(file_name, "wb") as f:
        pickle.dump(output, f)


def get_prediction_list(out_dir):
    print(out_dir)
    dw_list = []
    cnt_list = []
    for entry in os.scandir(out_dir):
        if entry.is_file():
            if re.match("^dw", entry.name):
                dw_list.append(entry.path)
            if re.match("^cnt", entry.name):
                cnt_list.append(entry.path)
    return cnt_list, dw_list


def check_next_event(event, i, olap_thr=15):
    """check whether next event is within olap_thr with the current event"""
    if len(event) > i + 1:
        e1 = event[i]
        e2 = event[i + 1]
        if e2[0] - e1[0] < olap_thr:
            if e1[3] == "w" and e2[3] == "x":
                e1[3] = "wx"


# @jit
# def resolve_olap_jit(events1, events2, thr, w1=1, w2=1):
#     for e1 in events1:
#         for e2 in events2:
#             if e2[0] > e1[1] or e2[3]:
#                 break
#             if e2[1] < e1[0]:
#                 continue
#             olap_len = min(e1[1], e2[1]) - max(e1[0], e2[0])
#             if olap_len > thr:
#                 if w1 * e1[2] > w2 * e2[2]:
#                     e2[3] = False
#                 else:
#                     e1[3] = False
#                 if not e1[3]:
#                     break
#     return events1, events2


# def resolve_olap(events1, events2, thr, w1=1, w2=1):
#     events1, events2 = resolve_olap_jit(events1, events2, thr, w1, w2)
#     new_events1 = [e for e in events1 if e[3]]
#     new_events2 = [e for e in events2 if e[3]]
#     return new_events1, new_events2


def detect_peaks(
    event_pred,
    cnts,
    death_thr=0.2,
    washout_thr=0.2,
    min_peak_dist=20,
    olap_thr=15,
    restart_thr=50,
):
    cnts = cnts.ravel()
    death_peaks = peakutils.indexes(
        event_pred[:, 0],
        thres=death_thr / max(event_pred[:, 0]),
        min_dist=min_peak_dist,
    )
    washout_peaks = peakutils.indexes(
        event_pred[:, 1],
        thres=washout_thr / max(event_pred[:, 1]),
        min_dist=min_peak_dist,
    )

    death_events = [
        [idx, event_pred[idx, 0], round(cnts[idx]), "x"] for idx in death_peaks
    ]
    washout_events = [
        [idx, event_pred[idx, 1], round(cnts[idx]), "w"] for idx in washout_peaks
    ]

    empty_events = [
        event_pred.shape[0] - 1,
        -1,
        round(cnts[event_pred.shape[0] - 1]),
        "e",
    ]

    # all_events = death_events + washout_events
    all_events = washout_events + death_events + [empty_events]
    all_events.sort(key=itemgetter(0))

    for i in range(1, len(all_events)):
        all_events[i][2] -= all_events[i - 1][2]

    kept_events = []

    n_events = len(all_events)
    e = all_events[0]
    if e[3] == "x":
        kept_events.append([0] + e)
    elif e[3] == "w":
        check_next_event(all_events, 0, olap_thr)
        kept_events.append([0] + e)
        if e[0] < restart_thr and n_events > 1 and e[3] != "wx":
            e1 = all_events[1]
            check_next_event(all_events, 1, olap_thr)
            kept_events.append([e[0]] + e1)

    return kept_events, {"x": death_peaks, "w": washout_peaks}


# def plot_count_qc(df):
#     # Though it may not be important, since each catcher can have multiple entries, this is to
#     # deduplicate the df
#     df2 = (
#         df.groupby(["sample_id", "exp_name", "channel"])["count_qc"]
#         .mean()
#         .reset_index()
#     )
#     groups = df2.groupby(["exp_name", "channel"])
#     nrow = math.ceil(len(groups) / 4)
#     fig, ax = plt.subplots(nrow, 4, figsize=(16, 4 * nrow), squeeze=False)
#     for i, (name, grp) in enumerate(groups):
#         if len(grp) < 10:
#             continue
#         ridx = i // 4
#         colidx = i % 4
#         sns.distplot(grp["count_qc"], ax=ax[ridx, colidx])
#         ax[ridx, colidx].set(xlim=(0, 0.8))
#         ax[ridx, colidx].set(ylim=(0, 6))
#         ax[ridx, colidx].set_title("Exp: %s -- Channel: %d" % name)
#     plt.tight_layout()
#     fig.savefig("plots/QC_count_qc_distplot.png", dpi=72)
#     # fig.savefig('plots/QC_count_qc_distplot.pdf', dpi=300, format='pdf')


# def plot_budding_mean(bud_prob_df, grouping):
#     groups = bud_prob_df.groupby(grouping)
#     nrow = math.ceil(len(groups) / 4)
#     fig, ax = plt.subplots(nrow, 4, figsize=(16, 4 * nrow), squeeze=False)
#     x = np.arange(bud_prob_df.shape[1])
#     for i, (name, grp) in enumerate(groups):
#         ridx = i // 4
#         colidx = i % 4
#         ax[ridx, colidx].plot(x, grp.mean(axis=0))
#         ax[ridx, colidx].set(ylim=(0, 0.4))
#         ax[ridx, colidx].set_title("Exp: %s -- Channel: %d" % name)
#     plt.tight_layout()
#     # fig.savefig('plots/QC_bud_mean.pdf', dpi=300, format='pdf')
#     fig.savefig("plots/QC_bud_mean.png", dpi=72)


# def plot_boxplot(df, col):
#     fig, ax = plt.subplots(2, figsize=(10, 7))
#     explist = np.unique(df["exp_condition"])
#     col2exp = {col: exp for col, exp in zip(df[col], df["exp_condition"])}
#     pal = sns.color_palette("hls", len(explist))
#     exp2color = {exp: color for exp, color in zip(explist, pal)}
#     col2color = {col: exp2color[exp] for col, exp in col2exp.items()}
#     sns.boxplot(x=df[col], y=df["bud_rate"], ax=ax[0], palette=col2color)
#     sns.boxplot(x=df[col], y=df["bud_cnt"], ax=ax[1], palette=col2color)
#     ax[0].set_title("%s vs. Bud Rate" % col)
#     plt.setp(ax[0].xaxis.get_majorticklabels(), rotation=70)

#     ax[1].set_title("%s vs. Bud Count" % col)
#     plt.setp(ax[1].xaxis.get_majorticklabels(), rotation=70)
#     # plt.xlabel('xlabel', fontsize=10)
#     plt.tight_layout()
#     col = col.replace(" ", "_")

#     # fig.savefig('plots/QC_%s_exp_condition.pdf' % col, dpi=300, format='pdf')
#     fig.savefig("plots/QC_%s_exp_condition.png" % col, dpi=72)


# def plot_KM(df, qc_cut_off=0):
#     kmf = KaplanMeierFitter()
#     if qc_cut_off > 0:
#         df = df[df["count_qc_event"] > qc_cut_off]
#     group1 = df.groupby("exp_name")
#     for exp_name, group in group1:
#         fig, ax = plt.subplots(figsize=(10, 8))
#         group2 = group.groupby("exp_condition")
#         for exp_condition, grp2 in group2:
#             kmf.fit(
#                 grp2["bud_cnt"].values, grp2["is_death"].values, label=exp_condition
#             )
#             kmf.plot(ax=ax)
#         ax.set_title(exp_name)
#         exp_name = exp_name.replace(" ", "_")
#         # fig.savefig('plots/KM_%s.pdf' % exp_name, dpi=300, format='pdf')
#         fig.savefig("plots/KM_%s.png" % exp_name, dpi=72)


# def make_plots(df, budding_prob):
#     if not os.path.exists("plots"):
#         os.makedirs("plots")
#     if "exp_condition" in df.columns:
#         plot_boxplot(df, "pos")
#         plot_boxplot(df, "channel")
#         plot_KM(df)

#     if "exp_name" in df.columns and "channel" in df.columns:
#         group = df.groupby(["sample_id", "channel"])
#         id2channel = {id_: channel for (id_, channel), _ in group}
#         # print(id2channel)
#         bud_mask = budding_prob.index.isin(id2channel)
#         channels = np.array([id2channel[x] for x in budding_prob.index[bud_mask]])

#         group = df.groupby(["sample_id", "exp_name"])
#         id2exp = {id_: exp for (id_, exp), _ in group}
#         exps = np.array([id2exp[x] for x in budding_prob.index[bud_mask]])

#         plot_budding_mean(budding_prob[bud_mask], (exps, channels))


def get_metric(df):
    event_counts = collections.Counter(df["event_type"])
    if event_counts["x"] > 0:
        dw_w_x_ratio = event_counts["w"] / event_counts["x"]
    else:
        dw_w_x_ratio = -1
    data = dict(
        count_qc_less_02=np.sum(df["count_qc"] < 0.2) / (df.shape[0] + 0.01),
        count_qc_mean=np.mean(df["count_qc"]),
        dw_pct_w=event_counts["w"] / df.shape[0],
        dw_pct_x=event_counts["x"] / df.shape[0],
        dw_pct_e=event_counts["e"] / df.shape[0],
        dw_pct_wx=event_counts["wx"] / df.shape[0],
        dw_w_x_ratio=dw_w_x_ratio,
        bud_rate_mean=df["bud_rate"].mean(),
        bud_cnt_mean=df["bud_cnt"].mean(),
    )
    return pd.Series(data=data)


def compute_qc_metric(df):
    if "exp_condition" in df.columns:
        grpby_cols = ["exp_condition", "channel"]
    elif "channel" in df.columns:
        grpby_cols = "channel"
    else:
        return None
    tmp_df = df.copy()
    groups = tmp_df.groupby(grpby_cols)
    qc_df = groups.apply(get_metric).reset_index()
    qc_df = qc_df.sort_values(by="channel")
    return qc_df


def main():
    print("Loading counts...")
    cnt_list, dw_list = get_prediction_list(args.result_dir)
    assert cnt_list, "no count predictions"
    assert dw_list, "no event predictions"
    cnt_prediction = read_prediction_list(cnt_list)
    avg_cnt_prediction = avg_prediction(cnt_prediction)
    dw_prediction = read_prediction_list(dw_list)
    avg_dw_prediction = avg_prediction(dw_prediction)
    print("  Done")
    # Compute the counting statistics and bud qc value
    print("Compute conting stats and bud qc values")
    count_df = compute_counts(avg_cnt_prediction, args.cnt_file)
    budding_prob = compute_budding_prob(count_df)
    count_qc = compute_cnt_qc(budding_prob.values)
    count_qc = pd.Series(count_qc, index=budding_prob.index)
    print("  Done")
    opt = dict(
        death_thr=args.death_thr,
        washout_thr=args.washout_thr,
        min_peak_dist=args.min_peak_dist,
        olap_thr=args.olap_thr,
        restart_thr=args.restart_thr,
    )
    print("Calling predictions")
    called_predictions = {}
    called_peaks = {}
    # called_predictions = {sid:detect_peaks(dw_pred, avg_cnt_prediction[sid], **opt)
    # for sid,dw_pred in avg_dw_prediction.items()}
    for sid, dw_pred in avg_dw_prediction.items():
        events, peaks = detect_peaks(dw_pred, avg_cnt_prediction[sid], **opt)
        called_predictions[sid] = events
        called_peaks[sid] = peaks
    print("  Done")
    if args.dw_file is not None:
        save_dw_prediction(avg_dw_prediction, called_peaks, args.dw_file)

    flattened_prediction = [
        [sid] + sid.split(_SEP_) + row
        for sid, v in called_predictions.items()
        for row in v
    ]

    prediction_df = pd.DataFrame(
        flattened_prediction,
        columns=[
            "sid",
            "sample_id",
            "z",
            "c",
            "start",
            "end",
            "score",
            "bud_cnt",
            "event_type",
        ],
    )
    prediction_df["is_death"] = (prediction_df["event_type"] == "x") | (
        prediction_df["event_type"] == "wx"
    )

    prediction_df["score"] = prediction_df["score"].map(lambda x: "%.2f" % x)
    prediction_df["bud_rate"] = prediction_df["bud_cnt"] / (
        prediction_df["end"] - prediction_df["start"] + 1
    )

    print("Compute budding rates")
    budding_rates_list = compute_budding_rates(avg_cnt_prediction, prediction_df)

    with open("budding_rates.pkl", "wb") as f:
        pickle.dump(budding_rates_list, f)

    # prediction_df['pos'] = prediction_df['file_name'].str.replace('c\d.*',
    #'').str.replace('^Pos', '').astype(np.int)
    # p = re.compile("Pos(\d+)")
    # prediction_df["pos"] = prediction_df["sample_id"].map(
    #     lambda x: int(p.search(x).group(1))
    # )

    prediction_df["count_qc"] = prediction_df["sid"].map(count_qc)
    _ = compute_cnt_qc_by_event(prediction_df, budding_prob)

    qc_df = compute_qc_metric(prediction_df)
    if qc_df:
        qc_df.to_csv("qc_metric.csv", index=False, float_format="%.4f")

    del prediction_df["sid"]
    prediction_df.to_csv(args.out_file, index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
