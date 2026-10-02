# -*- coding: utf-8 -*-
"""Generate the per-dataset normalisation statistics (*_meanstd.pk).

The training/test split used for normalisation is 70/30 over the whole series,
matching `get_mean_std()` in dataset_metrla.py and mean_std.py.

Usage:
    python prepare_meanstd.py --dataset pems04
    python prepare_meanstd.py --dataset pems08
    python prepare_meanstd.py --dataset all

METR-LA also has an equivalent helper built into its dataset module:
    python -c "from dataset_metrla import get_mean_std; get_mean_std()"
"""
import argparse
import os
import pickle

import numpy as np
import pandas as pd


def _save(path, mean, std):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump((mean, std), fh)
    print("saved", path)


def pems(dataset):
    """PEMS04 / PEMS08: npz with key 'data', shape (T, N, 3)."""
    npz = "./data/%s/%s.npz" % (dataset, dataset)
    raw = np.load(npz)["data"][..., 0]          # channel 0 = traffic flow
    train = raw[:int(len(raw) * 0.7)]
    _save("./data/%s/%s_meanstd.pk" % (dataset, dataset.lower()),
          np.mean(train, 0), np.std(train, 0))


def metr():
    """METR-LA / PEMS-BAY: HDF5 with key 'df'."""
    for folder, h5, out in (("metr_la", "metr_la.h5", "metr_meanstd.pk"),
                            ("pems_bay", "pems_bay.h5", "pems_meanstd.pk")):
        path = "./data/%s/%s" % (folder, h5)
        if not os.path.exists(path):
            print("skip (missing):", path)
            continue
        df = pd.read_hdf(path)
        train = df[:int(len(df) * 0.7)].values
        _save("./data/%s/%s" % (folder, out), np.mean(train, 0), np.std(train, 0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="all",
                    choices=["pems04", "pems08", "metrla", "pemsbay", "all"])
    a = ap.parse_args()
    if a.dataset in ("pems04", "all"):
        pems("PEMS04")
    if a.dataset in ("pems08", "all"):
        pems("PEMS08")
    if a.dataset in ("metrla", "pemsbay", "all"):
        metr()
