# Notices and attribution

## Upstream work

This repository is a derivative of the official implementation of **PriSTI**:

> PriSTI: A Conditional Diffusion Framework for Spatiotemporal Imputation
> Mingzhe Liu, Han Huang, Hao Feng, Leilei Sun, Bowen Du, Yanjie Fu (ICDE 2023)
> https://github.com/LMZZML/PriSTI

The upstream repository **does not carry a license file**, which under default
copyright terms means all rights are reserved by its authors. The upstream files
are redistributed here solely so that the results in our paper can be reproduced,
with full attribution. If you intend to reuse this code beyond academic
reproduction, please obtain permission from the PriSTI authors.

## Covered by this repository's MIT license

Files newly added, or modified to the point of being substantially new work, by
the authors of STERA-Diff:

- `layers.py` (custom multi-head attention, score propagation, gated temporal
  convolution, Laplacian positional encoding)
- `main_model.py`
- `diff_models.py`
- `generate_adj.py`
- `dataset_pems04.py`, `dataset_pems08.py`
- `exe_pems04.py`, `exe_pems08.py`
- `mean_std.py`, `prepare_meanstd.py`
- `config/*.yaml`
- `README.md`, `NOTICE.md`, `requirements.txt`, `environment.yml`

## Not covered — inherited from upstream

- `utils.py`
- `dataset_metrla.py`, `dataset_pemsbay.py`
- `exe_metrla.py`, `exe_pemsbay.py`

## Third-party datasets

METR-LA, PEMS-BAY, PEMS04 and PEMS08 are third-party datasets and are **not**
redistributed here. See `data/README.md` for download instructions and the
original citations.
