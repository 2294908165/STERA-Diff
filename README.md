# STERA-Diff

Implementation of **STERA-Diff: A Conditional Diffusion Model with Spatiotemporal
Embeddings and Residual Attention for Traffic Data Imputation**.

> This repository is a derivative of the official **PriSTI** implementation
> (https://github.com/LMZZML/PriSTI, ICDE 2023). PriSTI is distributed without a
> license file; the inherited files are redistributed here solely for research
> reproducibility, with attribution. See [NOTICE.md](NOTICE.md) before reusing
> this code.

---

## Relationship to PriSTI

This codebase was forked from the PriSTI release. Everything below is new or
substantially modified relative to upstream, and maps to the paper as follows.

| File | Change | Paper |
|---|---|---|
| `layers.py` | Added `MultiHeadAttention`, `ScaledDotProductAttention`, `MultiHeadAttention1`; `nn.MultiheadAttention` replaced so that attention scores are exposed | Eqs. (16)–(18), Algorithm 1 |
| `layers.py` | `TemporalLearning` extended with three gated temporal convolutions (kernels 3/5/7) and a fusion layer | Section 5.3, `TGC` |
| `layers.py` | `LaplacianPE` added | Eq. (10), spatial embedding `E_s` |
| `diff_models.py` | Conditional guidance constructed by `GuidanceConstruct`, then propagated between denoising layers | Eqs. (16)–(18) |
| `main_model.py` | Model wiring for the above | — |
| `generate_adj.py` | Graph spectral (Laplacian eigenvector) computation added | Eq. (10) |
| `dataset_pems04.py`, `dataset_pems08.py`, `exe_pems04.py`, `exe_pems08.py` | **New** — PEMS04 / PEMS08 support; upstream only covers AQI-36, METR-LA, PEMS-BAY | Section 6.1 |
| `prepare_meanstd.py` | **New** — generates `*_meanstd.pk` for all four datasets; upstream has no generator for PEMS-BAY or PEMS08 | — |
| `mean_std.py` | Unchanged from the authors' working copy; generates the PEMS04 statistics only | — |

Unchanged from upstream: `utils.py`, `exe_metrla.py`, `exe_pemsbay.py`,
`dataset_metrla.py`, `dataset_pemsbay.py`. A full machine-generated diff against
the upstream release is in [`docs/changes_vs_PriSTI.diff`](docs/changes_vs_PriSTI.diff).

---

## Environment

Experiments were run on a single NVIDIA RTX 3090 (24 GB), an AMD EPYC 7502
32-core processor, and 256 GB RAM, under Windows. The package versions below are
the exact ones used for the reported results.

| Package | Version |
|---|---|
| Python | 3.9.25 |
| PyTorch | 2.8.0 + cu128 |
| CUDA | 12.8 |
| cuDNN | 9.10.2 |
| NumPy | 1.26.4 |
| pandas | 2.3.3 |
| SciPy | 1.13.1 |
| scikit-learn | 1.6.1 |
| PyYAML | 6.0.3 |
| torchcde | 0.2.5 |

```cmd
pip install -r requirements.txt
:: or
conda env create -f environment.yml
```

`torchcde` is required by `dataset_pems04.py` / `dataset_pems08.py`.

---

## Data

See [`data/README.md`](data/README.md). Short version:

1. Download METR-LA / PEMS-BAY (from `liyaguang/DCRNN`) and PEMS04 / PEMS08
   (from `Davidham3/ASTGCN`) into `data/` using the documented layout.
2. Generate the normalisation statistics:

```cmd
python prepare_meanstd.py --dataset all
```

---

## Training

```cmd
python exe_metrla.py  --device cuda:0 --missing_pattern block --config metrla.yaml
python exe_pemsbay.py --device cuda:0 --missing_pattern block --config pemsbay.yaml
python exe_pems04.py  --device cuda:0 --missing_pattern block --config pems04.yaml
python exe_pems08.py  --device cuda:0 --missing_pattern block --config pems08.yaml
```

Use `--missing_pattern point` for the random point-missing setting. Each run
writes to `./save/<dataset>_<pattern>_<timestamp>/`, together with the resolved
`config.json` and a `test_model.log`.

`--config` must point at one of the per-dataset files. `config/traffic.yaml` is
the authors' original working copy and is kept only for reference: its
`beta_end` is set to 0.5, which is the value used for PEMS04 / PEMS08, **not**
for METR-LA / PEMS-BAY.

### Key arguments

| Argument | Default | Meaning |
|---|---|---|
| `--config` | `traffic.yaml` | config file under `config/` |
| `--device` | `cuda:0` | torch device |
| `--missing_pattern` | `point` | `block` or `point` |
| `--targetstrategy` | `random` | masking strategy used during training |
| `--seed` | `42` | seeds numpy / torch / cuda |
| `--nsample` | `100` | number of samples drawn for probabilistic metrics |
| `--modelfolder` | `""` | if set, skip training and evaluate `./save/<folder>/model.pth` |

### Inference with a trained model

```cmd
python exe_metrla.py --device cuda:0 --modelfolder 'metrla_block_20260318_101530'
```

---

## Reproducing the reported results

### Tables 2, 3 — MAE and MSE

Single run per dataset and pattern, with `--seed 42`:

```cmd
python exe_metrla.py  --device cuda:0 --missing_pattern block --config metrla.yaml
python exe_metrla.py  --device cuda:0 --missing_pattern point --config metrla.yaml
:: ... same for pemsbay / pems04 / pems08
```

### Table 4 — CRPS

Five runs per setting, then aggregate:

```cmd
for %S in (42 43 44 45 46) do python exe_metrla.py --device cuda:0 ^
    --missing_pattern block --config metrla.yaml --seed %S --nsample 100
```

### Tables 5, 6 — ablation

The seven variants are produced by editing the model configuration. The
residual-attention variant is handled by a single flag at the top of
`layers.py`:

```python
USE_RESIDUAL_ATTENTION = True   # False reproduces "w/o RA"
```

The remaining variants correspond to removing `E_t` (`w/o TC`), `E_s`
(`w/o SC`), the gated temporal convolution (`w/o TGC`), the spatial graph
convolution (`w/o SGC`), temporal attention (`w/o Attn_tem`) and spatial
attention (`w/o Attn_spa`) in `layers.py` / `config/*.yaml`.

### Tables 7–10 — sensitivity to k, d, beta_T

`k` is `diffusion.proj_t`, `d` is `diffusion.channels`, `beta_T` is
`diffusion.beta_end`. Sweep the values in the corresponding config file.

---

## Missing-pattern generation

Masks are generated once per dataset by `sample_mask` in each `dataset_*.py`,
using a fixed seed (`SEED = 9101112`). Because the seed is fixed and the mask is
built from the raw series, **the same mask is used for the train, validation and
test splits and for every method compared** — no method sees a different
missingness pattern.

Parameters actually used per dataset:

| Dataset | Series shape | block: `p_noise` | block: contiguous block length | point: `p_noise` |
|---|---|---|---|---|
| METR-LA | (34272, 207) | 0.9 | 12 – 48 steps | 0.9 |
| PEMS-BAY | (52116, 325) | 0.05 | 12 – 48 steps | 0.25 |
| PEMS04 | (16992, 307) | 0.9 | 12 – 48 steps | 0.9 |
| PEMS08 | (17856, 170) | 0.05 | 12 – 48 steps | 0.25 |

`p_noise` is the per-entry random missing probability applied in addition to the
contiguous blocks. Values are read directly from the `sample_mask(...)` calls in
each dataset module.

> Note: METR-LA and PEMS04 are evaluated at a much higher missing rate (~90%)
> than PEMS-BAY and PEMS08 (~5% for block, 25% for point). The per-dataset
> numbers in the paper's tables are therefore not measured at a common missing
> rate; see the paper's missing-rate study for the matched-rate comparison.

Evaluation windows are 24 time steps (`eval_length=24`) with a 70/10/20
train/validation/test split.

---

## Citation

```bibtex
TODO
```

## License

See [NOTICE.md](NOTICE.md). Files newly created or substantially rewritten by the
authors of this paper are released under the MIT License ([LICENSE](LICENSE)).
Files inherited from PriSTI are redistributed for academic reproducibility only
and remain subject to the upstream authors' terms.
