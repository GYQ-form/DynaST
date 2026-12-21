# Installation

DynaST requires **Python ≥ 3.10** and **PyTorch ≥ 2.0**. A CUDA-capable GPU is
recommended for full-scale tissues; CPU execution works for small benchmarks
and unit tests.

## Standard Install

```bash
git clone https://github.com/GYQ-form/DynaST.git
cd DynaST
pip install -e .
```

## Optional Extras

| Extra | Command | Includes |
| --- | --- | --- |
| Visualization | `pip install -e ".[viz]"` | `plotly`, `imageio`, `Pillow`, `open3d`, `dash` |
| Reproducibility | `pip install -e ".[repro]"` | `statsmodels`, `seaborn`, `gseapy`, `umap-learn`, `zarr` |
| Documentation | `pip install -e ".[docs]"` | `sphinx`, `pydata-sphinx-theme`, `myst-nb` |
| Development | `pip install -e ".[dev]"` | `pytest`, `nbconvert`, `ipykernel` |

## Conda Environment

```bash
conda env create -f environment.yml
conda activate dynast
```

## Dataset Cache Location

Demo datasets downloaded by `dynast.datasets` are stored under
`~/.cache/dynast/datasets` by default. Override this path at any time with:

```bash
export DYNAST_DATA_DIR=/path/to/dynast_data
export DYNAST_RESULTS_DIR=/path/to/dynast_results
```
