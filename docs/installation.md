# Installation

DynaST requires **Python ≥ 3.10** and **PyTorch ≥ 2.0**. A CUDA-capable GPU is
recommended for full-scale tissues; CPU execution is supported for compact
benchmarks, pretrained checkpoint inference, and unit tests.

## Install from PyPI

DynaST is published on PyPI under the distribution name **`dynast-4d`** (imported
in Python as `import dynast`):

```bash
pip install dynast-4d
```

> **Tip (GPU PyTorch):** If PyTorch is not yet installed in your environment,
> install the CUDA build from [pytorch.org](https://pytorch.org/get-started/locally/)
> first, then run `pip install dynast-4d`.

## Optional Extras

| Extra | PyPI Command | Source Command | Includes |
| --- | --- | --- | --- |
| Visualization | `pip install "dynast-4d[viz]"` | `pip install -e ".[viz]"` | `plotly`, `imageio`, `Pillow`, `dash` |
| 3D Surface Meshing | `pip install "dynast-4d[mesh]"` | `pip install -e ".[mesh]"` | `open3d` |
| Reproducibility | `pip install "dynast-4d[repro]"` | `pip install -e ".[repro]"` | `statsmodels`, `seaborn`, `gseapy`, `umap-learn`, `zarr`, `openpyxl`, `mpmath` |
| Documentation | `pip install "dynast-4d[docs]"` | `pip install -e ".[docs]"` | `sphinx`, `pydata-sphinx-theme`, `myst-nb`, `sphinx-copybutton`, `sphinx-design` |
| Development | `pip install "dynast-4d[dev]"` | `pip install -e ".[dev]"` | `pytest`, `nbconvert`, `ipykernel` |

## Install from Source (Editable)

For development or running the manuscript reproduction scripts under `reproducibility/`:

```bash
git clone https://github.com/GYQ-form/DynaST.git
cd DynaST
pip install -e ".[viz]"
```

## Conda Environment

```bash
git clone https://github.com/GYQ-form/DynaST.git
cd DynaST
conda env create -f environment.yml
conda activate dynast
```

## Dataset Cache Location

Demo datasets downloaded by `dynast.datasets` (Zenodo DOI:
[10.5281/zenodo.25473831](https://doi.org/10.5281/zenodo.25473831)) are verified
via SHA-256 and cached under `~/.cache/dynast/datasets` by default. Override
this location at any time with:

```bash
export DYNAST_DATA_DIR=/path/to/dynast_data
export DYNAST_RESULTS_DIR=/path/to/dynast_results
```
