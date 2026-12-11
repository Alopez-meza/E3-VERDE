<h1 align="center">E(3)-VERDE</h1>

<p align="center">
  <b>A 3D-equivariant neural network for the complete ground- and excited-state redox landscape of organic photocatalysts</b>
</p>

<p align="center">
  Andres C. Lopez, Leticia A. Gomes, and Steven A. Lopez*<br>
  Department of Chemistry &amp; Chemical Biology, Northeastern University, Boston, MA 02115, USA
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2E6B4A"></a>
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-2E6B4A">
  <img alt="PyTorch 2.x" src="https://img.shields.io/badge/PyTorch-2.x-2E6B4A">
  <a href="https://e3nn.org/"><img alt="Built on e3nn" src="https://img.shields.io/badge/built%20on-e3nn-2E6B4A"></a>
  <img alt="CPU and GPU" src="https://img.shields.io/badge/runs%20on-CPU%20%7C%20GPU-2E6B4A">
</p>

<p align="center">
  <img src="assets/e3verde-animation.gif" alt="Animation: a 3D photocatalyst becomes an atom graph, an E(3)-equivariant network passes messages and gives the same output when the molecule is rotated, eight redox properties are predicted, and they map onto oxidative and reductive photocatalytic cycles" width="100%">
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="tutorial/README.md"><b>Tutorial</b></a> ·
  <a href="DOCUMENTATION.md"><b>Documentation</b></a> ·
  <a href="data_/README.md"><b>Paper checkpoints</b></a> ·
  <a href="#citation"><b>Cite</b></a>
</p>

---

## How it works

| | Step | What happens |
|:-:|------|--------------|
| **1** | **3D structure** | Start from the ground-state (S₀) geometry of a photocatalyst (`xyz_S0`). |
| **2** | **Atom graph** | Atoms become nodes; neighbours within a cutoff sphere become edges. Each node gathers messages from its neighbours (message passing). |
| **3** | **E(3)-equivariant network** | Built with [e3nn](https://e3nn.org/): internal 3D features rotate *with* the molecule, so a rotated or translated input gives the **same** prediction. |
| **4** | **8 predictions** | Oxidation and reduction potentials in S₀, S₁ and T₁, plus the S₁ and T₁ 0-0 energies. |
| **5** | **Catalytic cycle** | Together they describe both oxidative and reductive quenching cycles of the photocatalyst. |

<p align="center">
  <img src="Picture1.png" alt="Graphical abstract: molecular input, VERDE GNN, oxidation and reduction potentials" width="760">
</p>

### The eight targets

| State | Oxidation | Reduction | 0-0 energy |
|:-----:|:---------:|:---------:|:----------:|
| **S₀** | `oxS0` | `redS0` | — |
| **S₁** | `oxS1` | `redS1` | `e00S1` |
| **T₁** | `oxT1` | `redT1` | `e00T1` |

All values in eV. One pre-trained checkpoint per target lives in `data_/predict/<target>/verde_best.pt`.

---

## Quick start

**1. Install.** Install [PyTorch](https://pytorch.org/) for your platform, then:

```bash
pip install -r requirements.txt
```

For `torch-geometric` / `torch-scatter` wheels matching your PyTorch build, see the [PyG install guide](https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html). Tested with Python 3.10+, PyTorch 2.x, `e3nn` ≥ 0.5 and `torch-geometric` ≥ 2.4. Runs on CPU or CUDA; the device is picked automatically.

**2. Predict on new molecules** (paper models, no training data needed), from the repository root:

```bash
python -m e3verde.run tutorial/configs/new_molecules/oxS0.json
```

Swap `oxS0` for any of the eight targets. The full walkthrough is in [tutorial/README.md](tutorial/README.md).

---

## Which folder should I use?

| I want to… | Folder | Example |
|------------|--------|---------|
| **Predict on my XYZ** (start here) | `tutorial/` | `python -m e3verde.run tutorial/configs/new_molecules/oxS0.json` |
| Reproduce the **paper** (8 targets) | `data_/` | `python -m e3verde.run data_/predict/oxS0/config_predict.json` |
| Start a **custom** train / HPO / learning curve | `configs/` | Copy `configs/train.json`, edit, run |
| Read every **config field** | `DOCUMENTATION.md` | — |
| Find **run outputs** (CSV, logs, plots) | `data/` | Created on first run, not on GitHub |

The config folders are not duplicates: `tutorial/configs/` is set up for newcomers, `data_/<workflow>/<target>/` holds the exact paper settings per property, and `configs/` has one generic template per workflow for new targets.

<details>
<summary><b>Paper reproduction and custom workflows</b></summary>

Paper workflows (training, HPO and learning curves need `verde+PCs.json` in the project root):

```bash
python -m e3verde.run data_/predict/oxS0/config_predict.json
python -m e3verde.run data_/train/oxS0/config_train.json
python -m e3verde.hpo data_/hpo/oxS0/config_hpo.json --n_trials 50 --hpo_epochs 60
python -m e3verde.learning_curve data_/learning_curve/oxS0/config_learning_curve.json
```

Custom workflows, from the templates in [configs/](configs/README.md):

```bash
python -m e3verde.run configs/train.json
python -m e3verde.hpo configs/hpo.json --n_trials 50 --hpo_epochs 60
```

| CLI module | Purpose |
|------------|---------|
| `e3verde.run` | Train, cross-validate, or predict from a JSON config |
| `e3verde.hpo` | Optuna hyperparameter search |
| `e3verde.learning_curve` | Performance vs. training set size |

Train configs save to `data_/predict/<target>/verde_best.pt`. Figures from your own runs (loss curves, parity plots) are written to `data/figures/`, which is gitignored.

</details>

<details>
<summary><b>Repository layout</b></summary>

```
README.md          Main page (this file)
assets/            README animation
Picture1.png       Graphical abstract
DOCUMENTATION.md   Full technical reference
CITATION.cff       Citation metadata
LICENSE
requirements.txt

e3verde/           Python package (library + CLI modules)
  run.py           CLI: train / cross_validate / predict
  hpo.py           CLI: Optuna search
  learning_curve.py CLI: learning curves
  training.py      Training loop, metrics, CV, prediction
  config.py        Dataclasses and logging
  data.py          Dataset and graph construction
  model.py         Equivariant GNN
  plots.py         Figures (generated at runtime → data/figures/)

tutorial/          User guide + runnable examples
  README.md        Step-by-step tutorial
  my_molecules/    Example input XYZ
  configs/         Predict / train demo JSONs
  data/verde_mini.json   Small DB for the tutorial (~80 molecules)

configs/           Generic JSON config templates
data_/             Paper archive: checkpoints + configs (see data_/README.md)
  predict/xyz/     40 benchmark structures
data/              Local runtime outputs (gitignored)
```

</details>

---

## Citation

If you use this code, please cite the paper and [e3nn](https://e3nn.org/):

> Andres C. Lopez, Leticia A. Gomes, and Steven A. Lopez, *E(3)-VERDE: A 3D-Equivariant Neural Network for the Complete Ground- and Excited-State Redox Landscape of Organic Photocatalysts*, 2026. *(publication TBD)*

Citation metadata is in [CITATION.cff](CITATION.cff).

## License

Released under the [MIT License](LICENSE).
