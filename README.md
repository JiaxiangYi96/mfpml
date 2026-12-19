<p align="center">
    <img src="docs/source/figures/logo.png" width="70%" align="center">
</p>

---

[**Documentation**](https://jiaxiangyi96.github.io/mfpml/)
| [**Installation**](#installation)
| [**GitHub**](https://github.com/JiaxiangYi96/mfpml)
| [**Tutorials**](tutorials/)


# MFPML: Multi-Fidelity Probabilistic Machine Learning Library

**MFPML** is a Python library for multi-/single-fidelity probabilistic machine learning. It provides tools for **design of experiments**, **surrogate modeling**, **Bayesian optimization**, and **visualization** – empowering researchers and engineers to optimize expensive, black-box systems efficiently.

---

## 👥 **Authorship**

**Authors**:
- Jiaxiang Yi (yagafighting@gmail.com) [1]
- Ji Cheng (jicheng9617@gmail.com) [2]

**Affiliations**:
- [1] Delft University of Technology
- [2] City University of Hong Kong

## Installation

**Install from source to run the examples and notebooks on this branch.**
[PyPI 1.0.0](https://pypi.org/project/mfpml/1.0.0/) uses an older API and
does not include `GaussianProcessRegression`.

### Create an environment

Choose either Conda or venv. The examples below use Python 3.12.
For older checkouts that require Python below 3.12, use Python 3.11.

With Conda, run these commands.

```bash
conda create -n mfpml python=3.12
conda activate mfpml
```

With venv, use Python 3.12 to run `python -m venv .venv`. Activate it with
`.\.venv\Scripts\Activate.ps1` in Windows PowerShell or
`source .venv/bin/activate` in Bash or Zsh.

### Install from source

```bash
git clone --branch pr/2.0 https://github.com/JiaxiangYi96/mfpml.git
cd mfpml
python -m pip install -e .
```

If you already have this branch checked out, run just the last command
from the repository root. Pip installs the local code in editable mode
and automatically installs NumPy, SciPy, Matplotlib, pandas and scikit-learn
using the specifications in [requirements.txt](requirements.txt).

### Install from PyPI

To use the published release, run `python -m pip install mfpml` in a separate
environment and follow the examples for that release.

---

## 🚀 **Key Features**

### 1. Multi-Fidelity Design of Experiments (DoE)
Efficient sampling methods to generate design points for optimization and modeling:
- **Multi-Fidelity Samplers**: Sampling with **Sobol sequences** and **Latin Hypercube Sampling (LHS)**.
- **Single-Fidelity Samplers**: Random, Sobol, and LHS sampling.

Generate four high-fidelity points nested within eight low-fidelity points
in the unit square.

```python
import numpy as np
from mfpml.design_of_experiment.mf_samplers import MFSobolSequence

sampler = MFSobolSequence(
    design_space=np.array([[0, 1], [0, 1]]), num_fidelity=2, nested=True
)
high, low = sampler.get_samples(num_samples=[4, 8])
```

---

### 2. Advanced Surrogate Models
Model expensive functions with state-of-the-art surrogate techniques:
- **Gaussian Process Regression (GPR)**
- **Co-Kriging** for multi-fidelity modeling
- **Hierarchical and Scaled Kriging** variants

Train a Co-Kriging model on two fidelities of the Forrester function and
predict the high-fidelity response at 100 points.

```python
import numpy as np
from mfpml.design_of_experiment.mf_samplers import MFSobolSequence
from mfpml.models.co_kriging import CoKriging
from mfpml.problems.mf_functions import Forrester_1b

problem = Forrester_1b()
sampler = MFSobolSequence(design_space=problem.input_domain, num_fidelity=2)
X_train = sampler.get_samples(num_samples=[4, 16])
Y_train = problem(X_train)

model = CoKriging(design_space=problem.input_domain)
model.train(X_train, Y_train)
X_test = np.linspace(0, 1, 100).reshape(-1, 1)
mean, std = model.predict(X_test, return_std=True)
```

---

### 3. Multi-Fidelity Bayesian Optimization

Minimize the Forrester function with a high-fidelity evaluation cost five
times that of a low-fidelity evaluation.

```python
from mfpml.optimization.mf_acquisitions import VFEI
from mfpml.optimization.mf_uncons_bo import mfUnConsBayesOpt
from mfpml.problems.mf_functions import Forrester_1a

optimizer = mfUnConsBayesOpt(
    problem=Forrester_1a(), acquisition=VFEI(), num_init=[4, 12], seed=4
)
optimizer.run_optimizer(max_iter=20, stopping_error=0.01, cost_ratio=5.0)
```

---

## Documentation and Tutorials

Read the [online documentation](https://jiaxiangyi96.github.io/mfpml/) or
explore the [notebooks in this checkout](tutorials/).

- [Sampling designs](tutorials/samplers.ipynb)
- [Gaussian process regression](tutorials/gaussian_process_regression.ipynb)
- [Multi-fidelity Gaussian process models](tutorials/mf_gpr.ipynb)
- [Single-fidelity Bayesian optimization](tutorials/bayesian_optimization.ipynb)
- [Multi-fidelity Bayesian optimization](tutorials/mf_bayesian_optimization.ipynb)

After installing from source, launch JupyterLab from the repository root
in the same environment. Select that environment's Python kernel.

```bash
python -m pip install jupyterlab
python -m jupyter lab tutorials/
```

---

## Testing

After installing from source, install the test dependencies and run the
suite from the repository root.

```bash
python -m pip install -r tests/requirements.txt
python -m pytest tests
```

For reproducibility, the test suite passed on Windows with Python 3.12.13,
NumPy 1.26.4, SciPy 1.17.1, Matplotlib 3.11.2, pandas 3.0.6,
scikit-learn 1.10.0, pytest 9.2.0 and pytest-cov 7.1.0.
These versions describe one tested environment.

---

## 🌟 **Why Use MFPML?**

- **Efficiency**: Optimize expensive simulations with fewer samples.
- **Flexibility**: Use single or multi-fidelity methods tailored to your needs.
- **Integration**: Easy to integrate into engineering and scientific workflows.
- **Open Source**: Fully customizable and extendable.

---


## 📄 **License**

This project is licensed under the MIT License.

---

## 🙌 **Acknowledgments**

We appreciate the open-source community and contributors who make this project better.

![Contributions Welcome](https://img.shields.io/badge/contributions-welcome-brightgreen.svg)

---
## 📝 **References**

1. Jiang, Ping, et al. "Variable-fidelity lower confidence bounding approach for engineering optimization problems with expensive simulations." *AIAA Journal* 57.12 (2019): 5416-5430.
2. Cheng, Ji, Qiao Lin, and Jiaxiang Yi. "An enhanced variable-fidelity optimization approach for constrained optimization problems and its parallelization." *Structural and Multidisciplinary Optimization* 65.7 (2022): 188.
3. Yi, Jiaxiang, et al. "Efficient adaptive Kriging-based reliability analysis combining new learning function and error-based stopping criterion." *Structural and Multidisciplinary Optimization* 62 (2020): 2517-2536.
4. Yi, Jiaxiang, et al. "An active-learning method based on multi-fidelity Kriging model for structural reliability analysis." *Structural and Multidisciplinary Optimization* 63 (2021): 173-195.
5. Yi, Jiaxiang, Yuansheng Cheng, and Jun Liu. "A novel fidelity selection strategy-guided multifidelity kriging algorithm for structural reliability analysis." *Reliability Engineering & System Safety* 219 (2022): 108247.
