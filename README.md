# AGNI

[![CI](https://github.com/rahulgaur104/AGNI/actions/workflows/ci.yml/badge.svg)](https://github.com/rahulgaur104/AGNI/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/rahulgaur104/AGNI/branch/master/graph/badge.svg)](https://codecov.io/gh/rahulgaur104/AGNI)
[![docs](https://github.com/rahulgaur104/AGNI/actions/workflows/docs.yml/badge.svg)](https://rahulgaur104.github.io/AGNI/)
[![PyPI](https://img.shields.io/pypi/v/agnimhd)](https://pypi.org/project/agnimhd/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23410169.svg)](https://doi.org/10.5281/zenodo.23410169)

AGNI is a differentiable finite-n ideal MHD stability solver. It discretizes the
ideal MHD energy principle on a straight-field-line grid. It returns the
squared growth rate of the most unstable mode (positive when unstable) and the
corresponding eigenfunction (the plasma displacement), as well as the
derivative of the squared growth rate with respect to the parameters of the
equilibrium. By default a conducting wall holds
the plasma boundary in place and AGNI finds the internal modes. A free-boundary
solve adds the energy of the vacuum outside the plasma and also finds the
external modes, such as the external kink.

When coupled with the DESC code, AGNI allows stability optimization of tokamaks,
stellarators, and magnetic mirrors. VMEX runs AGNI through `vmex --stability`
([uwplasma/VMEX#851](https://github.com/uwplasma/VMEX/pull/851)).

The package is under active development, and the API, the file format and the
numerics may change without warning. It is the successor of the AGNI implementation
in DESC, [PR #1893](https://github.com/PlasmaControl/DESC/pull/1893).

## Quick start

Stability of a DESC equilibrium (needs DESC installed):

```bash
agnimhd solve my_equilibrium.h5 --res 24,12,8
```

prints `gamma^2` for each toroidal mode family `n = x + k NFP`, all solved on
one field period, and names the most unstable. Add `--free-boundary` to remove
the wall and find the external modes as well.

From Python:

```python
import agnimhd

basis = agnimhd.Basis(24, 12, 8)                 # n_zeta = 8 per field period
eq, diffmat = agnimhd.from_desc("my_equilibrium.h5", basis, family=0)
gamma2, v, residual = agnimhd.eigenpair(eq, diffmat)  # gamma^2 > 0: unstable
```

`v` is the eigenvector, from which `agnimhd.plotting` recovers the displacement
and draws it, and `residual` checks the pair.

`eigenpair` and `growth_rate(eq, diffmat)` are solve mode and not differentiable. The
gradient comes from optimize mode, `jax.grad(agnimhd.growth_rate)(params,
diffmat, equilibrium_map=f)`, with `f` the equilibrium code's map from its
parameters to an `EquilibriumData`.

Matrices too large for one GPU: `SolverConfig(eigensolver="dense_mg")` splits the
dense matrix over the GPUs of one or several nodes with JAXMg 1.2.
A matrix of 182,784 unknowns takes 8.5 minutes on four A100s. See the
multi-GPU page of the documentation.

Two shipped cases run without DESC: `python examples/eigenfunction.py`. Other
codes build an `EquilibriumData` from arrays, or load a saved one with
`EquilibriumData.load("eq.npz")`. See the
[documentation](https://rahulgaur104.github.io/AGNI/).

## Install

```bash
pip install agnimhd               # jax, numpy, scipy, matfree
pip install "agnimhd[hdf5,test]"  # HDF5 files and the test suite
```

Python 3.12. DESC is optional and only needed for `from_desc` and
`desc_from_eqdsk`. GPU, DESC and
multi-GPU set-ups: [Installation](https://rahulgaur104.github.io/AGNI/installation/).

## Development

```bash
pip install -e ".[dev]"
pre-commit install
pytest tests -q          # about 25 min on one CPU
```

Releasing: tag `vX.Y.Z` on `master` and publish a GitHub release of it. The
`release` workflow builds the package from the tag and uploads it to PyPI, and
Zenodo archives the release with a DOI. The version comes from the tag
(`setuptools_scm`), and nothing in the source is edited.

## Reference

R. Gaur, S. Patil, P. Gupta, D. Patch, T. Qian, *AGNI: A differentiable MHD
stability solver & optimizer for magnetic confinement fusion devices*,
[arXiv:2608.01750](https://arxiv.org/abs/2608.01750) (2026),
doi:[10.48550/arXiv.2608.01750](https://doi.org/10.48550/arXiv.2608.01750).
PDF of v3 in this repository: [docs/paper/agni_arxiv_2608.01750v3.pdf](docs/paper/agni_arxiv_2608.01750v3.pdf).
The software is archived on Zenodo, all versions:
doi:[10.5281/zenodo.23410169](https://doi.org/10.5281/zenodo.23410169).

```bibtex
@article{gaur2026agni,
  title   = {{AGNI}: A differentiable {MHD} stability solver \& optimizer for magnetic confinement fusion devices},
  author  = {Gaur, Rahul and Patil, Sanket and Gupta, Prateek and Patch, Djin and Qian, Tony},
  journal = {arXiv preprint arXiv:2608.01750},
  year    = {2026},
  doi     = {10.48550/arXiv.2608.01750}
}
```

Originally developed inside [DESC](https://github.com/PlasmaControl/DESC)
([PR #1893](https://github.com/PlasmaControl/DESC/pull/1893), on the
differentiation matrices of PR #1789). MIT license.

The free-boundary vacuum response (`agnimhd.adapters._vacuum`) builds on DESC (MIT
license): the high-order singular integrals of DESC master (Rory Conlin, Kaya
Unalmis; after D. Malhotra et al.) and the exterior Laplace solver of DESC branch
`ku/laplace` (Kaya Unalmis, Dario Panici), extended here to the vacuum response
matrix on the PEST boundary shell for every toroidal mode family. Each module's
header says which parts came from DESC and what was changed.

The EFIT g-file conversion, `desc_from_eqdsk`, is a port of efit2desc:
D. Panici, *efit2desc: a Python tool for converting an EFIT g-file to a
(fixed-boundary) DESC Equilibrium*,
[github.com/dpanici/efit2desc](https://github.com/dpanici/efit2desc) (2025),
MIT license.
