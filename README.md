# AGNI

[![CI](https://github.com/rahulgaur104/AGNI/actions/workflows/ci.yml/badge.svg)](https://github.com/rahulgaur104/AGNI/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/rahulgaur104/AGNI/branch/master/graph/badge.svg)](https://codecov.io/gh/rahulgaur104/AGNI)
[![docs](https://github.com/rahulgaur104/AGNI/actions/workflows/docs.yml/badge.svg)](https://rahulgaur104.github.io/AGNI/)
[![PyPI](https://img.shields.io/pypi/v/agnimhd)](https://pypi.org/project/agnimhd/)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23410169.svg)](https://doi.org/10.5281/zenodo.23410169)

AGNI is a differentiable finite-n ideal MHD stability solver for tokamaks,
stellarators and magnetic mirrors. It finds the most unstable mode of an
equilibrium and the gradient of its growth rate with respect to the
equilibrium, so stability can be optimized directly.

- **Growth rate, mode and gradient** of the most unstable mode, in JAX
- **Internal and external modes**, with a conducting wall or free boundary
- **Every toroidal mode family** of a stellarator, solved on one field period
- **CPU, GPU and TPU**, with matrix-free and multi-GPU solvers for large grids
- **Several equilibrium codes**, DESC, VMEX and EFIT g-files, and any other
  code through a set of arrays

AGNI is a stability objective in [DESC](https://github.com/PlasmaControl/DESC)
and runs in [VMEX](https://github.com/uwplasma/VMEX/pull/851) through
`vmex --stability`.

## Quick start

```bash
pip install agnimhd "desc-opt==0.17.3"
agnimhd solve my_equilibrium.h5 --res 24,12,8
```

```python
import agnimhd

basis = agnimhd.Basis(24, 12, 8)
eq, diffmat = agnimhd.from_desc("my_equilibrium.h5", basis)
gamma2, v, residual = agnimhd.eigenpair(eq, diffmat)  # gamma2 > 0: unstable
```

Installation, tutorials and the theory are in the
[documentation](https://rahulgaur104.github.io/AGNI/).

## Citing AGNI

R. Gaur, S. Patil, P. Gupta, D. Patch, T. Qian, *AGNI: A differentiable MHD
stability solver & optimizer for magnetic confinement fusion devices*,
[arXiv:2608.01750](https://arxiv.org/abs/2608.01750) (2026).

```bibtex
@article{gaur2026agni,
  title   = {{AGNI}: A differentiable {MHD} stability solver \& optimizer for magnetic confinement fusion devices},
  author  = {Gaur, Rahul and Patil, Sanket and Gupta, Prateek and Patch, Djin and Qian, Tony},
  journal = {arXiv preprint arXiv:2608.01750},
  year    = {2026},
  doi     = {10.48550/arXiv.2608.01750}
}
```

## Acknowledgements

AGNI started in DESC ([PR #1893](https://github.com/PlasmaControl/DESC/pull/1893)).
The free-boundary vacuum response builds on the singular integrals and the
Laplace solver of DESC (R. Conlin, K. Unalmis, D. Panici), and the EFIT
conversion is a port of [efit2desc](https://github.com/dpanici/efit2desc)
(D. Panici). MIT license.
