# Examples

Seven scripts in `examples/`, each standalone with its settings at the top. Run
them from the repository root. The numbers and figures below are their measured
output: the first four on a CPU (login node of an HPC system, jax 0.6.2), the
optimization and the quasi-isodynamic stellarator on one A100.

| script | needs | shows |
|---|---|---|
| `growth_rate.py` | nothing | one growth rate from a saved `EquilibriumData` |
| `eigenfunction.py` | matplotlib | eigenfunction cross sections of a stellarator and a tokamak |
| `basis_comparison.py` | nothing | the convergence of the radial bases (paper, Fig. 8) |
| `optimization_step.py` | nothing | solve mode against optimize mode: one gradient step |
| `matrix_free_solve.py` | nothing | the matrix-free operator and the ring blocks of the coarse-level preconditioner |
| `desc_optimization.py` | DESC, a GPU | three optimizer steps through DESC with `AgniStability` |
| `qi_stellarator.py` | DESC, a GPU, matplotlib | a weak mode next to a rational surface, on three bases |

## A growth rate: `growth_rate.py`

```bash
python examples/growth_rate.py
```

Loads `tests/data/qh_lowres_24x12x8.npz`, the shipped QH case (one field period,
NFP = 4), builds the basis its export recorded (Legendre-Lobatto through the
staircase map), and solves with `eigsh` (36 s on a CPU):

```
loaded qh_lowres_24x12x8.npz: (24, 12, 8) nodes, NFP=4
gamma^2           +1.3376268705e-04
Rayleigh residual 5.580e-06
eigenvector       6720 retained degrees of freedom

verdict: UNSTABLE
         |gamma^2| / 1e-10 = 1.34e+06 (needs to be >> 1)
```

## Eigenfunctions: `eigenfunction.py`

```bash
python examples/eigenfunction.py            # both cases
python examples/eigenfunction.py DSHAPE     # one
```

Two cases in `examples/data`, exported by `tools/export_desc_example.py` (each
`.json` sidecar records the source equilibrium, the basis and the reference
eigenvalue), solved with the dense solver and drawn in
the (R, Z) plane: `deltaV` and the three displacement components, the
stellarator at ζ = 0 and π/NFP, the tokamak at ζ = 0.

| case | basis | grid | γ² | recorded |
|---|---|---|---|---|
| modified LBD QH | Legendre-Lobatto, `x_0 = 0.6` | 24×12×8, one field period | 1.337527e-4 (residual 3.1e-7) | 1.337527e-4 (7e-10 apart) |
| modified DSHAPE, n = 3 | coupled Zernike-Fourier, M = 12, penalty 0.02 | 64×48×1, one plane | 2.617129e-4 (residual 4.4) | 2.617152e-4 (9e-6 apart) |

![LBD QH eigenfunction](figures/lbd-qh_cross_section.png)

![DSHAPE eigenfunction](figures/dshape_cross_section.png)

## Equilibria crossing a rational surface

```bash
python examples/qi_stellarator.py                       # Legendre-Lobatto
python examples/qi_stellarator.py gauss_radau_jacobi
python examples/qi_stellarator.py zernike
```

A finite-beta equilibrium whose rotational transform crosses a low-order
rational surface can carry a weak ideal mode localized next to that surface.
Such a mode is the hardest case for a spectral solver: γ² is small, the mode
is narrow in ρ, and a poorly chosen basis, penalty or shift returns a wrong
number with no error. This example shows how to set up the solve, how to check
it, and what each basis needs.

**The equilibrium.** `examples/data/qi_nfp4_beta0p66.h5` is a finite-beta
quasi-isodynamic stellarator, row 299383 of the OP_DB_25 database: NFP = 4,
aspect ratio 10, ⟨β⟩ = 0.66 %, DESC `L = M = N = 14`. Its rotational
transform rises from 1.06 on the axis to 1.43 at the edge and crosses 4/3 at
ρ = 0.903. A mode resonant there has n/m = 4/3, so n = 4 = NFP, and it lives in
toroidal mode family 0 ([Stellarators](stellarators.md#toroidal-mode-families)).
All solves below are family 0, Γ = 5/3, with a conducting wall.

### Step 1: a separable basis, restricted, with the dense solver

Cluster the radial nodes where the mode is expected, at the rational surface,
and solve only on the displacements the basis represents (`restrict=True`, no
penalty). That needs `"dense"` (or `"eigsh"` on a CPU node):

```python
from desc import set_device
set_device("gpu")
import agnimhd
from desc.io import load

eq = load("examples/data/qi_nfp4_beta0p66.h5")
basis = agnimhd.Basis(
    48, 48, 16, mpol=8, ntor=7,
    radial="lobatto",                                   # or "gauss_radau_jacobi"
    automorphism=dict(eps=1e-2, x_0=0.9, m_1=3.0, m_2=3.5),  # nodes clustered at rho = 0.9
    restrict=True,
)
eq_data, _ = agnimhd.from_desc(eq, basis)
diffmat = basis.nodes_and_diffmat(eq_data.NFP)[1]
solver = agnimhd.SolverConfig(eigensolver="dense", sigma=1e-4, num_matvecs=200)
gamma2, v, residual = agnimhd.eigenpair(
    eq_data, diffmat, agnimhd.AssemblyConfig(gamma=5 / 3), solver
)
```

This takes 22.5 GB on the GPU, so a 40 GB A100 is enough, and under 2 minutes
including DESC and the figures.

### Step 2: check the answer

- **γ² must be below the shift σ.** The dense solver Cholesky-factors the
  shifted matrix ([Shift](options.md#shift)). If the factorization succeeds,
  every γ² of the represented problem lies below σ, so a returned γ² above σ
  is a wrong mode.
- **σ must be close to γ².** At σ = 1e-3, a thousand times this γ², 200
  Lanczos steps do not separate the modes, and the residual is about 1e5. Solve
  once at low resolution, then set σ a few times above that γ²
  ([Shift](options.md#shift)).
- **The residual must be small.** Here it is 0.062 (Lobatto) and 0.039
  (Gauss-Radau-Jacobi). A wrong mode usually has a residual above 1.
- **The two separable bases must agree.** They agree to 5 %, and Lobatto
  changes by 0.14 % from n<sub>ρ</sub> = 48 to 64.
- **The radial map's inner edge `eps` hardly matters.** On Lobatto, γ² goes
  from 1.0498e-6 at `eps = 1e-4` to 1.0403e-6 at `eps = 1e-2`, and the residual
  falls from 60 to 0.018.

### Step 3: the Zernike basis needs the penalty and a finer radial grid

The Zernike basis cannot be restricted. The penalty gives the displacements its
derivative matrices do not represent a positive energy, and a weak mode needs
enough radial nodes to be resolved. At 96 radial nodes the dense matrix no
longer fits one GPU, so use the matrix-free solver `"jd"`:

```python
from agnimhd.solvers import fourier_interp_matrix
import numpy as np

fine = agnimhd.Basis(96, 48, 16, mpol=8, ntor=7, radial="zernike", penalty=1.0)
coarse = agnimhd.Basis(96, 20, 12, mpol=8, ntor=5, radial="zernike", penalty=1.0)
eq_data, _ = agnimhd.from_desc(eq, fine)
diffmat = fine.nodes_and_diffmat(eq_data.NFP)[1]
eq_c, _ = agnimhd.from_desc(eq, coarse)
coarse_level = (                       # the coarse level keeps fewer toroidal modes
    eq_c,
    coarse.nodes_and_diffmat(eq_data.NFP)[1],
    (fourier_interp_matrix(20, 48, 2 * np.pi),
     fourier_interp_matrix(12, 16, 2 * np.pi / eq_data.NFP)),
)
solver = agnimhd.SolverConfig(
    eigensolver="jd", sigma=2e-6, jd_tol=1e-3, jd_theta_tol=1e-8,
    jd_outer=600, jd_inner=100, k_defl=50, ring_batch=6,
)
gamma2, v, residual = agnimhd.eigenpair(
    eq_data, diffmat, agnimhd.AssemblyConfig(gamma=5 / 3), solver, coarse=coarse_level
)
```

This takes 76.3 GB, so it needs an 80 GB A100, and about 4 minutes.
96 radial nodes are the most that fit. With the same settings Zernike
approaches the separable answer only as n<sub>ρ</sub> grows:

| Zernike, penalty 1 | γ² | γ | residual | peak of ξ<sup>ρ</sup> |
|---|---|---|---|---|
| n<sub>ρ</sub> = 48 | no unstable mode: every γ² < 1.06e-7 (the matrix shifted by 1.06e-7 factors) | | | |
| n<sub>ρ</sub> = 64 | +7.02e-8 | 2.65e-4 | 55 | ρ = 0.878 |
| n<sub>ρ</sub> = 96 | +7.31e-7 | 8.55e-4 | 1.31 | ρ = 0.881 |
| n<sub>ρ</sub> = 96, penalty 0.5 | +1.10e-6 | 1.05e-3 | 28.5 | ρ = 0.881 |

The Zernike nodes are Gauss-Jacobi points spread over the whole radius, and
they cannot be clustered at the rational surface as the separable nodes can.
At n<sub>ρ</sub> = 48 they do not resolve the mode at all. At 96 they recover
70 % of the separable γ². The JD residuals stay above the stop 1e-3, because
the Ritz-value stop (1e-8) ends these solves. Tightening it to 1e-12 changes
γ² only in the tenth digit.

The penalty must be large enough. With penalty 0.02, the value of the
database, Zernike finds a mode a hundred times stronger, γ² = +1.01e-4
at ρ = 0.89. The γ² of that eigenvector is linear in the penalty,
2.22e-4 − 6.03e-3 × penalty, and positive only below a penalty of 0.037: it
is made of displacements the basis does not represent.

### The answer

| `radial` | solver | grid | penalty | σ | γ² | γ | residual | peak of ξ<sup>ρ</sup> | GPU memory |
|---|---|---|---|---|---|---|---|---|---|
| `"lobatto"` | `"dense"`, restricted | 48×48×16 | none | 1e-4 | +1.0403e-6 | 1.020e-3 | 0.062 | ρ = 0.881 | 22.5 GB |
| `"gauss_radau_jacobi"` | `"dense"`, restricted | 48×48×16 | none | 1e-4 | +9.881e-7 | 9.94e-4 | 0.039 | ρ = 0.878 | 22.5 GB |
| `"zernike"` | `"jd"` | 96×48×16 | 1 | 2e-6 | +7.306e-7 | 8.55e-4 | 1.31 | ρ = 0.881 | 76.3 GB |

All with `mpol = 8`, `ntor = 7`. γ² is in units of (v<sub>A</sub>/a<sub>N</sub>)²
and γ = √γ² in units of v<sub>A</sub>/a<sub>N</sub>. The mode is weakly
unstable, γ² ≈ 1e-6, and peaks at ρ = 0.88, just inside the 4/3 surface. The
numbers were measured with AGNI master 9757179.

The radial eigenfunction, the largest |ξ<sup>ρ</sup>| on each surface divided
by its maximum, is the same on the three bases. Zernike at n<sub>ρ</sub> = 64
already has the right shape, although its γ² is ten times too small. Near the
axis the bases differ: the separable bases impose no condition there and show
a bump of 0.22 on their third node at every n<sub>ρ</sub> and `eps`, tied to
the grid, while Zernike is regular at the axis and goes smoothly to zero.
Dashed: ι; dotted: the surface ι = 4/3.

![Radial eigenfunction on three bases](figures/qi_xi_rho_bases.png)

The cross sections of the Lobatto mode at ζ = 0 and π/NFP: |δV| (0 to 1) and
the three displacement components (−1 to 1), each divided by its largest
magnitude, with the plasma boundary in black. ξ<sup>ρ</sup> peaks inside the
plasma, at the 4/3 surface, and falls to zero at the conducting wall: the mode
does not end on the boundary.

![Legendre-Lobatto eigenfunction of the QI case](figures/qi_lobatto_cross_sections.png)

### What not to do

- **Do not solve Lobatto or Gauss-Radau-Jacobi with `"jd"`.** `"jd"` cannot
  restrict, so these bases fall back to the penalty. JD on Lobatto returned
  γ² = +4.4e-6 with penalty 0.05 and +2.6e-5 with penalty 0. Both are above the
  shift 2e-6 at which the restricted matrix factors, so neither is the mode.
- **Do not trust Zernike at a small penalty or a coarse radial grid.** Check
  that γ² holds when the penalty and n<sub>ρ</sub> are raised.
- **Do not believe γ² unless its residual is low and the shift is above γ².**

ξ<sup>ρ</sup> is the physical displacement, ψ<sub>r</sub> times the solver's
unknown (`mode_plot_displacement`), so it is 0 on the innermost node.

## Radial bases: `basis_comparison.py`

```bash
python examples/basis_comparison.py
```

Differentiates ρ⁴ exp(−20(ρ − 0.4)²) (sin 3θ + sin 4θ) cos 5ζ
with each radial basis and reports the sup-norm error against the exact
derivative as n<sub>ρ</sub> grows (35 s on a CPU):

```
 n_rho    legendre-lobatto        radau-jacobi            b-spline   finite-difference
    16           5.985e-03           1.724e-02           4.031e-03           1.157e-02
    24           2.599e-04           5.350e-04           2.173e-03           4.547e-03
    32           1.933e-06           9.649e-06           4.487e-04           2.330e-03
    48           2.524e-10           1.515e-09           4.756e-05           9.303e-04
    64           1.295e-14           9.586e-14           1.417e-05           4.940e-04
    96           5.052e-15           5.684e-14           2.197e-06           2.068e-04
```

## One gradient step: `optimization_step.py`

```bash
python examples/optimization_step.py
```

Solve mode (`growth_rate`, not differentiable: `jax.grad` raises) against
optimize mode (`growth_rate` over a `params` → `EquilibriumData` map). The map
here only rescales the minor radius a, which is not a physical parameterization.
The point is the interface and that the gradient's direction is right (134 s on a CPU):

```
solve mode: gamma^2 +1.337627e-04 (UNSTABLE)
solve mode: jax.grad refused -- growth_rate is solve mode and is not differentiable.

optimize mode: gamma^2 +1.337627e-04   (same solve, same number)
               dgamma^2/da +4.707928e-04

a: 1.704733273 -> 1.704562800   (-1.000e-04 relative)
gamma^2: +1.337627e-04 -> +1.336824e-04   (-8.024e-08)
step direction: correct

dgamma^2/da from a user-defined objective: +4.707928e-04
```

## Matrix-free operator: `matrix_free_solve.py`

```bash
python examples/matrix_free_solve.py
```

On the shipped case, where the dense matrix is available as the reference:
`matfree_operator` applies the matrix `assemble_dense` builds without forming it
(5.3e-16 relative), and the ring blocks of the JD coarse-level preconditioner
are its exact sub-blocks, built by a `vmap` and factored.

## Optimization through DESC: `desc_optimization.py`

```bash
python examples/desc_optimization.py
```

The shipped low-resolution QH equilibrium (`tests/data/AGNI_QH_lowres.h5`, DESC
`L = 22, M = 14, N = 10`), three steps of `proximal-lsq-exact` in the eight
boundary modes with max(|m|, |n|) ≤ 1, force balance as a constraint (and in
the objective, weight 500), profiles and `Psi` fixed. The stability term is
`AgniStability` (weight 100, target 0) on a 24×12×8 Lobatto basis through the
staircase map, `MPOL = 5`, `NTOR = 3`, family 0, with `SOLVER = "jd"` (coarse
level `basis.coarse()`, 24×11×7) or `"dense"`, σ = 1e-3. The script records
γ² at every evaluation and draws the figure. The measured run of each
solver on one A100:

| accepted step | cost, dense | cost, JD | γ², dense | γ², JD |
|---|---|---|---|---|
| 0 | 9.752e-5 | 9.752e-5 | 1.33763e-4 | 1.33763e-4 |
| 1 | 2.291e-5 | 2.291e-5 | 5.534594e-5 | 5.534594e-5 |
| 2 | 1.677e-5 | 1.677e-5 | 4.385812e-5 | 4.385941e-5 |
| 3 | 8.288e-6 | 8.288e-6 | 1.525200e-5 | 1.525657e-5 |

Wall time 344 s dense, 555 s JD (13 evaluations each). At this size the dense
matrix is small. The two curves lie on top of each other:

![DESC optimization](figures/desc_optimization.png)

Left: γ² at each of the 13 evaluations (trial points included). Dashed and
dotted lines are the start and the end. Middle and right: the boundary before
and after at ζ = 0 and π/NFP. γ² falls by a factor 8.8 in three
steps while the boundary moves little. The force-balance residual stays at the
solve level. How the objective and its derivative work is explained in [DESC coupling](desc.md).
