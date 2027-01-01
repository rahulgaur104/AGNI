# DESC coupling

AGNI takes a DESC equilibrium in two ways.

| | `from_desc` | `AgniStability` |
|---|---|---|
| gives | the arrays of one equilibrium | a DESC objective |
| for | `growth_rate`, `eigenpair`, `agnimhd solve` | `ObjectiveFunction`, `eq.optimize` |
| evaluated | once, through NumPy | at every call, inside DESC's `jax.jit` |
| derivative | none | dγ²/d(DESC parameters) |

Both evaluate the same DESC quantities on the same nodes. On the shipped QH case
(an ι profile, `density=True`) their γ² agree to 2.1e-11.

## One equilibrium: `from_desc`

```python
eq_data, diffmat = agnimhd.from_desc("eq.h5", basis, family=0, density=False)
eq_data, diffmat, coarse = agnimhd.from_desc("eq.h5", basis, coarse=basis.coarse())
jd = agnimhd.SolverConfig(eigensolver="jd", sigma=1e-3)
gamma2 = agnimhd.growth_rate(eq_data, diffmat, solver=jd, coarse=coarse)
```

The first argument is a DESC `Equilibrium` or the path of a DESC `.h5` file
(the last equilibrium of a family). `from_desc` returns the equilibrium on the
nodes of `basis` and the `DiffMat` of toroidal mode family `family`. With
`coarse` it also evaluates the equilibrium on the coarse nodes and returns the
JD coarse level. `agnimhd solve eq.h5 --res n_rho,n_theta,n_zeta` calls it.

| option | default | meaning |
|---|---|---|
| `family` | 0 | toroidal mode family of the returned `DiffMat` and of the vacuum response |
| `density` | `False` | weight the kinetic energy with `ni / max(ni)`. Without a density profile every node has weight one |
| `coarse` | `None` | the JD coarse level, `basis.coarse(n_theta, n_zeta)` |
| `free_boundary` | `basis.free_boundary` | also store the vacuum response of the boundary ([Free boundary](free_boundary.md)) |
| `n_mode_axisym` | 1 | toroidal mode number of the vacuum response of a tokamak |
| `stellsym` | `eq.sym` | evaluate one node of each mirror pair, see below |
| `phi_n_theta` … `phi_chunk_size` | | accuracy and cost of the vacuum response ([Free boundary](free_boundary.md#options-for-the-vacuum-response)) |
| `direct_current` | `False` | also evaluate `J^rho` and `J^theta_PEST` for `AssemblyConfig(formulation="direct_bfkk")` (propagated to `coarse`) |

On a stellarator-symmetric equilibrium `from_desc` maps and evaluates only one
node of each mirror pair (θ, ζ) → (−θ, −ζ) and fills in the rest with
each field's parity, which roughly halves the work. `stellsym=False`
evaluates every node. On the shipped low-resolution QH case, the fine and
coarse grid tests compare the largest absolute difference with each field's
peak magnitude on the full grid. With `direct_current=True`, the tolerances
are 1e-8 of that peak for the small radial current `J^rho` and 1e-10 for
`J^theta_PEST`. These are regression thresholds for this case.

Keep the original equilibrium if you need to return to an older AGNI release.
Readers that require all anisotropic fields together reject NPZ and HDF5
files saved with just the two additional current components, even when both
reader and writer use format version 4.

`from_desc` converts through NumPy, so its output has no derivative, and
`jax.grad(growth_rate)` raises ([The derivative](#the-derivative)).

## An optimization

The shipped low-resolution QH case (`tests/data/AGNI_QH_lowres.h5`, NFP = 4)
with eight free boundary modes, max(|m|, |n|) ≤ 1.

```python
import agnimhd
import numpy as np
from desc.equilibrium import Equilibrium
from desc.objectives import (
    FixAtomicNumber, FixBoundaryR, FixBoundaryZ, FixElectronDensity,
    FixElectronTemperature, FixIonTemperature, FixIota, FixPsi, ForceBalance,
    ObjectiveFunction,
)
from desc.optimize import Optimizer

from agnimhd.adapters.desc_objective import AgniStability

eq = Equilibrium.load("tests/data/AGNI_QH_lowres.h5")
basis = agnimhd.Basis(24, 12, 8, radial="lobatto",
                      automorphism=dict(eps=1e-2, x_0=0.65, m_1=2.0, m_2=3.0),
                      mpol=5, ntor=3)
solver = agnimhd.SolverConfig(eigensolver="jd", sigma=1e-3, jd_tol=1e-4,
                              jd_theta_tol=0.0, jd_outer=1000)
objective = ObjectiveFunction(
    (AgniStability(eq, basis, assembly=agnimhd.AssemblyConfig(gamma=5 / 3),
                   solver=solver, coarse=basis.coarse(), weight=100.0),
     ForceBalance(eq, weight=500.0)),
    deriv_mode="blocked",
)
R, Z = eq.surface.R_basis.modes, eq.surface.Z_basis.modes
constraints = (
    ForceBalance(eq),
    FixBoundaryR(eq, modes=np.vstack(([0, 0, 0], R[np.abs(R).max(1) > 1]))),
    FixBoundaryZ(eq, modes=Z[np.abs(Z).max(1) > 1]),
    FixPsi(eq), FixIota(eq), FixElectronDensity(eq), FixElectronTemperature(eq),
    FixIonTemperature(eq), FixAtomicNumber(eq),
)
(eq,), result = Optimizer("proximal-lsq-exact").optimize(
    eq, objective, constraints, ftol=1e-6, xtol=1e-6, gtol=1e-6, maxiter=3,
    options={"solve_options": {"maxiter": 10, "verbose": 0}},
)
```

`ProximalProjection`, the optimizers `"proximal-*"`, solves the equilibrium
again after every step, so every point the objective sees is in force balance.
Each accepted step lowers γ², and the dense solver and JD give the same steps
([Benchmarks](benchmarks.md#a-desc-optimization)).

## Choices that matter

- **The shift.** `sigma` stays fixed for the whole optimization. It must lie
  above the largest γ² of every point the optimizer tries, accepted or not,
  and for `"jd"` and `"dense"` not far above it ([Shift](options.md#shift)).
  `warm_start` and `sigma_factor` let JD adapt it, see below.
- **The stopping test of JD.** Stop on the residual, `jd_tol`, with
  `jd_theta_tol=0.0`. The derivative is exact only at a converged
  eigenvector, and a stop on the change of γ² can leave residuals near 1.
- **The basis.** It is fixed for the whole optimization. The equilibrium's own
  resolution (`L`, `M`, `N` and their grids) is DESC's.
- **One family per objective.** An objective returns the γ² of one family, so
  several families need one objective each.
- **The free boundary.** A free-boundary basis recomputes the vacuum response
  from the boundary at every evaluation, which adds the cost of the boundary
  integral to every call.
- `"dense_mg"` (several GPUs) is not yet usable inside the objective.

## The objective

```python
from agnimhd.adapters.desc_objective import AgniStability

stability = AgniStability(eq, basis, family=0, solver=solver, coarse=basis.coarse())
```

| option | default | meaning |
|---|---|---|
| `basis` | | nodes and derivative matrices, fixed for the run |
| `family` | 0 | toroidal mode family whose γ² is returned |
| `solver` | `SolverConfig()` | eigensolver and shift. `"jd"` also needs `coarse` |
| `assembly` | `AssemblyConfig()` | Γ and the other settings of the matrix |
| `coarse` | `basis.coarse()` | the JD coarse level, same radial nodes, `mpol` and `ntor`, fewer angles |
| `density` | `False` | weight the kinetic energy with `ni / max(ni)`. Needs a density profile, `eq.electron_density` |
| `free_boundary` | `basis.free_boundary` | add the vacuum energy, recomputed at every call |
| `warm_start` | `False` | JD only. Start each solve from the previous converged eigenvector. Every solve still runs to `jd_tol` |
| `sigma_factor`, `sigma_floor` | `None`, 1e-7 | with `warm_start`, set the shift to `sigma_factor` times the previous γ², at least `sigma_floor`. A solve that ends within a factor 1.3 of its shift is redone at `solver.sigma`. 2 is a good factor |
| `stellsym` | `eq.sym` | evaluate the boundary geometry of the vacuum response on one node of each mirror pair |
| `phi_n_theta` … `phi_chunk_size` | | as for `from_desc` |
| `target`, `bounds`, `weight`, `name` | target 0 | as for every DESC objective |

`build()` runs once. It makes the nodes and `DiffMat` of `basis` for `family`
and DESC's transforms for the flux-function grid and the `a` grid. With
`"jd"` it also makes the nodes and `DiffMat` of the coarse level and the
angular interpolation between the two levels, and with a free boundary the
fixed part of the vacuum response of each level.

`compute(params)` runs at every value and every Jacobian DESC asks for.

1. Map the nodes to DESC's θ at `params`.
2. Compute the quantities below at `params` and pack an `EquilibriumData`.
   With a free boundary, also compute the vacuum response from the boundary
   at `params`.
3. With `"jd"`, steps 1 and 2 on the coarse nodes.
4. Solve for the most unstable eigenpair, the largest eigenvalue of A, and
   return γ² = vᴴAv / vᴴv at the eigenvector v.

DESC compiles `compute` and its Jacobian with `jax.jit`, and the eigensolve runs
inside, `"jd"` and `"dense"` on the device and `"eigsh"` through
`jax.pure_callback` to ARPACK on the host.

## What DESC computes

### Nodes

The `Basis` fixes the nodes in PEST coordinates (ρ, θ<sub>PEST</sub>, ζ),
`n_rho` radial nodes (Zernike by default), `n_theta` equally spaced
θ<sub>PEST</sub> in [0, 2π) and `n_zeta` equally spaced ζ in one field period
[0, 2π/NFP). The nodes never move in these coordinates, and the derivative
matrices (`DiffMat`) belong to them. Both are built once.

DESC's poloidal angle is θ, with θ<sub>PEST</sub> = θ + λ(ρ, θ, ζ). For
every node DESC solves this equation for θ (`eq.map_coordinates`, tolerance
1e-12, at most 50 iterations). Where the nodes sit in DESC's θ therefore
depends on λ's coefficients `L_lmn`.

### Quantities

At the nodes DESC computes these keys, and each becomes a field of
[`EquilibriumData`](interface.md).

| DESC key | field |
|---|---|
| `g_rr\|PEST` ... `g_pp\|PEST` | `g_rr` ... `g_pp` (covariant PEST metric) |
| `g^rr` | `g_sup_rr` |
| `sqrt(g)_PEST`, `(sqrt(g)_PEST_r)\|PEST`, `_v`, `_p` | `sqrtg`, `sqrtg_r`, `sqrtg_v`, `sqrtg_p` |
| `J^zeta`, `\|J\|` | `J_sup_zeta`, `abs_J` |
| `iota`, `psi_r`, `psi_rr`, `p`, `p_r` | same |
| `J x grad(rho)`, `(B*grad) grad(rho)` | `J_cross_grad_rho`, `B_dot_grad_grad_rho` |
| `ni` (`density=True` only) | `density = ni / max(ni)` |
| `J^rho`, `J^theta_PEST` (`direct_current=True` only) | `J_sup_rho`, `J_sup_theta` |

and one scalar, `a`, DESC's minor radius by the cross-section area definition,
to which γ² is sensitive. With a free boundary, DESC's boundary integrals
also give the vacuum response `phi_matrix` ([Theory](theory.md#free-boundary)).

Quantities that need integrals are computed on DESC's own grids and copied onto
the nodes. `a` is computed on `QuadratureGrid(L_grid, M_grid, N_grid)`, and a
`LinearGrid` value differs by 3.76 % on the test case. The flux functions
(`iota` and the parts DESC builds it from, `psi_r`, `psi_rr`, `p`, `p_r`) are
computed on a `LinearGrid` at the nodes' ρ values with `M_grid`, `N_grid`.
`from_desc` gets these grids from `eq.compute` (its default
`override_grid=True`), and `AgniStability` builds the same two grids in
`build()`.

## The derivative

### Solve mode and optimize mode

**Solve mode** takes one equilibrium and returns its γ². The equilibrium is
an `EquilibriumData`, the metric, Jacobian, current and profiles on the nodes.
`growth_rate(eq, diffmat)`, `eigenpair` and `agnimhd solve` work this way. These
arrays satisfy force balance (equation (7) of the paper) only because an
equilibrium solve made them so, and a step along dγ²/d(EquilibriumData)
would break it. Solve mode therefore has no derivative, and
`jax.grad(growth_rate)` raises a `TypeError`.

**Optimize mode** differentiates through the map from the parameters of the
equilibrium to these arrays.

```python
def equilibrium_map(params):         # geometry and profiles, no equilibrium solve
    return to_equilibrium_data(evaluate_on_pest_grid(params))

g = jax.grad(agnimhd.growth_rate)(params, diffmat, equilibrium_map=equilibrium_map)
```

`g` has the structure of `params`. `AgniStability` is this map for DESC.

### The chain rule

DESC's Jacobian of `AgniStability` is the chain rule through the fields q of
the `EquilibriumData`,

```
dγ²/d params = sum over q of (dγ²/dq) (dq/d params)
```

- **dγ²/dq** is the Hellmann-Feynman derivative (equation (60) of the paper).
  At an eigenvector the derivative of the eigenvalue is the derivative of the
  quotient with v held fixed, −vᴴ(dA/dq)v / vᴴv. AGNI gives the
  eigensolve a zero derivative (`jax.custom_vjp`) and lets JAX differentiate the
  quotient, that is the assembly of A, density weighting included. This is
  exact only at a converged eigenvector, so stop `"jd"` on the residual
  (`jd_tol`).
- **dq/d`params`**: JAX differentiates DESC's compute functions at the nodes,
  and the node positions as well. DESC solves for θ with
  `jax.lax.custom_root`, which differentiates the solution implicitly, so a
  change of `L_lmn` that moves the nodes in DESC's θ is in the derivative.
  With a free boundary the vacuum response is differentiated through the
  boundary geometry, with its singular quadrature fixed at `build()`.
- **Not differentiated** are the eigenvector (above), the JD coarse level
  (`jax.lax.stop_gradient`, since it only supplies the start vector and the
  deflation space), the nodes in PEST coordinates, the `DiffMat` and σ.

For this one-number objective DESC uses reverse mode, and one backward pass
gives the whole row of the Jacobian. `tests/test_adapters.py` checks it against
central differences, and JD against `"eigsh"`.

### Force balance

This is a partial derivative at a fixed force-balance residual. `params` are
DESC's state x = (`R_lmn`, `Z_lmn`, `L_lmn`) and the free parameters c, the
boundary and profile coefficients and `Psi`, varied independently. Force
balance F(x, c) = 0 is kept by the optimizer. With `ProximalProjection` DESC
re-solves the equilibrium after every step and forms the derivative along the
constraint,

```
dγ²/dc = ∂γ²/∂c − (∂γ²/∂x) (∂F/∂x)⁻¹ (∂F/∂c)
```

from the two factors ∂γ² above and the force-balance Jacobian.

To diagnose sensitivity to nonzero force-balance residuals on an equilibrium,
compare the default `"rearranged"` formulation against
`AssemblyConfig(formulation="direct_bfkk")` with `from_desc(..., direct_current=True)`
([Energy formulation](options.md#energy-formulation)). When evaluating a DESC
equilibrium directly, `solve` and `AgniStability` reconstruct the currents.
To use the supplied components, pass the arrays returned by
`from_desc(..., direct_current=True)` and their differentiation matrix to
`growth_rate` or `eigenpair`.
