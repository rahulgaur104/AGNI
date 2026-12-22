# Free boundary

By default AGNI places a perfectly conducting wall on the plasma boundary,
ξ<sup>ρ</sup> = 0 at ρ = 1 (section 4.2 of the paper). This fixed-boundary
solve finds the internal modes, which leave the boundary in place. A
free-boundary solve removes the wall. The boundary may then move, and the
perturbed magnetic field in the vacuum outside the plasma stores energy. It
also finds the external modes, also known as free-boundary modes, such as the
external kink, which can make an equilibrium unstable even when every internal
mode is stable (section 7 of the paper).

Removing the wall can only make the plasma less stable. On the same basis the
free-boundary γ² is therefore at least the fixed-boundary one, up to the
accuracy of the vacuum response. Solve free-boundary whenever the most unstable
mode may reach the plasma boundary.

## A first run

A free-boundary solve needs DESC, which computes the vacuum response of the
boundary.

```bash
agnimhd solve stellarator.h5 --res 24,12,8 --free-boundary
```

This is the solve of [Stellarators](stellarators.md) with the wall removed. It
prints γ² and the residual of every toroidal mode family and the verdict
`UNSTABLE` or `stable`.

## Stellarators

```python
import agnimhd

basis = agnimhd.Basis(24, 12, 8, free_boundary=True)
src = agnimhd.load("stellarator.h5")
for x in basis.families(src.eq.NFP):
    gamma2, v, residual = agnimhd.solve(src, basis, family=x)
    print(x, float(gamma2), float(residual))
```

`free_boundary=True` moves the outermost radial node onto the plasma boundary,
ρ = 1, so that ξ<sup>ρ</sup> there can vary. The vacuum response depends on the
toroidal mode family, so the equilibrium is evaluated once for each family,
unlike a fixed-boundary solve, which evaluates it once for all families. With
`from_desc`, pass the family explicitly.

```python
eq, diffmat = agnimhd.from_desc("stellarator.h5", basis, family=1)
gamma2, v, residual = agnimhd.eigenpair(eq, diffmat)
```

The vacuum response of family 1 is stored in `eq` with its family number, and a
`DiffMat` of another family is refused. Every eigensolver solves the
free-boundary problem in the same way as the fixed-boundary one.

## Tokamaks

```python
import agnimhd

basis = agnimhd.Basis(48, 48, 1, free_boundary=True)
for n in (1, 2, 3, 4):
    config = agnimhd.AssemblyConfig(axisym=True, n_mode_axisym=n)
    gamma2, v, residual = agnimhd.solve("tokamak.h5", basis, assembly=config)
    print(n, float(gamma2), float(residual))
```

The vacuum response belongs to one toroidal mode number n, so each n is
evaluated separately. `solve` takes n from the `AssemblyConfig`, and
`from_desc` takes it as `n_mode_axisym=n`. A response computed for another n is
refused. As in [Tokamaks](tokamaks.md), the command line has no option for a
single n.

## In a DESC optimization

```python
from agnimhd.adapters.desc_objective import AgniStability

basis = agnimhd.Basis(24, 12, 8, radial="lobatto", mpol=5, ntor=3,
                      free_boundary=True)
solver = agnimhd.SolverConfig(eigensolver="jd", sigma=1e-3, jd_tol=1e-4,
                              jd_theta_tol=0.0, jd_outer=1000)
stability = AgniStability(eq, basis, family=0, solver=solver,
                          coarse=basis.coarse())
```

With a free-boundary basis, `AgniStability` computes the vacuum response from
the boundary at every evaluation, so the vacuum energy is part of both γ² and
its derivative. The rest of the optimization is the one of
[DESC coupling](desc.md#an-optimization). The JD coarse level is
free-boundary as well.

## Checking a result

Check the residual as for any solve ([Checking a result](options.md#checking-a-result)).
Two further checks are specific to the free boundary.

- **Against the wall.** Evaluate the same basis with the wall kept,
  `from_desc(..., free_boundary=False)`, which puts the wall at ρ = 1. The
  free-boundary γ² should not be below the fixed-boundary one. If it is,
  resolve the vacuum response better with the options below.
- **Vacuum resolution.** Raise `phi_n_theta` and `phi_n_zeta` until γ² stops
  changing, in the same way as the resolution of the basis.

## Saved files

An `EquilibriumData` that carries a vacuum response is solved free-boundary
wherever it is loaded, also on a machine without DESC. Save it with its radial
nodes so that `agnimhd.load` can check them.

```python
eq, diffmat = agnimhd.from_desc("stellarator.h5", basis, family=1)
eq.save("case_family1.npz", rho=basis.nodes_and_diffmat(eq.NFP)[0]["rho"])
```

```bash
agnimhd solve case_family1.npz
```

The file holds the response of family 1 only, so the command solves family 1
and refuses any other. `agnimhd.load(path).evaluate(basis, free_boundary=False)`
drops the response and gives the fixed-boundary problem on the same nodes. An
equilibrium code other than DESC supplies the response itself
([Equilibrium codes](interface.md#free-boundary)).

## Options for the vacuum response

The vacuum response is a boundary integral equation, solved with DESC's
singular quadrature. These options of `from_desc` and `AgniStability` set its
accuracy and cost. Their defaults suit most cases.

| option | default | meaning |
|---|---|---|
| `phi_n_theta`, `phi_n_zeta` | twice the boundary nodes of the basis | source nodes of the boundary integral. More of them resolve the integral better without changing the size of the matrix |
| `phi_st`, `phi_sz`, `phi_q` | chosen by DESC's heuristic, which prints its choice | support of the local singular grid and order of its polar quadrature. Set all three or none |
| `phi_chunk_size` | the most that fit in 4 GiB | boundary nodes evaluated at once. Lower it if the evaluation runs out of memory, and `0` evaluates all at once |
| `free_boundary` | `basis.free_boundary` | `False` keeps the wall on a free-boundary basis |
| `wall` | `None` | enclosing `agnimhd.FourierWall` conducting wall (`dPhi/dn = 0` on the wall). Requires `free_boundary=True` |

## Conducting wall

To place an ideal conducting wall at a finite distance outside the plasma, build
an `agnimhd.FourierWall` (`FourierWall.circular_torus(R0, a_wall)` or a general
toroidal Fourier surface) and pass it to `from_desc`, `DescSource.evaluate`, or
`AgniStability`:

```python
wall = agnimhd.FourierWall.circular_torus(R0=1.0, a_wall=0.35)
eq_data, diffmat = agnimhd.from_desc("stellarator.h5", basis, wall=wall)
gamma2, v, residual = agnimhd.eigenpair(eq_data, diffmat)
```

Optional wall quadrature overrides (`n_theta`, `n_zeta`, `n_theta_src`,
`n_zeta_src`, `st`, `sz`, `q`) can be set on `FourierWall` (defaults match the
plasma shell, twice its resolution for sources, and DESC's heuristic support).

The wall must be smooth, non-self-intersecting, strictly enclose the plasma
boundary, and have toroidal mode numbers divisible by `NFP`. Eager calls raise
`ValueError` if a plasma touches or crosses the wall. Inside `AgniStability`,
the wall stays fixed while derivatives propagate through the coupled vacuum
response; a compiled trial that intersects the wall returns `NaN` and leaves the
last valid warm start untouched.

## Limitations

- The vacuum response comes from DESC. Without DESC a free-boundary solve
  needs a saved file or a response computed by another code.
- There is no surface term, so the plasma is assumed to carry no surface
  current at its boundary.
- The free boundary has been tested with isotropic pressure only.

The energy that the vacuum adds and how it enters the matrix are described in
[Theory](theory.md#free-boundary), and its check against coil fields in
[Benchmarks](benchmarks.md#vacuum-energy-against-coil-fields).
