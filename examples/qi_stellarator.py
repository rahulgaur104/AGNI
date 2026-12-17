#!/usr/bin/env python3
"""A weak low-n mode of a finite-beta quasi-isodynamic stellarator.

Row 299383 of the OP_DB_25 database (NFP 4, aspect ratio 10, mirror ratio 0.1,
<beta> 0.66 %, DESC L = M = N = 14), toroidal mode family 0, Gamma = 5/3, a
conducting wall on the boundary. The mode is weak, gamma^2 about 1e-6, peaked
at rho = 0.88 just inside the surface where iota = 4/3. A weak mode like this
one shows which basis and solver to trust, so the script solves it three ways:

``lobatto``, ``gauss_radau_jacobi``
    The separable bases, restricted (``restrict=True``, no penalty), with the
    dense solver: the restricted block is formed and factored once, and
    shift-invert Lanczos runs on it. 48x48x16, ``mpol = 8``, ``ntor = 7``,
    shift 1e-4. 22.5 GB on one A100: a 40 GB A100 is enough.
``zernike``
    The Zernike basis cannot be restricted, so it uses the penalty, and the
    matrix-free solver ``"jd"``. 96x48x16, ``mpol = 8``, ``ntor = 7``,
    penalty 1, shift 2e-6. The coarse level of JD has its own truncation
    (48 x 20 x 12 angular nodes kept as 20 x 12, ``ntor = 5``), built by hand.
    76.3 GB: needs an 80 GB A100.

The measured results are in ``docs/examples.md``. Needs DESC and a GPU. Run
from the repository root::

    python examples/qi_stellarator.py                       # Lobatto
    python examples/qi_stellarator.py gauss_radau_jacobi
    python examples/qi_stellarator.py zernike

Writes three PNG files into ``examples/figures``, ``qi_<basis>_...``:
``cross_sections`` (|deltaV| and the three displacement components at
zeta = 0 and pi / NFP, each divided by its own largest magnitude, |deltaV|
on 0 to 1, with the plasma boundary in black), ``xi_rho``
(the radial eigenfunction, the largest |xi^rho| on each surface, with iota)
and ``xi_theta_zeta`` (xi^theta and xi^zeta against rho at six theta). The
displacement is the physical one, ``mode_plot_displacement``: xi^rho is
``psi_r`` times the solver's unknown, so it is 0 on the innermost node.
"""

import sys
from pathlib import Path

from desc import set_device

set_device("gpu")  # before any other DESC or JAX import

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from desc.grid import Grid, LinearGrid  # noqa: E402
from desc.io import load  # noqa: E402

import agnimhd  # noqa: E402
from agnimhd.assemble import matfree_operator  # noqa: E402
from agnimhd.plotting import (  # noqa: E402
    _wrap_poloidal,
    cross_section_planes,
    mode_delta_v,
    mode_plot_displacement,
)
from agnimhd.solvers import fourier_interp_matrix  # noqa: E402

# ----------------------------------------------------------------------------- settings
HERE = Path(__file__).resolve().parent
EQ_PATH = HERE / "data" / "qi_nfp4_beta0p66.h5"
FIGURES = HERE / "figures"
RADIAL = sys.argv[1] if len(sys.argv) > 1 else "lobatto"
GAMMA = 5.0 / 3.0
# The separable bases: nodes mapped onto [eps, 1] and clustered around x_0,
# where the mode peaks. The restricted gamma^2 hardly depends on eps (1.0498e-6
# at eps 1e-4, 1.0403e-6 at 1e-2 on Lobatto); the residual is smallest at 1e-2.
RADIAL_MAP = dict(eps=1e-2, x_0=0.9, m_1=3.0, m_2=3.5)
SEPARABLE = dict(
    grid=dict(n_rho=48, n_theta=48, n_zeta=16, mpol=8, ntor=7),
    solver=agnimhd.SolverConfig(eigensolver="dense", sigma=1e-4, num_matvecs=200),
)
# Zernike: the penalty gives the displacements the derivative matrices do not
# represent a positive energy. The shift sits above the separable gamma^2.
ZERNIKE = dict(
    penalty=1.0,
    grid=dict(n_rho=96, n_theta=48, n_zeta=16, mpol=8, ntor=7),
    coarse=dict(n_rho=96, n_theta=20, n_zeta=12, mpol=8, ntor=5),
    solver=agnimhd.SolverConfig(
        eigensolver="jd",
        sigma=2e-6,
        jd_tol=1e-3,  # residual stop
        jd_theta_tol=1e-8,  # Ritz-value stop
        jd_outer=600,
        jd_inner=100,
        k_defl=50,
        ring_batch=6,
    ),
)
# --------------------------------------------------------------------------------------

eq = load(str(EQ_PATH))
asm = agnimhd.AssemblyConfig(gamma=GAMMA)
coarse_level = None
if RADIAL == "zernike":
    basis, coarse = (
        agnimhd.Basis(radial="zernike", penalty=ZERNIKE["penalty"], **ZERNIKE[k])
        for k in ("grid", "coarse")
    )
    solver = ZERNIKE["solver"]
else:
    basis = agnimhd.Basis(
        radial=RADIAL, automorphism=RADIAL_MAP, restrict=True, **SEPARABLE["grid"]
    )
    solver = SEPARABLE["solver"]
eq_data, _ = agnimhd.from_desc(eq, basis)
nodes, diffmat = basis.nodes_and_diffmat(eq_data.NFP)
if RADIAL == "zernike":
    eq_c, _ = agnimhd.from_desc(eq, coarse)
    coarse_level = (
        eq_c,
        coarse.nodes_and_diffmat(eq_data.NFP)[1],
        (
            fourier_interp_matrix(coarse.n_theta, basis.n_theta, 2 * np.pi),
            fourier_interp_matrix(coarse.n_zeta, basis.n_zeta, 2 * np.pi / eq_data.NFP),
        ),
    )
gamma2, v, resid = agnimhd.eigenpair(eq_data, diffmat, asm, solver, coarse=coarse_level)
gamma2, resid, v = float(gamma2), float(resid), np.asarray(v)
print(f"{RADIAL}: gamma^2 {gamma2:+.10e}, residual {resid:.2e}")
if gamma2 > solver.sigma:
    print("INVALID: gamma^2 above the shift, raise sigma")

# ---- the eigenfunction on the nodes
op = matfree_operator(eq_data, diffmat, asm)
xi = np.asarray(mode_plot_displacement(eq_data, op, v))
fields = {
    "|deltaV|": np.asarray(mode_delta_v(eq_data, op, v, gamma2)),
    "xi^rho": xi[..., 0],
    "xi^theta": xi[..., 1],
    "xi^zeta": xi[..., 2],
}
rho, theta, zeta = (np.asarray(nodes[k]) for k in ("rho", "theta", "zeta"))
rr, tt, zz = np.meshgrid(rho, theta, zeta, indexing="ij")
rpz = np.asarray(
    eq.map_coordinates(
        np.stack([rr.ravel(), tt.ravel(), zz.ravel()], axis=1),
        inbasis=("rho", "theta_PEST", "zeta"),
        outbasis=("R", "phi", "Z"),
    )
)
R, Z = rpz[:, 0].reshape(rr.shape), rpz[:, 2].reshape(rr.shape)
iota = np.asarray(
    eq.compute("iota", grid=Grid(np.stack([rho, 0 * rho, 0 * rho], 1)))["iota"]
)
for name, f in fields.items():
    i = np.unravel_index(np.abs(f).argmax(), f.shape)[0]
    print(f"{name:9s} largest |value| {np.abs(f).max():.3e} at rho {rho[i]:.4f}")
planes = cross_section_planes(eq_data)
boundary = []  # the plasma boundary, rho = 1, on each plotted plane
for k, _ in planes:
    grid = LinearGrid(rho=np.array([1.0]), theta=256, zeta=np.array([zeta[k]]))
    rz = eq.compute(["R", "Z"], grid=grid)
    boundary.append((np.append(rz["R"], rz["R"][0]), np.append(rz["Z"], rz["Z"][0])))
if RADIAL == "zernike":  # the titles of the measured figures in docs/examples.md
    title = (
        f"OP 299383, zernike jd, n_rho {basis.n_rho}, penalty {ZERNIKE['penalty']:g}, "
        f"shift {solver.sigma:g}: gamma^2 {gamma2:+.4e}, residual {resid:.1e}"
    )
else:
    title = (
        f"OP 299383, {RADIAL} restricted dense, eps {RADIAL_MAP['eps']:g} "
        f"x_0 {RADIAL_MAP['x_0']:g} m_1 {RADIAL_MAP['m_1']:g} "
        f"m_2 {RADIAL_MAP['m_2']:g}, "
        f"shift {solver.sigma:g}: gamma^2 {gamma2:+.4e}, residual {resid:.1e}"
    )
out = FIGURES / f"qi_{RADIAL}"

# ---- cross sections, each quantity divided by its largest magnitude
fig, axes = plt.subplots(len(planes), 4, figsize=(18.4, 4.2 * len(planes)))
for col, (name, f) in enumerate(fields.items()):
    f = f / np.abs(f).max()
    signed = name != "|deltaV|"  # |deltaV| >= 0: its scale is 0 to 1
    levels = np.linspace(-1.0 if signed else 0.0, 1.0, 61)
    for row, (k, label) in enumerate(planes):
        ax = axes[row, col]
        cs = ax.contourf(
            _wrap_poloidal(R[:, :, k]),
            _wrap_poloidal(Z[:, :, k]),
            _wrap_poloidal(f[:, :, k]),
            levels=levels,
            cmap="RdBu_r" if signed else "Reds",
        )
        ax.plot(*boundary[row], "k-", lw=1.0)
        ax.set_aspect("equal")
        lo, hi = np.nanmin(R[:, :, k]), np.nanmax(R[:, :, k])
        ax.set_xticks(np.round([lo + 0.15 * (hi - lo), hi - 0.15 * (hi - lo)], 2))
        ax.set_xlabel("R")
        ax.set_ylabel("Z")
        ax.set_title(f"{name} / max, {label}")
        fig.colorbar(cs, ax=ax, ticks=np.linspace(levels[0], 1, 5))
fig.suptitle(title)
fig.tight_layout()
fig.savefig(f"{out}_cross_sections.png", dpi=120)

# ---- the radial eigenfunction
amp = np.abs(fields["xi^rho"]).max(axis=(1, 2))
amp = amp / amp.max()
fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
ax.plot(rho, amp, "o-", ms=3, label=r"max $|\xi^\rho|$")
ax.set_xlabel(r"$\rho$")
ax.set_ylabel(r"max over $\theta, \zeta$ of $|\xi^\rho|$ / max")
ax2 = ax.twinx()
ax2.plot(rho, iota, "k--", label=r"$\iota$")
ax2.set_ylabel(r"$\iota$")
fig.legend(loc="upper left")
ax.set_title(f"{RADIAL}: radial eigenfunction, peak at rho {rho[amp.argmax()]:.3f}")
fig.savefig(f"{out}_xi_rho.png", dpi=120)

# ---- xi^theta and xi^zeta against rho at six theta
th_idx = np.arange(0, len(theta), len(theta) // 6)[:6]
fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
for col, name in enumerate(("xi^theta", "xi^zeta")):
    f = fields[name]
    peak = np.abs(f[:, th_idx][:, :, [k for k, _ in planes]]).max()
    for row, (k, label) in enumerate(planes):
        ax = axes[row, col]
        for j in th_idx:
            ax.plot(
                rho,
                f[:, j, k] / peak,
                "o-",
                ms=2,
                label=f"theta {theta[j] / np.pi:.2f} pi",
            )
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_xlabel(r"$\rho$")
        ax.set_ylabel(f"{name} / max over these curves")
        ax.set_title(f"{name} vs rho, {label}")
        ax.legend(fontsize=8)
fig.suptitle(title)
fig.savefig(f"{out}_xi_theta_zeta.png", dpi=120)
print(f"wrote {out}_cross_sections.png, {out}_xi_rho.png, {out}_xi_theta_zeta.png")
