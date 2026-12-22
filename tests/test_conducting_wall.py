"""DESC-dependent tests for the two-surface conducting-wall vacuum response.

Pure FourierWall geometry tests live in ``tests/test_wall_geometry.py``.
"""

import inspect
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from agnimhd import (
    AssemblyConfig,
    Basis,
    FourierWall,
    SolverConfig,
    eigenpair,
    from_desc,
    load,
)

pytest.importorskip("desc")

from agnimhd.adapters import desc_vacuum  # noqa: E402
from agnimhd.adapters._vacuum.laplace import (  # noqa: E402
    _check_wall_encloses_plasma,
    _cross_surface_matrix,
    phi_matrix_pest_walled,
)
from agnimhd.adapters.desc_objective import AgniStability  # noqa: E402
from agnimhd.adapters.desc_vacuum import (  # noqa: E402
    _boundary_geometry,
    phi_matrix,
    phi_scaffold,
)

Equilibrium = pytest.importorskip("desc.equilibrium").Equilibrium
FourierRZToroidalSurface = pytest.importorskip("desc.geometry").FourierRZToroidalSurface
PowerSeriesProfile = pytest.importorskip("desc.profiles").PowerSeriesProfile
objectives = pytest.importorskip("desc.objectives")
_grid = pytest.importorskip("desc.grid")
Grid, LinearGrid = _grid.Grid, _grid.LinearGrid

DATA = Path(__file__).parent / "data"
QH_DESC_FILE = DATA / "AGNI_QH_lowres.h5"

_SMALL = dict(st=6, sz=2, q=3)
_WALL = dict(st=6, sz=2, q=3)


def _theta(n):
    """Uniform poloidal angle nodes on one field period."""
    return 2.0 * np.pi * np.arange(n) / n


def _zeta(n, nfp=1):
    """Uniform toroidal angle nodes over one field period."""
    return 2.0 * np.pi * np.arange(n) / (n * nfp)


def _pest_grid(theta, zeta):
    """PEST tensor grid ``(T, Z, points)`` on the outer boundary shell."""
    T, Z = np.meshgrid(theta, zeta, indexing="ij")
    return T, Z, np.stack([np.ones(T.size), T.ravel(), Z.ravel()], axis=-1)


def _map_pest(eq, points):
    """Map PEST ``(rho, theta_PEST, zeta)`` points to DESC coordinates."""
    return np.asarray(
        eq.map_coordinates(
            points,
            inbasis=("rho", "theta_PEST", "zeta"),
            outbasis=("rho", "theta", "zeta"),
            period=(np.inf, 2.0 * np.pi, np.inf),
            tol=1e-12,
            maxiter=50,
        )
    )


def _scaffold(eq, theta, zeta, *, wall=None, nfp=None, **kw):
    """Build a small-grid ``phi_scaffold`` with optional wall defaults."""
    opts = dict(_SMALL, verbose=False, NFP_surf=nfp)
    if wall is not None:
        if wall.st is None:
            wall = replace(wall, **_WALL)
        opts["wall"] = wall
    opts.update(kw)
    return phi_scaffold(eq, theta, zeta, **opts)


def _circular_torus_eq(R0=20.0, a=1.0, NFP=1, L=4, M=4, iota=None, pressure=None):
    """Large-aspect-ratio circular-cross-section DESC Equilibrium."""
    surf = FourierRZToroidalSurface(
        R_lmn=[R0, a], Z_lmn=[-a], modes_R=[[0, 0], [1, 0]], modes_Z=[[-1, 0]], NFP=NFP
    )
    kw = {}
    if iota is not None:
        kw["iota"] = iota
    if pressure is not None:
        kw["pressure"] = pressure
    return Equilibrium(surface=surf, L=L, M=M, N=0, NFP=NFP, **kw)


@pytest.fixture(scope="module")
def eq20():
    """R0 = 20 circular equilibrium for axisymmetric wall checks."""
    return _circular_torus_eq(R0=20.0, a=1.0, NFP=1)


@pytest.fixture(scope="module")
def eq10():
    """R0 = 10 circular equilibrium for 3-D wall checks."""
    return _circular_torus_eq(R0=10.0, a=1.0, NFP=1)


@pytest.fixture(scope="module")
def qh_eq():
    """The low-resolution stellarator-symmetric QH equilibrium."""
    return load(str(QH_DESC_FILE)).eq


@pytest.fixture(scope="module")
def qh_setup(qh_eq):
    """PEST shell data, walls, and scaffolds for 3-D QH wall checks."""
    nfp = int(qh_eq.NFP)
    basis = Basis(5, 9, 7, mpol=4, ntor=3, free_boundary=True)
    nodes = basis.nodes_and_diffmat(nfp)[0]
    theta, zeta = (np.asarray(v) for v in (nodes["theta"], nodes["zeta"]))
    T, Z, pest = _pest_grid(theta, zeta)
    rtz = _map_pest(qh_eq, pest)
    d = qh_eq.compute(
        ["R", "Z", "e_theta_PEST", "e_phi|r,v"], grid=Grid(rtz, sort=False)
    )
    R0 = float(0.5 * (np.max(d["R"]) + np.min(d["R"])))
    r_max = float(np.max(np.hypot(np.asarray(d["R"]) - R0, np.asarray(d["Z"]))))
    dA = (
        np.linalg.norm(np.cross(d["e_theta_PEST"], d["e_phi|r,v"]), axis=-1)
        * (2.0 * np.pi / theta.size)
        * (2.0 * np.pi / (zeta.size * nfp))
    )
    w_far = FourierWall.circular_torus(R0=R0, a_wall=min(0.8 * R0, 4.0 * r_max))
    # Genuine 3-D non-axisymmetric NFP=4 wall enclosing QH.
    w_close = FourierWall(
        m=(0, 1, 1),
        n=(0, 0, nfp),
        R_cos=(R0, 1.35 * r_max, 0.08 * r_max),
        Z_sin=(0.0, -1.35 * r_max, -0.06 * r_max),
        **_WALL,
    )
    assert not w_close.is_axisymmetric
    opts = dict(nfp=nfp, stellsym=bool(qh_eq.sym), chunk_size=0)
    return {
        "basis": basis,
        "T": T,
        "Z": Z,
        "rtz": rtz,
        "dA": dA,
        "R0": R0,
        "r_max": r_max,
        "w_close": w_close,
        "sc_free": _scaffold(qh_eq, theta, zeta, **opts),
        "sc_far": _scaffold(qh_eq, theta, zeta, wall=w_far, **opts),
        "sc_close": _scaffold(qh_eq, theta, zeta, wall=w_close, **opts),
    }


@pytest.mark.parametrize(("n_theta", "b_over_a"), [(17, 1.25), (16, 1.5)])
def test_concentric_torus_matches_cylindrical_wall_factor(eq20, n_theta, b_over_a):
    """Large-aspect-ratio torus matches the exact cylindrical factor (odd & even)."""
    R0, a = 20.0, 1.0
    theta = _theta(n_theta)
    rtz = np.column_stack([np.ones(n_theta), theta, np.zeros(n_theta)])
    wall = FourierWall.circular_torus(
        R0=R0,
        a_wall=b_over_a * a,
        n_theta=n_theta,
        n_zeta=1,
        n_theta_src=48,
        st=15,
        sz=13,
        q=10,
    )
    kw = dict(n_theta_src=34, st=11, sz=13, q=10, verbose=False)
    kw["NFP_surf"] = 512 if b_over_a < 1.4 else 256
    sc_free = phi_scaffold(eq20, theta, np.array([0.0]), **kw)
    sc_wall = phi_scaffold(eq20, theta, np.array([0.0]), **kw, wall=wall)
    P_free = np.asarray(phi_matrix(eq20, eq20.params_dict, sc_free, rtz))
    P_wall = np.asarray(phi_matrix(eq20, eq20.params_dict, sc_wall, rtz))
    assert np.isfinite(P_wall).all() and np.isrealobj(P_wall)

    dA = a * (R0 + a * np.cos(theta)) * (2.0 * np.pi / n_theta)
    H = 0.5 * (np.diag(dA) @ P_wall + (np.diag(dA) @ P_wall).T)
    q_mean = dA / np.linalg.norm(dA)
    proj = np.eye(n_theta) - np.outer(q_mean, q_mean)
    eigs = np.linalg.eigvalsh(proj @ H @ proj)
    assert eigs.min() > -1e-6 * eigs.max()

    for m in (1, 2, 3, 4):
        bn = np.cos(m * theta)
        bn -= np.sum(dA * bn) / np.sum(dA)
        ratio_got = float(bn @ (dA * (P_wall @ bn))) / float(bn @ (dA * (P_free @ bn)))
        ratio_exact = (1.0 + b_over_a ** (-2 * m)) / (1.0 - b_over_a ** (-2 * m))
        assert ratio_got == pytest.approx(ratio_exact, rel=1.5e-2)


def test_cross_surface_smooth_across_voronoi_node_boundary():
    """Inverse-distance dipole subtraction is exact and AD-smooth across Voronoi."""
    n_src_t, nfp = 24, 64
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.2)
    sg = LinearGrid(rho=1.0, theta=n_src_t, zeta=1, NFP=nfp, sym=False)
    data = {
        k: jnp.asarray(v)
        for k, v in wall.geometry(sg.nodes[:, 1], sg.nodes[:, 2]).items()
    }
    pbs = jnp.column_stack([jnp.ones(n_src_t), jnp.sin(jnp.asarray(sg.nodes[:, 1]))])
    th0 = np.pi / n_src_t

    def row(r, z, phi=0.0, family=0):
        ev = {
            "R": jnp.atleast_1d(jnp.asarray(r)),
            "Z": jnp.atleast_1d(jnp.asarray(z)),
            "phi": jnp.atleast_1d(jnp.asarray(phi)),
        }
        return _cross_surface_matrix(
            ev, data, sg, pbs, dipole_target=-1.0, family=family
        )[0]

    def eval_op(dth, *, phi=0.0, family=0):
        th = th0 + jnp.asarray(dth)
        return row(10.0 + jnp.cos(th), -jnp.sin(th), phi, family)

    assert np.asarray(eval_op(0.0))[0] == pytest.approx(-1.0, abs=1e-13)
    for gap in (1e-3, 1e-8, 1e-12):
        assert np.asarray(row(11.2 - gap, 0.0))[0] == pytest.approx(-1.0, abs=1e-12)

    ad = float(jax.grad(lambda d: eval_op(d)[1])(0.0))
    assert np.isfinite(ad) and abs(ad) > 1e-3
    for h in (1e-5, 1e-7):
        fd = float(eval_op(h)[1] - eval_op(-h)[1]) / (2.0 * h)
        assert fd == pytest.approx(ad, rel=1e-6)

    def eval_f7(dth):
        return eval_op(dth, phi=2.0 * np.pi / nfp, family=7)[1].real

    ad_f7 = float(jax.grad(eval_f7)(0.0))
    fd_f7 = float(eval_f7(1e-7) - eval_f7(-1e-7)) / 2e-7
    assert fd_f7 == pytest.approx(ad_f7, rel=1e-6)


def test_automatic_wall_support_cache(eq10, capsys):
    """Automatic wall support is reported once and reused from the cache."""
    theta, zeta = _theta(9), _zeta(4)
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.6)
    cache = {}
    sc1 = phi_scaffold(eq10, theta, zeta, NFP_surf=1, wall=wall, cache=cache, verbose=1)
    out = capsys.readouterr().out
    st, sz, q = sc1.wall.support
    assert f"st={st} sz={sz} q={q}" in out
    assert ("wall_support", wall, 18, 8, 1) in cache
    sc2 = phi_scaffold(eq10, theta, zeta, NFP_surf=1, wall=wall, cache=cache, verbose=1)
    assert capsys.readouterr().out == ""
    assert sc2.wall.support == sc1.wall.support
    sc3 = phi_scaffold(eq10, theta, zeta, NFP_surf=1, wall=wall, verbose=False)
    assert sc3.wall.support == sc1.wall.support


def test_wall_enclosure_rejects_intersecting_plasma(eq20, eq10, qh_eq, qh_setup):
    """Scaffold and eager solver reject inner, crossing, off-grid, and NFP walls."""
    theta13 = _theta(13)
    for bad_wall in (
        FourierWall.circular_torus(R0=20.0, a_wall=0.8),
        FourierWall.circular_torus(R0=20.7, a_wall=1.3),
    ):
        with pytest.raises(ValueError, match="does not strictly enclose"):
            _scaffold(eq20, theta13, np.array([0.0]), wall=bad_wall, nfp=128)

    # Eager phi_matrix rejects a trial plasma expanding past the wall.
    sc = _scaffold(
        eq20,
        theta13,
        np.array([0.0]),
        wall=FourierWall.circular_torus(R0=20.0, a_wall=1.25),
        nfp=128,
    )
    bad_p = {
        k: v.copy() if hasattr(v, "copy") else v for k, v in eq20.params_dict.items()
    }
    bad_p["R_lmn"] = jnp.asarray(bad_p["R_lmn"]).at[1].set(1.4)
    rtz = np.column_stack([np.ones(13), theta13, np.zeros(13)])
    with pytest.raises(ValueError, match="does not strictly enclose"):
        phi_matrix(eq20, bad_p, sc, rtz)

    # Off-grid 3-D shifted ripple crossing between toroidal grid slices.
    shift, ripple = np.pi / 16.0, 0.0303
    shifted = FourierWall(
        (0, 1, 0),
        (0, 0, 1),
        (10.0, 1.03, ripple * np.cos(shift)),
        (0.0, -1.03, 0.0),
        (0.0, 0.0, -ripple * np.sin(shift)),
    )
    with pytest.raises(ValueError, match="does not strictly enclose"):
        _scaffold(eq10, _theta(9), _zeta(4), wall=shifted, nfp=1)

    # n = 1 wall enclosing period 0 of NFP = 4 QH yet intersecting another period.
    R_c, r_max = qh_setup["R0"], qh_setup["r_max"]
    a0, da = 1.15 * r_max, 0.35 * r_max
    w_n1 = FourierWall(
        (0, 1, 1, 1),
        (0, 0, 1, -1),
        (R_c, a0, 0.5 * da, 0.5 * da),
        (0.0, -a0, -0.5 * da, -0.5 * da),
        n_theta_src=9,
        n_zeta_src=8,
        st=4,
        sz=2,
        q=3,
    )
    with pytest.raises(ValueError, match="does not strictly enclose"):
        _scaffold(
            qh_eq,
            _theta(9),
            _theta(8),
            wall=w_n1,
            nfp=1,
            n_theta_src=9,
            n_zeta_src=8,
            st=4,
        )

    # Direct _check_wall_encloses_plasma: valid wall=None fallback + nonfinite reject.
    sc10 = _scaffold(
        eq10,
        _theta(9),
        _zeta(4),
        wall=FourierWall.circular_torus(
            10.0, 1.6, n_theta_src=9, n_zeta_src=4, st=4, sz=2, q=3
        ),
        nfp=1,
        n_theta_src=9,
        n_zeta_src=4,
        st=4,
    )
    sn = np.transpose(
        _pest_grid(_theta(9), _zeta(4))[2].reshape(9, 4, 3), (1, 0, 2)
    ).reshape(-1, 3)
    geom = _boundary_geometry(eq10, eq10.params_dict, sn, False, 9, 4)
    assert (
        _check_wall_encloses_plasma(
            geom,
            geom,
            sc10.src_pest_grid,
            sc10.wall.source_data,
            sc10.wall.eval_data,
            sc10.wall.src_grid,
            wall=None,
        )
        is True
    )
    bad_src = dict(
        sc10.wall.source_data, R=sc10.wall.source_data["R"].at[0].set(np.nan)
    )
    with pytest.raises(ValueError, match="finite"):
        phi_matrix_pest_walled(
            geom,
            sc10.interpolator,
            sc10.source_transform,
            sc10.eval_transform,
            bad_src,
            sc10.wall.eval_data,
            sc10.wall.interpolator,
            sc10.wall.source_transform,
            sc10.wall.eval_transform,
            wall=None,
        )


def test_walled_3d_even_grid_gauge_conditioning():
    """Even (wide) and odd (square) 3-D grids keep the Fredholm gauge well posed."""
    surf = FourierRZToroidalSurface(
        R_lmn=[10.0, 1.0, 0.05],
        Z_lmn=[-1.0, 0.05],
        modes_R=[[0, 0], [1, 0], [1, 1]],
        modes_Z=[[-1, 0], [-1, 1]],
        NFP=4,
    )
    eq = Equilibrium(surface=surf, L=4, M=4, N=2, NFP=4)
    wall = FourierWall.circular_torus(R0=10.0, a_wall=1.6)
    energies = {}
    for nt, nz in ((8, 4), (7, 5)):
        th, ze = _theta(nt), _zeta(nz, 4)
        T, _, pest = _pest_grid(th, ze)
        rtz = _map_pest(eq, pest)
        sc = _scaffold(eq, th, ze, wall=wall, nfp=4, chunk_size=0)
        P = np.asarray(phi_matrix(eq, eq.params_dict, sc, rtz))
        assert np.isfinite(P).all() and np.linalg.norm(P) < 1e3
        d = eq.compute(["e_theta_PEST", "e_phi|r,v"], grid=Grid(rtz, sort=False))
        dA = (
            np.linalg.norm(np.cross(d["e_theta_PEST"], d["e_phi|r,v"]), axis=-1)
            * (2.0 * np.pi / nt)
            * (2.0 * np.pi / (nz * 4))
        )
        bn = np.cos(2.0 * T.ravel())
        bn -= np.sum(dA * bn) / np.sum(dA)
        energies[(nt, nz)] = float(bn @ (dA * (P @ bn)))
    assert energies[(8, 4)] == pytest.approx(energies[(7, 5)], rel=1e-2)


@pytest.mark.parametrize("family", [0, 1])
def test_walled_3d_far_wall_energy_ordering(family, qh_eq, qh_setup):
    """Far wall approaches no-wall; close wall raises energy for real & complex."""
    s = qh_setup
    P_free, P_far, P_close = (
        np.asarray(phi_matrix(qh_eq, qh_eq.params_dict, s[k], s["rtz"], family=family))
        for k in ("sc_free", "sc_far", "sc_close")
    )
    assert (family == 0) == np.isrealobj(P_close)
    assert np.isfinite(P_far).all() and np.isfinite(P_close).all()

    T, Z, dA = s["T"], s["Z"], s["dA"]
    bn = np.cos(2.0 * T) * (np.exp(1j * family * Z) if family else 1.0)
    dA_2d = dA.reshape(T.shape)
    bn -= np.sum(dA_2d * bn, axis=0, keepdims=True) / np.sum(
        dA_2d, axis=0, keepdims=True
    )
    bn = bn.ravel()
    W = [float(np.vdot(dA * bn, P @ bn).real) for P in (P_free, P_far, P_close)]
    assert W[2] > W[1] > W[0] > 0.0
    assert abs(W[1] / W[0] - 1.0) < 0.05


def test_walled_3d_phi_matrix_jit_and_ad(qh_eq, qh_setup):
    """Walled phi_matrix JIT-matches eager and AD matches finite differences."""
    params = qh_eq.params_dict
    sc, rtz = qh_setup["sc_close"], qh_setup["rtz"]
    P_close = np.asarray(phi_matrix(qh_eq, params, sc, rtz))

    def f(p):
        return phi_matrix(qh_eq, p, sc, rtz, family=0)

    np.testing.assert_allclose(
        np.asarray(jax.jit(f)(params)), P_close, rtol=1e-10, atol=1e-13
    )
    rng = np.random.default_rng(7)
    W_mat = rng.standard_normal(P_close.shape)
    d_tan = {k: np.zeros_like(v) for k, v in params.items()}
    for k in ("R_lmn", "Z_lmn"):
        d_tan[k] = rng.standard_normal(np.shape(params[k]))
    d_norm = np.sqrt(sum(np.sum(d_tan[k] ** 2) for k in ("R_lmn", "Z_lmn")))
    d_tan = {k: v / d_norm for k, v in d_tan.items()}

    def scalar(p):
        return jnp.sum(W_mat * f(p))

    _, jvp_val = jax.jvp(scalar, (params,), (d_tan,))
    h = 1e-6
    p_plus = {k: v + h * d_tan[k] for k, v in params.items()}
    p_minus = {k: v - h * d_tan[k] for k, v in params.items()}
    fd_val = float(scalar(p_plus) - scalar(p_minus)) / (2.0 * h)
    assert np.isfinite(float(jvp_val)) and abs(float(jvp_val)) > 0.0
    assert float(jvp_val) == pytest.approx(fd_val, rel=1e-4)


def test_walled_3d_from_desc_and_stability(qh_eq, qh_setup):
    """from_desc and AgniStability propagate wall, need free_boundary, reject hits."""
    basis, r_max, w_close = qh_setup["basis"], qh_setup["r_max"], qh_setup["w_close"]
    with pytest.raises(ValueError, match="free_boundary=True"):
        from_desc(qh_eq, basis, free_boundary=False, wall=w_close)
    with pytest.raises(ValueError, match="free_boundary=True"):
        AgniStability(qh_eq, basis, free_boundary=False, wall=w_close)
    # Keep ``target`` in its pre-wall positional slot (index 18, after self).
    params_sig = list(inspect.signature(AgniStability.__init__).parameters)
    assert params_sig.index("target") == 19 and params_sig.index("wall") > 19

    opts = dict(family=0, coarse=basis.coarse(), phi_st=6, phi_sz=2, phi_q=3)
    eq_w, dm_w, (eq_cw, _, _) = from_desc(qh_eq, basis, wall=w_close, **opts)
    eq_free, _, (eq_free_c, _, _) = from_desc(qh_eq, basis, **opts)
    assert eq_w.free_boundary and eq_cw.free_boundary
    assert not np.allclose(eq_w.phi_matrix, eq_free.phi_matrix)
    assert not np.allclose(eq_cw.phi_matrix, eq_free_c.phi_matrix)

    dense = SolverConfig(eigensolver="dense", sigma=1e-2, num_matvecs=40)
    g2_ref = float(eigenpair(eq_w, dm_w, AssemblyConfig(), dense)[0])
    assert np.isfinite(g2_ref)
    obj = AgniStability(
        qh_eq,
        basis,
        family=0,
        solver=dense,
        free_boundary=True,
        phi_st=6,
        phi_sz=2,
        phi_q=3,
        wall=w_close,
    )
    obj.build(verbose=0)
    g2_obj = float(obj.compute(qh_eq.params_dict)[0])
    assert g2_obj == pytest.approx(g2_ref, rel=1e-4, abs=1e-7)

    compiled = jax.jit(obj.compute)
    params = qh_eq.params_dict
    k0 = np.flatnonzero(np.all(qh_eq.R_basis.modes == [0, 0, 0], axis=1))[0]
    bad = dict(params, R_lmn=params["R_lmn"].at[k0].add(2 * r_max))
    assert float(compiled(params)[0]) == pytest.approx(g2_obj, abs=1e-7)
    assert np.isnan(float(compiled(bad)[0]))
    assert float(compiled(params)[0]) == pytest.approx(g2_obj, abs=1e-7)


def _walled_objective(eq, solver, **kwargs):
    """Walled axisymmetric AgniStability on a compact circular-torus basis."""
    basis = Basis(5, 11, 1, mpol=4, free_boundary=True)
    return AgniStability(
        eq,
        basis,
        assembly=AssemblyConfig(axisym=True, n_mode_axisym=1, gamma=0.0),
        solver=solver,
        free_boundary=True,
        wall=FourierWall.circular_torus(20.0, 1.25, st=7, sz=7, q=5),
        phi_st=7,
        phi_sz=7,
        phi_q=5,
        **kwargs,
    )


def test_walled_jd_warm_start_rejects_invalid_trials(monkeypatch):
    """Physical and coarse-only invalid trials return NaN and preserve warm start."""
    eq = _circular_torus_eq(R0=20.0, a=1.0, NFP=1, iota=0.4)
    solver = SolverConfig(eigensolver="jd", sigma=0.1, num_matvecs=60)
    stability = _walled_objective(eq, solver, warm_start=True)
    stability.build(verbose=0)
    warm = stability._warm
    params = {k: np.asarray(v) for k, v in eq.params_dict.items()}

    def shift(key, idx, delta):
        arr = np.array(params[key], copy=True)
        arr[idx] += delta
        return dict(params, **{key: arr})

    r00 = int(np.flatnonzero(np.all(np.asarray(eq.R_basis.modes) == 0, axis=1))[0])
    bad_wall = shift("R_lmn", r00, 0.35)
    z_idx = np.asarray(params["Z_lmn"]).size - 1
    z_bad = float(np.asarray(params["Z_lmn"]).ravel()[z_idx]) + 1e-3
    bad_coarse = shift("Z_lmn", z_idx, 1e-3)
    real_phi_matrix = desc_vacuum.phi_matrix

    def inject_coarse_nan(eq_, p, scaffold, bnd_rtz, family=0):
        P = real_phi_matrix(eq_, p, scaffold, bnd_rtz, family=family)
        if scaffold is stability._coarse_phi_scaffold:
            hit = jnp.isclose(p["Z_lmn"][z_idx], z_bad, rtol=0.0, atol=1e-9)
            P = jnp.where(hit, jnp.full_like(P, jnp.nan), P)
        return P

    monkeypatch.setattr(desc_vacuum, "phi_matrix", inject_coarse_nan)
    compiled = jax.jit(stability.compute)

    def call(p):
        out = compiled(p)
        jax.effects_barrier()
        return float(np.asarray(out)[0])

    def snap():
        return warm.valid, warm.v.copy(), warm.gamma2, warm.reads, warm.hits

    def assert_unchanged(before):
        assert (warm.valid, warm.gamma2, warm.reads, warm.hits) == (
            before[0],
            before[2],
            before[3],
            before[4],
        )
        np.testing.assert_array_equal(warm.v, before[1])

    first = call(params)
    assert np.isfinite(first) and warm.valid and np.isfinite(warm.v).all()
    assert (warm.reads, warm.hits) == (1, 0)
    kept = snap()

    assert np.isnan(call(bad_wall))
    assert_unchanged(kept)
    assert call(params) == pytest.approx(first, rel=1e-8, abs=1e-12)
    assert (warm.reads, warm.hits) == (2, 1)
    kept = snap()

    assert np.isnan(call(bad_coarse))
    assert_unchanged(kept)
    assert call(params) == pytest.approx(first, rel=1e-8, abs=1e-12)
    assert (warm.reads, warm.hits) == (3, 2)


@pytest.mark.slow
def test_walled_dense_objective_derivative_matches_centered_fd():
    """Walled dense AgniStability Jacobian matches centered FD on top components."""
    eq = _circular_torus_eq(
        R0=20.0,
        a=1.0,
        NFP=1,
        L=3,
        M=3,
        iota=0.4,
        pressure=PowerSeriesProfile([3000.0, -3000.0], modes=[0, 2]),
    )
    solver = SolverConfig(eigensolver="dense", sigma=0.1, num_matvecs=60)
    objective = objectives.ObjectiveFunction(
        (_walled_objective(eq, solver),), deriv_mode="blocked"
    )
    objective.build(verbose=0)
    x = objective.x(eq)
    value = float(objective.compute_scaled_error(x)[0])
    jac = np.asarray(objective.jac_scaled_error(x))[0]
    assert np.isfinite(value) and abs(value) > 1e-10
    assert jac.shape == x.shape and np.all(np.isfinite(jac))
    assert np.max(np.abs(jac)) > 1e-10
    h = 1e-6
    for i in np.argsort(-np.abs(jac))[:2]:
        step = np.zeros_like(x)
        step[i] = h
        plus, minus = (
            float(objective.compute_scaled_error(x + s)[0]) for s in (step, -step)
        )
        assert (plus - minus) / (2.0 * h) == pytest.approx(jac[i], rel=1e-4)
