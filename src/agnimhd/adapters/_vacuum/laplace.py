"""The exterior Neumann problem on the plasma boundary: ``phi_matrix_pest``.

Ported from branch ``ku/laplace`` of DESC (https://github.com/PlasmaControl/DESC):

* ``_D_plus_half``, the double layer plus the jump's 1/2;
* the single layer ``S[B0*n]`` (``_S_B0_n``), which ``_compute_single_layer_matrix``
  is built from.

Changed here: the single layer made a matrix, ``_compute_single_layer_matrix``;
``_interp_to_potential_grid``, ``_lsmr_compute_phi_matrix``, ``potential_data_pest``
and ``phi_matrix_pest`` written here; opposite sign convention for phi_matrix;
the least-squares solve by QR (``_lstsq_qr``) for a smooth derivative; the source and
eval Phi transforms passed in; ``family``: support for nonzero toroidal mode
families.

Branch of PlasmaControl/DESC quoted above:

    ku/laplace   f3b0c0de876bb5df75d7a24c2ca3d0276106e328  (Kaya Unalmis, Dario Panici)

DESC is MIT licensed:

    Copyright (c) 2020 Daniel Dudt, Rory Conlin, Dario Panici, Kaya Unalmis,
    Yigit Gunsur Elmacioglu, Rahul Gaur, Patrick Kim, Egemen Kolemen
"""

import jax
import numpy as np
from desc.backend import fori_loop, jnp
from desc.batching import batch_map
from desc.utils import errorif, rpz2xyz, rpz2xyz_vec
from interpax_fft import rfft_interp2d
from jax.scipy.linalg import solve_triangular

from ..._enclosure import Surface, check_nested
from ._utils import apply
from .singularities import (
    _G,
    _grad_G,
    _kernel_dipole,
    _kernel_dipole_plus_half,
    _kernel_monopole,
    _prune_data,
    singular_integral,
)


def _interp_to_potential_grid(data, source_grid, potential_grid, keys):
    """FFT-interpolate periodic surface data from the source grid to the eval grid.

    Only quantities that are PERIODIC in (theta, zeta) may go through here -- R, Z
    and omega. phi may not: it is secular in zeta (it advances by 2*pi per toroidal
    transit), so the callers take its secular part from the target grid's own nodes.
    """
    dt = 2 * jnp.pi / source_grid.num_theta
    dz = 2 * jnp.pi / source_grid.num_zeta / source_grid.NFP

    def fun(x):
        return rfft_interp2d(
            source_grid.meshgrid_reshape(x, "rtz")[0],
            potential_grid.num_theta,
            potential_grid.num_zeta,
            dx=dt,
            dy=dz,
        ).ravel(order="F")

    return apply(data, fun, keys)


def _D_plus_half(
    eval_data,
    source_data,
    interpolator,
    basis=None,
    chunk_size=None,
    prune_data=True,
    _D_quad=False,
    family=0,
):
    """Compute (D[Φ] + Φ/2)(x).

    D[Φ](x) = ∫_y Φ(y)〈∇_x G(x−y),ds(y)〉.

    The integral runs over the N_source quadrature points (``source_data``,
    ``interpolator.source_grid``) and is evaluated at the N_eval points
    (``eval_data``, ``interpolator.eval_grid``). The two need not match.

    Parameters
    ----------
    eval_data : dict
        Data at the N_eval evaluation points. With ``basis`` supplied,
        ``eval_data["Phi(x)"]`` is the eval-grid Vandermonde,
        shape (N_eval, N_modes).
    source_data : dict
        Data at the N_source quadrature points. With ``basis`` supplied,
        ``source_data["Phi"]`` is the source-grid Vandermonde,
        shape (N_source, N_modes).
    basis : DoubleFourierSeries
        If not supplied, then computes (D[Φ] + Φ/2)(x), shape (N_eval,).
        If supplied, then constructs the operator which
        acts on the spectral coefficients of Φ in the supplied + secular basis,
        shape (N_eval, N_modes).
    prune_data : bool
        Whether the data should be pruned. Default is True.
    _D_quad : bool
        Set to ``True`` to perform double layer potential quadrature without removing
        singularities. Default is ``False``. This is intended for developer use.
    """
    # With a basis, Phi is the source-grid Vandermonde: band-limited and
    # resolved by the source grid, so the polar interpolation reproduces it exactly.
    ndim = 1 if basis is None else basis.num_modes

    kernel = _kernel_dipole if _D_quad else _kernel_dipole_plus_half

    result = singular_integral(
        eval_data,
        source_data,
        interpolator,
        kernel,
        ndim=ndim,
        chunk_size=chunk_size,
        _prune_data=prune_data,
        family=family,
    )
    if ndim == 1:
        result = result.squeeze(-1)

    if _D_quad:
        result += eval_data["Phi(x)"] / 2

    return result


def _compute_single_layer_matrix(
    eval_data,
    source_data,
    interpolator,
    chunk_size=None,
    ndim=None,
    family=0,
):
    """Compute the single-layer operator as a matrix M_S where S[B0*n] = M_S @ B_n.

    Parameters
    ----------
    eval_data : dict
        Data at the N_eval evaluation points (R, phi, Z and any eval_keys needed
        by the kernel).
    source_data : dict
        Data at the N_source quadrature points: the geometry, |e_theta_PEST x e_phi|r,v|
        and ``B0*n``, one column per mode. N_source need not equal
        N_eval.
    interpolator : FFTInterpolator
    chunk_size : int or None
        Chunk size for eval-point batching *inside* each ``singular_integral`` call.
    ndim : int or None
        Number of columns carried through the integral, i.e. N_modes when
        ``source_data["B0*n"]`` is a Vandermonde matrix.

    Returns
    -------
    M_S : jnp.ndarray, shape (N_eval, N_modes)
        Matrix satisfying S[B0*n] = M_S @ B_n.
    """
    source_grid = interpolator.source_grid

    eval_data_p, source_data_p = _prune_data(
        eval_data, interpolator.eval_grid, source_data, source_grid, _kernel_monopole
    )
    spectral_matrix = singular_integral(
        eval_data_p,
        source_data_p,
        interpolator,
        _kernel_monopole,
        chunk_size=chunk_size,
        _prune_data=False,
        ndim=ndim,
        family=family,
    )
    return spectral_matrix


def _lstsq_qr(D, B):
    """``jnp.linalg.lstsq(D, B)[0]`` by a reduced QR, for a smooth derivative."""
    if D.shape[0] < D.shape[1]:
        Q, R = jnp.linalg.qr(D.conj().T)
        return Q @ solve_triangular(R.conj().T, B, lower=True)
    Q, R = jnp.linalg.qr(D)
    return solve_triangular(R, Q.conj().T @ B, lower=False)


def _lsmr_compute_phi_matrix(
    eval_data,
    source_data,
    interpolator,
    source_transform,
    eval_transform,
    chunk_size=None,
    _D_quad=False,
    family=0,
):
    """Compute matrix A where Phi = -A @ B_n.

    Constructs the double-layer operator D and single-layer matrix M_S, then
    solves D @ A_mn = M_S in one batch, returning E @ A_mn where E is the
    Vandermonde matrix (so the output maps directly to nodal potential values).

    Two grids, and they need not have the same size:

    * the source grid (``interpolator.source_grid``) holds the N_source
      quadrature points that discretize the singular integrals;
    * the eval grid (``interpolator.eval_grid``) holds the N_eval points where
      those integrals are evaluated, i.e. where B_n is supplied and Phi is
      wanted.

    Refining only the source grid resolves the singular integral -- which is
    what makes the discrete operator self-adjoint in the surface measure --
    without changing the size of the returned matrix or the number of modes.

    Parameters
    ----------
    eval_data : dict
        Data at the N_eval evaluation points (geometry, not B0*n).
    source_data : dict
        Data at the N_source quadrature points (geometry including
        |e_theta_PEST x e_phi|r,v|).
    interpolator : FFTInterpolator
        Carries both grids; nothing in it requires N_source == N_eval.
    source_transform : Transform
        The Phi basis on the source grid, ``direct1``: its Vandermonde is what the
        quadrature integrates against.
    eval_transform : Transform
        The same basis on the eval grid, ``direct1`` with its pseudoinverse: B_n is
        nodal there. ``source_transform`` itself when the two grids coincide. Both
        grids are uniform PEST grids fixed by the resolution, so both transforms are
        built once (``desc_vacuum.phi_scaffold``) and reused on every call.
    chunk_size : int or None
        Inner chunk size for eval-point batching inside each ``singular_integral`` call.
    _D_quad : bool
    family : int
        Toroidal mode family ``x``: ``B_n`` and ``Phi`` are ``exp(i x zeta)`` times
        NFP-periodic functions. The unknowns stay the periodic part's coefficients in
        ``basis``; ``Phi`` and ``B0*n`` carry the phase inside the integrals
        (``singularities``), the eval-side values here. ``0``: as before, real.

    Returns
    -------
    A_mn : jnp.ndarray, shape (N_modes, N_eval)
        Nodal B_n on the eval grid -> spectral coefficients of Phi's periodic part.
    A : jnp.ndarray, shape (N_eval, N_eval)
        Matrix satisfying -Phi = A @ B_n, both nodal on the eval grid,
        B_n along the outward normal. With this sign the vacuum energy is
        +(1/2mu_0) int B_n (A B_n) dS >= 0. With ``family``, complex, and both
        ``B_n`` and ``Phi`` are the full (phased) values on the eval nodes.
    """
    eval_grid = interpolator.eval_grid
    source_grid = interpolator.source_grid

    basis = source_transform.basis
    assert eval_transform.basis is basis
    assert eval_transform.grid.num_nodes == interpolator.eval_grid.num_nodes
    assert source_transform.grid.num_nodes == interpolator.source_grid.num_nodes
    assert source_grid.can_fft2, f"pest_grid must have can_fft2=True, got {source_grid}"
    assert (
        eval_grid.can_fft2
    ), f"potential pest_grid must have can_fft2=True, got {eval_grid}"
    # The mode count is bounded by the EVAL grid, never by the source grid, so
    # refining the quadrature alone never changes the number of unknowns.
    assert basis.M <= eval_grid.M
    assert basis.N <= eval_grid.N

    # Vandermonde matrices: `matrices["direct1"][0][0][0]` is basis.evaluate(grid).
    Phi_src = source_transform.matrices["direct1"][0][0][0]  # (N_source, N_modes)
    Phi_eval = eval_transform.matrices["direct1"][0][0][0]  # (N_eval, N_modes)

    # B_n is supplied nodally on the eval grid
    pinv_eval = eval_transform.matrices["pinv"]  # (N_modes, N_eval)
    if family:
        # Full values on the eval nodes are exp(i n zeta) times the periodic part
        phase = jnp.exp(1j * family * jnp.asarray(eval_grid.nodes[:, 2]))
        Phi_eval = phase[:, None] * Phi_eval
        pinv_eval = pinv_eval * jnp.conj(phase)[None, :]

    # Double-layer operator D, shape (N_eval, N_modes). Prune into a separate
    # copy so the original dicts are still available for M_S below.
    eval_data_d, source_data_d = _prune_data(
        eval_data,
        eval_grid,
        source_data,
        source_grid,
        _kernel_dipole_plus_half,
    )
    eval_data_d["Phi(x)"] = Phi_eval  # (N_eval, N_modes)
    source_data_d["Phi"] = Phi_src  # (N_source, N_modes)

    # B_n for the single layer, in the same basis: one column per mode
    source_data["B0*n"] = source_transform.matrices["direct1"][0][0][0]

    D = _D_plus_half(
        eval_data_d,
        source_data_d,
        interpolator,
        basis,
        chunk_size,
        prune_data=False,
        _D_quad=_D_quad,
        family=family,
    )
    assert D.shape == (eval_grid.num_nodes, basis.num_modes)
    # D + 1/2 -> D - 1/2: the exterior Neumann problem
    D -= Phi_eval

    # Single-layer matrix M_S, shape (N_eval, N_modes). Uses the original
    # (unpruned) data so that |e_theta_PEST x e_phi|r,v| is available.
    M_S = _compute_single_layer_matrix(
        eval_data,
        source_data,
        interpolator,
        chunk_size,
        ndim=basis.num_modes,
        family=family,
    )
    # Solve D @ A_mn = M_S for all N_modes right-hand sides simultaneously.
    # A_mn is (N_modes, N_modes) here; @ pinv_eval makes it (N_modes, N_eval).
    if eval_grid.num_nodes == basis.num_modes:
        A_mn = jnp.linalg.solve(D, M_S)
    else:
        A_mn = _lstsq_qr(D, M_S)
    A_mn = A_mn @ pinv_eval  # (N_modes, N_eval)

    # -Phi = Phi_eval @ A_mn @ B_n, shape (N_eval, N_eval), B_n along the
    # outward normal: the sign that makes the vacuum energy +int B_n (A B_n) dS / 2.
    return A_mn, Phi_eval @ A_mn


def potential_data_pest(data, pest_grid, potential_grid=None):
    """R, phi, Z (and theta, zeta) on the eval grid.

    ``data`` is the source-grid geometry. With a separate eval grid, R and Z are
    FFT-interpolated in the PEST angles and phi is the eval nodes' zeta

    Assumes DESC and PEST use the same toroidal angle.
    """
    potential_grid = pest_grid if potential_grid is None else potential_grid
    if potential_grid == pest_grid:
        out = apply(data, subset=("R", "phi", "Z"))
    else:
        out = _interp_to_potential_grid(data, pest_grid, potential_grid, ("R", "Z"))
        out["phi"] = potential_grid.nodes[:, 2]
    out["theta"] = potential_grid.nodes[:, 1]
    out["zeta"] = potential_grid.nodes[:, 2]
    return out


def phi_matrix_pest(
    source_data,
    interpolator,
    source_transform,
    eval_transform,
    chunk_size=None,
    _D_quad=False,
    family=0,
):
    """``(A_mn, phi_matrix)`` with ``-Phi = phi_matrix @ B_n``.

    Parameters
    ----------
    source_data : dict
        Source-grid geometry, BIEST order: ``R``, ``phi``, ``Z``,
        ``e_theta_PEST x e_phi|r,v``, ``|e_theta_PEST x e_phi|r,v|`` (and ``zeta``,
        ``omega``).
    interpolator : FFTInterpolator
        Its grids are the source and eval grids.
    source_transform, eval_transform : desc.transform.Transform
        The Phi basis on the source and on the eval grid; see
        :func:`_lsmr_compute_phi_matrix`.
    family : int
        Toroidal mode family of the boundary data; see
        :func:`_lsmr_compute_phi_matrix`.
    """
    eval_data = potential_data_pest(
        source_data, interpolator.source_grid, interpolator.eval_grid
    )
    return _lsmr_compute_phi_matrix(
        eval_data=eval_data,
        source_data=source_data,
        interpolator=interpolator,
        source_transform=source_transform,
        eval_transform=eval_transform,
        chunk_size=chunk_size,
        _D_quad=_D_quad,
        family=family,
    )


#: Inverse-squared-distance exponent ``q`` (weight ``~ d^{-2q} = d^{-16}``) for
#: smooth cross-surface dipole density subtraction. Sharp enough to localize
#: density subtraction to the nearest wall/plasma patch without attenuating low
#: harmonics on coarse grids, while remaining ``C^inf`` smooth and
#: scale-invariant across Voronoi node boundaries.
_SMOOTH_SUB_POWER = 8


def _cross_surface_matrix(
    eval_data,
    source_data,
    source_grid,
    Phi_src,
    dipole_target=None,
    family=0,
):
    """Smooth cross-surface boundary-integral operator, shape ``(N_eval, N_modes)``.

    Integrates over all ``source_grid.NFP`` periods of a source surface onto a
    disjoint target surface, factored as ``K_eff @ Phi_src``:

    * ``dipole_target is None``: single-layer (monopole) operator ``S``.
    * ``dipole_target`` given (``-1.0`` inside the source surface, ``0.0``
      outside): double-layer (dipole) operator ``D`` with smooth,
      scale-invariant inverse-distance-weighted density subtraction
      (``w_ij ~ |x_i - y_j|^{-16}``) so ``D[1] = dipole_target`` to machine
      precision while keeping exact ``C^inf`` autodiff across nearest-node
      transitions.
    """
    errorif(
        not source_grid.can_fft2,
        ValueError,
        "source_grid must support 2-D FFT quadrature (can_fft2=True).",
    )
    errorif(
        source_grid.num_zeta == 1 and source_grid.NFP == 1,
        msg="Source grid cannot compute toroidal effects; increase NFP.",
    )
    ht = 2.0 * jnp.pi / source_grid.num_theta
    hz = 2.0 * jnp.pi / source_grid.num_zeta / source_grid.NFP
    ds = ht * hz
    nfp = int(source_grid.NFP)

    eval_xyz = rpz2xyz(
        jnp.column_stack([eval_data["R"], eval_data["phi"], eval_data["Z"]])
    )
    src_R = jnp.asarray(source_data["R"])
    src_Z = jnp.asarray(source_data["Z"])
    src_phi0 = jnp.asarray(source_data["phi"])
    src_zeta0 = jnp.asarray(source_data["zeta"])
    n_eval = eval_xyz.shape[0]
    n_src = src_R.shape[0]

    # Cap per-chunk (c, n_src, 3) float64 tensor to ~128 MiB.
    csize = max(1, min(n_eval, int((128 * 1024 * 1024) // max(n_src * 24, 1))))
    dtype = jnp.complex128 if family else jnp.float64
    Phi_src_arr = jnp.asarray(Phi_src)

    if dipole_target is None:
        src_dA = jnp.asarray(source_data["|e_theta_PEST x e_phi|r,v|"])

        def body_monopole(p, K_acc):
            shift = p * (2.0 * jnp.pi / nfp)
            src_xyz = rpz2xyz(jnp.column_stack([src_R, src_phi0 + shift, src_Z]))

            def eval_chunk(ev_xyz):
                dx = ev_xyz[:, jnp.newaxis, :] - src_xyz[jnp.newaxis, :, :]
                return ds * src_dA[jnp.newaxis, :] * _G(dx)

            K_p = batch_map(eval_chunk, eval_xyz, csize)
            if family:
                K_p = K_p * jnp.exp(1j * family * shift)
            return K_acc + K_p

        K_eff = fori_loop(
            0, nfp, body_monopole, jnp.zeros((n_eval, n_src), dtype=dtype)
        )
        if family:
            K_eff = K_eff * jnp.exp(1j * family * src_zeta0)[jnp.newaxis, :]
        return K_eff @ Phi_src_arr

    src_n_rpz = jnp.asarray(source_data["e_theta_PEST x e_phi|r,v"])
    rows = jnp.arange(n_eval, dtype=jnp.int32)
    idx_src = jnp.arange(n_src, dtype=jnp.int32)[jnp.newaxis, :]

    def body_dipole(p, carry):
        (
            K_other,
            s_other,
            K_star,
            W_other,
            Z_other,
            u_star,
            s_prev,
            best_j,
            best_shift,
        ) = carry
        shift = p * (2.0 * jnp.pi / nfp)
        phi_p = src_phi0 + shift
        src_xyz = rpz2xyz(jnp.column_stack([src_R, phi_p, src_Z]))
        src_n_xyz = rpz2xyz_vec(src_n_rpz, phi=phi_p)

        def eval_chunk(ev_xyz):
            dx = ev_xyz[:, jnp.newaxis, :] - src_xyz[jnp.newaxis, :, :]
            K_c = ds * jnp.sum(_grad_G(dx) * src_n_xyz[jnp.newaxis, :, :], axis=-1)
            d2 = jnp.maximum(jnp.sum(dx * dx, axis=-1), 1e-300)
            j_c = jax.lax.stop_gradient(jnp.argmin(d2, axis=-1).astype(jnp.int32))
            d2_c_min = jax.lax.stop_gradient(
                jnp.take_along_axis(d2, j_c[:, jnp.newaxis], axis=-1)[:, 0]
            )
            is_star_c = idx_src == j_c[:, jnp.newaxis]
            K_c_star = jnp.take_along_axis(K_c, j_c[:, jnp.newaxis], axis=-1)[:, 0]
            K_c_rest = jnp.where(is_star_c, 0.0, K_c)
            u_c_all = (d2_c_min[:, jnp.newaxis] / d2) ** _SMOOTH_SUB_POWER
            u_c_star = jnp.take_along_axis(u_c_all, j_c[:, jnp.newaxis], axis=-1)[:, 0]
            u_c_rest = jnp.where(is_star_c, 0.0, u_c_all)
            return K_c_rest, K_c_star, u_c_rest, u_c_star, d2_c_min, j_c

        K_p_rest, K_p_star, u_p_rest_loc, u_p_star_loc, d2_p_min, j_p = batch_map(
            eval_chunk, eval_xyz, csize
        )

        # Single-pass partition into the global nearest node (p*, j*) and all
        # other nodes: keeps the O(1/gap^2) spike out of s_other and cancels
        # u_star * phi_star algebraically while preserving C^inf derivatives.
        is_better = jax.lax.stop_gradient((p == 0) | (d2_p_min < s_prev))
        s_new = jax.lax.stop_gradient(jnp.where(is_better, d2_p_min, s_prev))
        scale_prev = jax.lax.stop_gradient(
            jnp.where(p == 0, 0.0, (s_new / s_prev) ** _SMOOTH_SUB_POWER)
        )
        scale_cur = jax.lax.stop_gradient((s_new / d2_p_min) ** _SMOOTH_SUB_POWER)

        u_p_star = u_p_star_loc * scale_cur
        u_p_rest = u_p_rest_loc * scale_cur[:, jnp.newaxis]
        u_star_scaled = u_star * scale_prev
        old_star_u = jnp.where((p > 0) & is_better, u_star_scaled, 0.0)
        cur_star_u_to_other = jnp.where((p > 0) & (~is_better), u_p_star, 0.0)

        Z_other = (
            Z_other * scale_prev
            + old_star_u
            + jnp.sum(u_p_rest, axis=-1)
            + cur_star_u_to_other
        )
        W_other = W_other * scale_prev[:, jnp.newaxis]

        old_K_to_other = jnp.where((p > 0) & is_better, K_star, 0.0)
        cur_K_to_other = jnp.where((p > 0) & (~is_better), K_p_star, 0.0)
        s_other = s_other + old_K_to_other + jnp.sum(K_p_rest, axis=-1) + cur_K_to_other

        old_ph = jnp.exp(1j * family * best_shift) if family else 1.0
        cur_ph = jnp.exp(1j * family * shift) if family else 1.0
        W_other = W_other.at[rows, best_j].add(old_star_u * old_ph)
        W_other = W_other + u_p_rest * cur_ph
        W_other = W_other.at[rows, j_p].add(cur_star_u_to_other * cur_ph)
        K_other = K_other.at[rows, best_j].add(old_K_to_other * old_ph)
        K_other = K_other + K_p_rest * cur_ph
        K_other = K_other.at[rows, j_p].add(cur_K_to_other * cur_ph)

        u_star = jnp.where(is_better, u_p_star, u_star_scaled)
        K_star = jnp.where(is_better, K_p_star, K_star)
        best_j = jax.lax.stop_gradient(jnp.where(is_better, j_p, best_j))
        best_shift = jax.lax.stop_gradient(jnp.where(is_better, shift, best_shift))
        return (
            K_other,
            s_other,
            K_star,
            W_other,
            Z_other,
            u_star,
            s_new,
            best_j,
            best_shift,
        )

    init = (
        jnp.zeros((n_eval, n_src), dtype=dtype),
        jnp.zeros((n_eval,), dtype=jnp.float64),
        jnp.zeros((n_eval,), dtype=jnp.float64),
        jnp.zeros((n_eval, n_src), dtype=dtype),
        jnp.zeros((n_eval,), dtype=jnp.float64),
        jnp.zeros((n_eval,), dtype=jnp.float64),
        jnp.ones((n_eval,), dtype=jnp.float64),
        jnp.zeros((n_eval,), dtype=jnp.int32),
        jnp.zeros((n_eval,), dtype=jnp.float64),
    )
    (
        K_other,
        s_other,
        K_star,
        W_other,
        Z_other,
        u_star,
        _,
        best_j,
        best_shift,
    ) = fori_loop(0, nfp, body_dipole, init)
    if family:
        phase_z = jnp.exp(1j * family * src_zeta0)[jnp.newaxis, :]
        K_other = K_other * phase_z
        W_other = W_other * phase_z
    phi_star = Phi_src_arr[best_j]
    if family:
        phi_star = (
            phi_star
            * jnp.exp(1j * family * (src_zeta0[best_j] + best_shift))[:, jnp.newaxis]
        )

    W_other_phi = W_other @ Phi_src_arr
    inv_Z = 1.0 / (u_star + Z_other)[:, jnp.newaxis]
    phi_bar = (u_star[:, jnp.newaxis] * phi_star + W_other_phi) * inv_Z
    # Algebraically identical to phi_star - phi_bar without subtracting 1 - 1:
    diff_star = (Z_other[:, jnp.newaxis] * phi_star - W_other_phi) * inv_Z
    return (
        float(dipole_target) * phi_bar
        + K_star[:, jnp.newaxis] * diff_star
        + (K_other @ Phi_src_arr - s_other[:, jnp.newaxis] * phi_bar)
    )


def _check_wall_encloses_plasma(
    eval_data_p,
    source_data,
    source_grid_p,
    wall_source_data,
    wall_eval_data,
    source_grid_w,
    wall=None,
    desc_boundary=None,
):
    """Check the actual trial, including the continuous source interpolant.

    Eager calls raise on bad geometry. Under JAX transformations return a
    runtime predicate instead. Only the discrete decision is detached from
    differentiation, never the geometry used in the boundary integral.
    """

    def coordinates(data):
        return tuple(data[key] for key in ("R", "phi", "Z"))

    coords = (
        coordinates(source_data),
        coordinates(eval_data_p),
        coordinates(wall_source_data),
        coordinates(wall_eval_data),
        desc_boundary,
    )

    def surface(xyz, grid):
        r, _, z = xyz
        return Surface.from_grid(
            grid.meshgrid_reshape(r, "rtz")[0],
            grid.meshgrid_reshape(z, "rtz")[0],
            grid.NFP,
        )

    def validate(values):
        src, ev, wsrc, wev, boundary = values
        for xyz in (src, ev, wsrc, wev):
            if not all(np.isfinite(x).all() for x in xyz):
                raise ValueError("Plasma and wall coordinates must all be finite.")
        shell = (
            surface(wsrc, source_grid_w) if wall is None else Surface.from_wall(wall)
        )
        for (r, phi, z), label in ((src, "source"), (ev, "eval")):
            shell.check_points(np.column_stack((r, z)), phi, f"plasma {label} boundary")
        check_nested(
            surface(src, source_grid_p), shell, source_grid_p.NFP, "plasma boundary"
        )
        if boundary is not None:
            r, z, nfp, joint_nfp = boundary
            check_nested(
                Surface.from_grid(r, z, int(nfp)),
                shell,
                int(joint_nfp),
                "DESC plasma boundary",
            )

    if not any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(coords)):
        validate(jax.tree.map(np.asarray, coords))
        return True

    def valid(values):
        try:
            validate(jax.tree.map(np.asarray, values))
        except ValueError:
            return np.bool_(False)
        return np.bool_(True)

    return jax.pure_callback(
        valid,
        jax.ShapeDtypeStruct((), bool),
        jax.lax.stop_gradient(coords),
        vmap_method="sequential",
    )


def _constant_mode_index(basis):
    """Index of the ``(m=0, n=0)`` constant mode in a ``DoubleFourierSeries``."""
    hits = np.flatnonzero((basis.modes[:, 1] == 0) & (basis.modes[:, 2] == 0))
    errorif(
        hits.size != 1,
        ValueError,
        f"expected one (m=0, n=0) mode in wall basis, found {hits.tolist()}",
    )
    return int(hits[0])


def phi_matrix_pest_walled(
    source_data,
    interpolator,
    source_transform,
    eval_transform,
    wall_source_data,
    wall_eval_data,
    wall_interpolator,
    wall_source_transform,
    wall_eval_transform,
    chunk_size=None,
    wall_chunk_size=None,
    _D_quad=False,
    family=0,
    wall=None,
    desc_boundary=None,
):
    """``(A_mn, phi_matrix)`` with ``-Phi_p = phi_matrix @ B_n`` inside a wall.

    Solves the two-surface annular Neumann BIE for ``Psi = -Phi`` with
    ``dPhi/dn_p = B_n`` on the plasma boundary and ``dPhi/dn_w = 0`` on the
    enclosing conducting wall::

        (D_pp - 1/2 I) Psi_p - D_pw Psi_w = S_pp B_n
        D_wp Psi_p - (D_ww + 1/2 I) Psi_w = S_wp B_n

    For ``family == 0`` the continuous operator has a 1-D right nullspace
    ``(Psi_p, Psi_w) = (1, 1)`` (additive potential gauge) and a 1-D left
    nullspace ``(0, mu_w)`` (zero-net-flux compatibility). To enforce the
    explicit zero-mean wall gauge ``c_{w,(0,0)} = 0`` identically on square,
    tall, and wide collocation grids, the wall constant mode ``c_{w,(0,0)}`` is
    eliminated from the unknowns and its column is replaced by a Fredholm
    cokernel slack ``alpha * [0_p; 1_w]`` in the wall equation. The slack
    ``alpha`` absorbs the 1-D wall compatibility residual (``O(h^p)`` for
    zero-net-flux ``B_n``; exact for incompatible columns of ``S``) without
    perturbing the plasma equation, keeping the linear system well-conditioned.
    On even evaluation grids where ``DoubleFourierSeries`` has unresolved
    Nyquist sine modes (``N_eq < N_var``), ``_lstsq_qr`` computes the
    minimum-2-norm spectral solution (matching no-wall ``phi_matrix_pest``)
    while the cokernel slack prevents the near-left-nullspace from amplifying
    unresolved modes.
    """
    eval_grid_p = interpolator.eval_grid
    source_grid_p = interpolator.source_grid
    eval_grid_w = wall_interpolator.eval_grid
    source_grid_w = wall_interpolator.source_grid

    basis_p = source_transform.basis
    basis_w = wall_source_transform.basis
    errorif(
        eval_transform.basis is not basis_p,
        ValueError,
        "eval_transform.basis must match source_transform.basis.",
    )
    errorif(
        wall_eval_transform.basis is not basis_w,
        ValueError,
        "wall_eval_transform.basis must match wall_source_transform.basis.",
    )
    errorif(
        eval_grid_p.NFP != eval_grid_w.NFP,
        ValueError,
        f"plasma and wall evaluation grids must share NFP; got "
        f"{eval_grid_p.NFP} and {eval_grid_w.NFP}.",
    )

    eval_data_p = potential_data_pest(source_data, source_grid_p, eval_grid_p)
    enclosed = _check_wall_encloses_plasma(
        eval_data_p,
        source_data,
        source_grid_p,
        wall_source_data,
        wall_eval_data,
        source_grid_w,
        wall=wall,
        desc_boundary=desc_boundary,
    )

    def solve():
        """Assemble and solve the coupled plasma and wall equations."""
        Phi_src_p = source_transform.matrices["direct1"][0][0][0]
        Phi_eval_p = eval_transform.matrices["direct1"][0][0][0]
        pinv_eval_p = eval_transform.matrices["pinv"]
        Phi_src_w = wall_source_transform.matrices["direct1"][0][0][0]
        Phi_eval_w = wall_eval_transform.matrices["direct1"][0][0][0]

        if family:
            phase_p = jnp.exp(1j * family * jnp.asarray(eval_grid_p.nodes[:, 2]))
            Phi_eval_p = phase_p[:, None] * Phi_eval_p
            pinv_eval_p = pinv_eval_p * jnp.conj(phase_p)[None, :]
            phase_w = jnp.exp(1j * family * jnp.asarray(eval_grid_w.nodes[:, 2]))
            Phi_eval_w = phase_w[:, None] * Phi_eval_w

        # Let the singular integral select its geometry keys. Each diagonal
        # block includes +1/2, so the plasma needs one jump subtracted below.
        D_pp_plus_half = _D_plus_half(
            {**eval_data_p, "Phi(x)": Phi_eval_p},
            {**source_data, "Phi": Phi_src_p},
            interpolator,
            basis_p,
            chunk_size,
            _D_quad=_D_quad,
            family=family,
        )
        D_ww_plus_half = _D_plus_half(
            {**wall_eval_data, "Phi(x)": Phi_eval_w},
            {**wall_source_data, "Phi": Phi_src_w},
            wall_interpolator,
            basis_w,
            wall_chunk_size,
            _D_quad=_D_quad,
            family=family,
        )

        # Off-diagonal smooth cross-surface double layers: -D_pw (-1) and D_wp (0).
        D_pw = _cross_surface_matrix(
            eval_data_p,
            wall_source_data,
            source_grid_w,
            Phi_src_w,
            dipole_target=-1.0,
            family=family,
        )
        D_wp = _cross_surface_matrix(
            wall_eval_data,
            source_data,
            source_grid_p,
            Phi_src_p,
            dipole_target=0.0,
            family=family,
        )

        # RHS single layers: S_pp (singular) and S_wp (smooth)
        S_pp = _compute_single_layer_matrix(
            eval_data_p,
            {**source_data, "B0*n": Phi_src_p},
            interpolator,
            chunk_size,
            ndim=basis_p.num_modes,
            family=family,
        )
        S_wp = _cross_surface_matrix(
            wall_eval_data,
            source_data,
            source_grid_p,
            Phi_src_p,
            family=family,
        )

        M = jnp.block([[D_pp_plus_half - Phi_eval_p, -D_pw], [D_wp, -D_ww_plus_half]])
        if family == 0:
            m0_idx = _constant_mode_index(basis_w)
            col_w0 = basis_p.num_modes + m0_idx
            slack_col = jnp.concatenate(
                [
                    jnp.zeros(eval_grid_p.num_nodes, dtype=M.dtype),
                    jnp.ones(eval_grid_w.num_nodes, dtype=M.dtype),
                ]
            )
            M = M.at[:, col_w0].set(slack_col)
        RHS = jnp.concatenate([S_pp, S_wp], axis=0)
        if M.shape[0] == M.shape[1]:
            sol = jnp.linalg.solve(M, RHS)
        else:
            sol = _lstsq_qr(M, RHS)

        A_mn = sol[: basis_p.num_modes, :] @ pinv_eval_p
        return A_mn, Phi_eval_p @ A_mn

    if enclosed is True:
        return solve()

    def invalid():
        dtype = jnp.complex128 if family else jnp.float64
        n = eval_grid_p.num_nodes
        return (
            jnp.full((basis_p.num_modes, n), jnp.nan, dtype),
            jnp.full((n, n), jnp.nan, dtype),
        )

    return jax.lax.cond(enclosed, solve, invalid)
