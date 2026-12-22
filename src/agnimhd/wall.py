"""Closed toroidal conducting wall surface for free-boundary ideal-MHD solves.

A :class:`FourierWall` represents a smooth closed toroidal surface ``(R(u, phi),
Z(u, phi))`` in cylindrical coordinates by its double-Fourier harmonics, always
oriented with outward normal ``n dS``, for use as the enclosing conducting shell
in the two-surface annular vacuum boundary-integral solve.
"""

import math
from dataclasses import dataclass, field

import numpy as np

from ._enclosure import Surface, exclude_zero
from .backend import check_posint, errorif

__all__ = ["FourierWall"]


def _mode_indices(values, name):
    """Normalize scalar integer-valued harmonics without silently losing a mode."""
    modes = []
    for value in values:
        v = np.asarray(value)
        errorif(
            v.ndim != 0
            or v.dtype.kind not in "iuf"
            or (v.dtype.kind == "f" and (not np.isfinite(v) or v != np.trunc(v))),
            ValueError,
            f"FourierWall {name} modes must be finite integers, got {value!r}.",
        )
        modes.append(int(v))
    return tuple(modes)


def _normal_components(R, R_t, Z_t, R_p, Z_p):
    """Cross (R_t, 0, Z_t) with (R_p, R, Z_p) in the right-handed RPZ frame."""
    return -R * Z_t, Z_t * R_p - R_t * Z_p, R * R_t


@dataclass(frozen=True)
class FourierWall:
    """Closed toroidal conducting wall in cylindrical Fourier harmonics.

    Parametrized on ``(theta, phi) in [0, 2 pi)^2`` as

        R(theta, phi) = sum_k [ R_cos[k] cos(m[k]*theta - n[k]*phi)
                              + R_sin[k] sin(m[k]*theta - n[k]*phi) ]
        Z(theta, phi) = sum_k [ Z_sin[k] sin(m[k]*theta - n[k]*phi)
                              + Z_cos[k] cos(m[k]*theta - n[k]*phi) ]

    Both ``m[k]`` and ``n[k]`` must be integers; ``n[k]`` are full-torus
    toroidal mode numbers (``0`` for axisymmetric walls, or multiples of
    ``NFP`` for ``NFP``-period stellarator walls). Both clockwise (DESC) and
    counter-clockwise (VMEC) poloidal orientations are accepted;
    :meth:`geometry` orients the normal vector outward from the enclosed torus.

    Optional quadrature overrides (``n_theta``, ``n_zeta``, ``n_theta_src``,
    ``n_zeta_src``, ``st``, ``sz``, ``q``) default to ``None`` (chosen
    automatically from the wall geometry); ``st``, ``sz``, and ``q`` must be
    passed together or all left ``None``.
    """

    m: tuple
    n: tuple
    R_cos: tuple
    Z_sin: tuple
    R_sin: tuple = None
    Z_cos: tuple = None
    n_theta: int = None
    n_zeta: int = None
    n_theta_src: int = None
    n_zeta_src: int = None
    st: int = None
    sz: int = None
    q: int = None
    _outward_sign: float = field(init=False, repr=False)

    def __post_init__(self):
        m = _mode_indices(self.m, "m")
        n = _mode_indices(self.n, "n")
        R_cos = tuple(float(v) for v in self.R_cos)
        Z_sin = tuple(float(v) for v in self.Z_sin)
        R_sin = None if self.R_sin is None else tuple(float(v) for v in self.R_sin)
        Z_cos = None if self.Z_cos is None else tuple(float(v) for v in self.Z_cos)

        k = len(m)
        errorif(not k, ValueError, "FourierWall requires at least one mode.")
        errorif(
            not (len(n) == len(R_cos) == len(Z_sin) == k),
            ValueError,
            f"m, n, R_cos, Z_sin must have the same length; got {k}, {len(n)}, "
            f"{len(R_cos)}, {len(Z_sin)}.",
        )
        for name, values in (("R_sin", R_sin), ("Z_cos", Z_cos)):
            errorif(
                values is not None and len(values) != k,
                ValueError,
                f"{name} length {0 if values is None else len(values)} "
                f"does not match mode count {k}.",
            )
        for values in (R_cos, Z_sin, R_sin, Z_cos):
            errorif(
                values is not None and not np.all(np.isfinite(values)),
                ValueError,
                "FourierWall coefficients must all be finite.",
            )
        for name in ("n_theta", "n_zeta", "n_theta_src", "n_zeta_src", "st", "sz", "q"):
            val = getattr(self, name)
            if val is not None:
                object.__setattr__(self, name, check_posint(val, name, False))
        support_given = [k for k in ("st", "sz", "q") if getattr(self, k) is not None]
        errorif(
            0 < len(support_given) < 3,
            ValueError,
            "wall interpolator support needs all three of st, sz, q or none; "
            f"got only {', '.join(support_given)}.",
        )

        object.__setattr__(self, "m", m)
        object.__setattr__(self, "n", n)
        object.__setattr__(self, "R_cos", R_cos)
        object.__setattr__(self, "Z_sin", Z_sin)
        object.__setattr__(self, "R_sin", R_sin)
        object.__setattr__(self, "Z_cos", Z_cos)
        object.__setattr__(self, "_outward_sign", self._validate_geometry())

    def _validate_geometry(self):
        """Check the wall and infer the outward normal sign from signed volume."""
        m_max = max(map(abs, self.m))
        n_max = max(map(abs, self.n))
        n_t = max(64, 8 * (m_max + 1))
        n_p = 1 if n_max == 0 else max(32, 8 * (n_max + 1))
        th = np.linspace(0.0, 2.0 * np.pi, n_t, endpoint=False)
        ph = np.linspace(0.0, 2.0 * np.pi, n_p, endpoint=False)
        T, P = np.meshgrid(th, ph, indexing="ij")
        R, _, R_t, Z_t, R_p, Z_p = self._eval_raw(T.ravel(), P.ravel())

        # A continuous radius with a positive sample stays positive if
        # (R, 0) never reaches the origin.
        radius_error = "FourierWall reaches R <= 0 or is too close to the axis."
        errorif(np.min(R) <= 0, ValueError, radius_error)
        period = math.gcd(*self.n) or 1
        surface = Surface.from_wall(self)
        exclude_zero(
            surface.modes,
            surface.coefficients * [1, 0],
            np.array([np.pi, np.pi / period]),
            surface.tol,
            radius_error,
        )

        nr, nphi, nz = _normal_components(R, R_t, Z_t, R_p, Z_p)
        n_norm = np.sqrt(nr**2 + nphi**2 + nz**2)
        errorif(
            float(np.min(n_norm)) <= 1e-12 * float(np.max(n_norm)),
            ValueError,
            "FourierWall has a vanishing surface Jacobian (degenerate surface).",
        )
        dvol = np.mean(0.5 * R**2 * (-Z_t)) * (2.0 * np.pi) ** 2
        errorif(
            abs(float(dvol)) < 1e-15,
            ValueError,
            "FourierWall has zero enclosed volume (degenerate surface).",
        )

        self._check_simple_sections()
        return 1.0 if dvol > 0.0 else -1.0

    @property
    def is_axisymmetric(self):
        """bool : True when all toroidal mode numbers are zero."""
        return all(v == 0 for v in self.n)

    @property
    def stellsym(self):
        """bool : True when ``R_sin`` and ``Z_cos`` are absent or identically zero."""
        return (self.R_sin is None or all(v == 0.0 for v in self.R_sin)) and (
            self.Z_cos is None or all(v == 0.0 for v in self.Z_cos)
        )

    def check_nfp(self, nfp):
        """Check that the wall repeats over one field period.

        Parameters
        ----------
        nfp : int
            Number of field periods.

        Raises
        ------
        ValueError
            If a toroidal mode number is not a multiple of ``nfp``.
        """
        nfp = int(nfp)
        bad = [v for v in self.n if v % nfp != 0]
        errorif(
            bool(bad),
            ValueError,
            f"FourierWall toroidal modes {bad} are not multiples of NFP = {nfp}.",
        )

    def check_encloses(self, R, phi, Z, label="plasma boundary"):
        """Check points against the wall at their toroidal angles.

        Parameters
        ----------
        R, phi, Z : array_like
            Equal-length cylindrical coordinates in metres and radians.
        label : str
            Name of the point set in error messages.

        Raises
        ------
        ValueError
            If coordinates are invalid or a point is not strictly inside.
        """
        r, angles, z = (np.asarray(v, dtype=np.float64).ravel() for v in (R, phi, Z))
        errorif(
            not (r.size == angles.size == z.size and r.size > 0),
            ValueError,
            f"{label} arrays R, phi, Z must be non-empty and have matching sizes.",
        )
        Surface.from_wall(self).check_points(np.column_stack((r, z)), angles, label)

    def _check_simple_sections(self):
        """Exclude zeros of the normalized chord between every pair of angles.

        For X = (R, Z) at fixed phi, every unordered pair is u +/- v with
        0 < v <= pi/2. Divide X(u+v) - X(u-v) by 2 sin(v) to remove the
        coincident-angle diagonal. At v = 0 this extends to the poloidal
        tangent, so excluding zeros also rules out cusps and pinched sections.
        """
        frequencies, cos_coeff, sin_coeff = [], [], []
        for i, (m, n) in enumerate(zip(self.m, self.n)):
            rs = self.R_sin[i] if self.R_sin is not None else 0.0
            zc = self.Z_cos[i] if self.Z_cos is not None else 0.0
            sign = 1 if m > 0 else -1
            for k in range(1 - abs(m), abs(m), 2):
                frequencies.append((m, k, -n))
                cos_coeff.append((sign * rs, sign * self.Z_sin[i]))
                sin_coeff.append((-sign * self.R_cos[i], -sign * zc))

        period = math.gcd(*self.n) or 1
        coeff = np.asarray(cos_coeff) - 1j * np.asarray(sin_coeff)
        exclude_zero(
            np.asarray(frequencies, dtype=float),
            coeff,
            np.array([np.pi, np.pi / 4, np.pi / period]),
            1e-12 * np.abs(coeff).sum(axis=0),
            "FourierWall cross-section self-intersects or is too close "
            "to self-contact to resolve.",
        )

    def _eval_raw(self, theta, phi):
        """Evaluate ``(R, Z, R_t, Z_t, R_p, Z_p)`` at 1-D arrays ``(theta, phi)``."""
        theta = np.asarray(theta, dtype=np.float64)
        phi = np.asarray(phi, dtype=np.float64)
        m = np.asarray(self.m, dtype=np.float64)[:, None]
        n = np.asarray(self.n, dtype=np.float64)[:, None]
        ang = m * theta[None, :] - n * phi[None, :]
        c, s = np.cos(ang), np.sin(ang)

        rc = np.asarray(self.R_cos, dtype=np.float64)[:, None]
        zs = np.asarray(self.Z_sin, dtype=np.float64)[:, None]
        R = np.sum(rc * c, axis=0)
        Z = np.sum(zs * s, axis=0)
        R_t = np.sum((-m * rc) * s, axis=0)
        Z_t = np.sum((m * zs) * c, axis=0)
        R_p = np.sum((n * rc) * s, axis=0)
        Z_p = np.sum((-n * zs) * c, axis=0)

        if self.R_sin is not None:
            rs = np.asarray(self.R_sin, dtype=np.float64)[:, None]
            R = R + np.sum(rs * s, axis=0)
            R_t = R_t + np.sum((m * rs) * c, axis=0)
            R_p = R_p + np.sum((-n * rs) * c, axis=0)
        if self.Z_cos is not None:
            zc = np.asarray(self.Z_cos, dtype=np.float64)[:, None]
            Z = Z + np.sum(zc * c, axis=0)
            Z_t = Z_t + np.sum((-m * zc) * s, axis=0)
            Z_p = Z_p + np.sum((n * zc) * s, axis=0)

        return R, Z, R_t, Z_t, R_p, Z_p

    def geometry(self, theta, zeta):
        """Evaluate the wall geometry dict expected by AGNI's vacuum integrals.

        Parameters
        ----------
        theta, zeta : array_like, shape (n_nodes,)
            Poloidal and toroidal angles on the wall grid (``phi == zeta``).

        Returns
        -------
        dict
            Keys ``R``, ``Z``, ``phi``, ``theta``, ``zeta``, ``omega``,
            ``e_theta_PEST x e_phi|r,v`` (outward normal times area Jacobian,
            in cylindrical RPZ components), and ``|e_theta_PEST x e_phi|r,v|``.
        """
        theta = np.asarray(theta, dtype=np.float64)
        zeta = np.asarray(zeta, dtype=np.float64)
        R, Z, R_t, Z_t, R_p, Z_p = self._eval_raw(theta, zeta)
        normal = _normal_components(R, R_t, Z_t, R_p, Z_p)
        n_vec = self._outward_sign * np.column_stack(normal)
        n_norm = np.linalg.norm(n_vec, axis=-1)
        return {
            "R": R,
            "Z": Z,
            "phi": zeta,
            "theta": theta,
            "zeta": zeta,
            "omega": np.zeros_like(zeta),
            "e_theta_PEST x e_phi|r,v": n_vec,
            "|e_theta_PEST x e_phi|r,v|": n_norm,
        }

    def aspect_ratio_params(self, n_theta=64, n_zeta=16, nfp=1):
        """Estimate the aspect ratio for the singular quadrature.

        Parameters
        ----------
        n_theta, n_zeta : int
            Numbers of poloidal and toroidal samples per field period.
        nfp : int
            Number of field periods.

        Returns
        -------
        float
            Area-weighted mean of ``|e_phi| / |e_theta|``.
        """
        th = np.linspace(0.0, 2.0 * np.pi, n_theta, endpoint=False)
        ze = np.linspace(0.0, 2.0 * np.pi / nfp, n_zeta, endpoint=False)
        T, Z = np.meshgrid(th, ze, indexing="ij")
        R, _, R_t, Z_t, R_p, Z_p = self._eval_raw(T.ravel(), Z.ravel())
        e_t = np.sqrt(R_t**2 + Z_t**2)
        e_p = np.sqrt(R_p**2 + R**2 + Z_p**2)
        nr, nphi, nz = _normal_components(R, R_t, Z_t, R_p, Z_p)
        dA = np.sqrt(nr**2 + nphi**2 + nz**2)
        return float(np.sum(dA * (e_p / np.maximum(e_t, 1e-30))) / np.sum(dA))

    @classmethod
    def circular_torus(
        cls,
        R0,
        a_wall,
        *,
        n_theta=None,
        n_zeta=None,
        n_theta_src=None,
        n_zeta_src=None,
        st=None,
        sz=None,
        q=None,
    ):
        """Build an axisymmetric torus with circular cross-section.

        Parameters
        ----------
        R0, a_wall : float
            Major and minor radii in metres, with 0 < a_wall < R0.
        n_theta, n_zeta, n_theta_src, n_zeta_src, st, sz, q : int, optional
            Quadrature overrides forwarded to :class:`FourierWall`.

        Returns
        -------
        FourierWall
            Wall centred on the midplane.
        """
        errorif(
            not (a_wall > 0.0 and R0 > a_wall),
            ValueError,
            f"circular_torus needs 0 < a_wall < R0; got R0={R0}, a_wall={a_wall}.",
        )
        return cls(
            m=(0, 1),
            n=(0, 0),
            R_cos=(float(R0), float(a_wall)),
            Z_sin=(0.0, -float(a_wall)),
            n_theta=n_theta,
            n_zeta=n_zeta,
            n_theta_src=n_theta_src,
            n_zeta_src=n_zeta_src,
            st=st,
            sz=sz,
            q=q,
        )
