"""Containment of periodic Fourier surfaces in cylindrical coordinates."""

import numpy as np

from .backend import errorif


class Surface:
    """Real part of a finite Fourier series for (R, Z) in (theta, phi)."""

    def __init__(self, modes, coefficients):
        """Store harmonics, curvature bounds, and the zero-exclusion tolerance."""
        self.modes = modes
        self.coefficients = coefficients
        amplitude = np.linalg.norm(coefficients, axis=1)
        # Upper bounds on the norms of the pure second derivatives.
        self.curvature = amplitude @ (modes**2)
        self.tol = 1e-12 * max(1.0, amplitude[np.any(modes != 0, axis=1)].sum())

    @classmethod
    def from_wall(cls, wall):
        """Build a Fourier ``Surface`` from a :class:`~agnimhd.FourierWall`."""
        modes = np.column_stack((wall.m, -np.asarray(wall.n, float)))
        r = np.asarray(wall.R_cos) - 1j * np.asarray(wall.R_sin or 0.0)
        z = np.asarray(wall.Z_cos or 0.0) - 1j * np.asarray(wall.Z_sin)
        return cls(modes, np.column_stack((r, z)))

    @classmethod
    def from_grid(cls, r, z, nfp):
        """Interpolate a uniform grid, splitting each Nyquist cosine equally."""
        samples = np.stack((r, z), axis=-1)
        errorif(
            not np.isfinite(samples).all(),
            ValueError,
            "Surface coordinates must all be finite.",
        )
        c = np.fft.fft2(samples, axes=(0, 1), norm="forward")
        modes = []
        for axis, size in enumerate(samples.shape[:2]):
            k = np.fft.fftfreq(size, 1 / size)
            if size % 2 == 0:
                c = np.swapaxes(c, 0, axis)
                c[size // 2] *= 0.5
                c = np.concatenate((c, c[[size // 2]]), axis=0)
                c = np.swapaxes(c, 0, axis)
                k = np.append(k, size // 2)
            modes.append(k)
        m, n = np.meshgrid(modes[0], modes[1] * nfp, indexing="ij")
        return cls(np.column_stack((m.ravel(), n.ravel())), c.reshape(-1, 2))

    def evaluate(self, angles):
        """Evaluate positions in bounded batches."""
        coef = self.coefficients
        batch = max(1, 262144 // len(coef))
        out = np.empty((len(angles), coef.shape[1]))
        for start in range(0, len(angles), batch):
            sl = slice(start, start + batch)
            phase = angles[sl] @ self.modes.T
            out[sl] = (np.exp(1j * phase) @ coef).real
        return out

    def check_points(self, points, phi, label):
        """Sum winding angles only for chords whose error cannot reach a point."""
        if not (np.isfinite(points).all() and np.isfinite(phi).all()):
            raise ValueError(f"{label} coordinates must all be finite.")
        # The error of a chord of width h is bounded by max |X''| h^2 / 8.
        # Refine only ambiguous point/arc pairs, including across the seam.
        for start in range(0, len(points), 512):
            pts = points[start : start + 512]
            ph = phi[start : start + 512]
            count = 32
            h = 2 * np.pi / count
            idx = np.repeat(np.arange(len(pts)), count)
            t = np.tile(h * np.arange(count), len(pts))
            xy = self._at(t, ph[idx])
            a = xy - pts[idx]
            b = np.roll(a.reshape(-1, count, 2), -1, axis=1).reshape(-1, 2)
            angle = np.zeros(len(pts))
            while True:
                ab = b - a
                f = -_dot(a, ab) / np.maximum(_dot(ab, ab), 1e-300)
                nearest = a + np.clip(f, 0, 1)[:, None] * ab
                gap = np.linalg.norm(nearest, axis=1)
                err = self.curvature[0] * h**2 / 8
                safe = gap > err + self.tol
                cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
                delta = np.arctan2(cross, _dot(a, b))
                angle += np.bincount(idx[safe], delta[safe], minlength=len(pts))
                if safe.all():
                    break
                if err <= self.tol or len(idx) > 131072:
                    raise ValueError(f"Wall does not strictly enclose {label}.")
                h *= 0.5
                idx, t = idx[~safe], t[~safe]
                mid = self._at(t + h, ph[idx]) - pts[idx]
                a, b = np.vstack((a[~safe], mid)), np.vstack((mid, b[~safe]))
                idx, t = np.tile(idx, 2), np.concatenate((t, t + h))
            if not np.all(np.abs(np.abs(angle) - 2 * np.pi) < 0.1):
                raise ValueError(f"Wall does not strictly enclose {label}.")

    def _at(self, t, phi):
        """Evaluate at deduplicated ``(theta, phi)`` pairs."""
        # Many pairs share a node, particularly for an axisymmetric surface.
        if self.curvature[1] == 0:
            phi = np.zeros_like(t)
        angles, inv = np.unique(np.column_stack((t, phi)), axis=0, return_inverse=True)
        return self.evaluate(angles)[inv.ravel()]


def _dot(x, y):
    """Row-wise 2-D dot product."""
    return np.einsum("ij,ij->i", x, y)


def check_nested(plasma, wall, nfp, label):
    """Prove separation over all (plasma theta, wall theta, common phi).

    A connected plasma stays inside a simple shell if one point lies inside
    and the difference of their (R, Z) coordinates never vanishes. Enclose
    that difference on each angular box by its linearization plus a ball.
    """
    wall.check_points(plasma.evaluate(np.zeros((1, 2))), np.zeros(1), label)
    # The plasma and wall angles vary independently at the same phi.
    pm = np.insert(plasma.modes, 1, 0, axis=1)
    wm = np.insert(wall.modes, 0, 0, axis=1)
    exclude_zero(
        np.vstack((pm, wm)),
        np.vstack((plasma.coefficients, -wall.coefficients)),
        np.array([np.pi, np.pi, np.pi / nfp]),
        max(plasma.tol, wall.tol),
        f"Wall does not strictly enclose {label} (contact or unresolved clearance).",
    )


def exclude_zero(modes, coefficients, half, tol, message):
    """Reject any zero of a 2-vector Fourier series on the box [0, 2*half].

    Each box encloses the series by a linearization at its center and a
    second-order remainder. Discard a box only if some projection excludes
    zero. Bisect the direction with the largest weighted curvature first.
    """
    amp = np.abs(coefficients)
    # Account for small FFT tails in the error bound rather than evaluating
    # hundreds of roundoff-sized harmonics on every box.
    tail = amp.sum(axis=1) <= np.min(tol) / len(modes)
    tol = tol + amp[tail].sum(axis=0)
    modes, amp = modes[~tail], amp[~tail]
    a, b = coefficients[~tail].real, -coefficients[~tail].imag
    if not len(modes):
        raise ValueError(message)
    curvature = amp.sum(axis=1) @ (modes**2)
    stack = [(half[None, :], half, 0)]
    batch = min(1024, max(1, 131072 // len(modes)))
    while stack:
        centers, half, depth = stack.pop()
        phase = centers @ modes.T
        c, s = np.cos(phase), np.sin(phase)
        value = c @ a + s @ b
        gradient = np.stack([(c * f) @ b - (s * f) @ a for f in modes.T], axis=1)
        # For each harmonic, |delta phase| <= |modes| @ half and the
        # scalar Taylor remainder is at most amplitude * delta phase^2 / 2.
        remainder = 0.5 * (np.abs(modes) @ half) ** 2 @ amp + tol
        radius = (np.abs(gradient) * half[None, :, None]).sum(axis=1)
        possible = ~np.any(np.abs(value) > radius + remainder, axis=1)
        # Near tangency both coordinate intervals overlap. Project onto
        # the normal to the first tangent to expose the quadratic gap.
        normal = np.column_stack((-gradient[:, 0, 1], gradient[:, 0, 0]))
        projected = np.abs(np.einsum("ijk,ik->ij", gradient, normal)) @ half
        possible &= ~(
            np.abs(_dot(value, normal)) > projected + np.abs(normal) @ remainder
        )
        if not np.any(possible):
            continue
        if depth >= 135 or np.any(np.all(np.abs(value) <= tol, axis=1)):
            raise ValueError(message)
        centers = centers[possible]
        k = np.argmax(curvature * half**2)
        half = half.copy()
        half[k] *= 0.5
        offset = np.zeros_like(half)
        offset[k] = half[k]
        children = np.vstack((centers - offset, centers + offset))
        for start in range(0, len(children), batch):
            stack.append((children[start : start + batch], half, depth + 1))
