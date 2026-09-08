"""
Fourier-space kernels, to be applied to :class:`jaxpower.ComplexMeshField` with ``mesh.apply(kernel)``.

All kernels take the mesh coordinates in *circular* units, :math:`w_{i} = k_{i} c_{i} \\in [-\\pi, \\pi)`
with :math:`c_{i}` the cell size, such that finite-difference variants are naturally expressed;
the cell size is passed to the kernel factory to restore physical units.
"""

import numpy as np
from jax import numpy as jnp


def _fill(value, ndim):
    """Broadcast a scalar to ``ndim`` components, keeping Python scalars weakly typed."""
    if np.ndim(value) == 0:
        return [value] * ndim
    return value


def _select_axis(kvec, axis):
    """
    The coordinate along ``axis``, which may be a *traced* index.

    Python indexing of the coordinate list is out of reach inside a :func:`jax.lax.scan` over the
    axes; masking each one instead keeps the sparse coordinates sparse, and XLA folds the sum into
    whatever kernel it feeds --- no mesh-sized array of coordinates is ever laid out.
    """
    if not isinstance(axis, (int, np.integer)):
        return sum(jnp.where(axis == iaxis, 1., 0.) * w for iaxis, w in enumerate(kvec))
    return kvec[axis]


def _gradient_eigenvalue(w, order: int | None=None, cellsize: float=1., zero_nyquist: bool=True):
    r"""Eigenvalue of the gradient operator along one axis, :math:`\simeq i k`; ``w`` is in circular units."""
    if order is None:
        ki = jnp.where(jnp.abs(jnp.abs(w) - np.pi) < 1e-9, 0., w) if zero_nyquist else w
    elif order == 2:
        ki = jnp.sin(w)
    elif order == 4:
        ki = (8. * jnp.sin(w) - jnp.sin(2. * w)) / 6.
    else:
        raise ValueError('only orders None (spectral), 2 and 4 are supported, got {}'.format(order))
    return 1j * ki / cellsize


def _laplace_eigenvalue_inverse(kvec, order: int | None=None, cellsize: float=1.):
    r"""Inverse of the Laplace eigenvalue, :math:`\simeq -1 / k^{2}`, zero at :math:`k = 0`."""
    kk = _laplace_eigenvalue(kvec, order=order, cellsize=cellsize)
    mask = kk == 0.
    return jnp.where(mask, 0., 1. / jnp.where(mask, 1., kk))


def gradient(axis: int, order: int | None=None, cellsize: float=1., zero_nyquist: bool=True):
    r"""
    Return the gradient kernel :math:`i k_{\mathrm{axis}}` along ``axis``.

    Parameters
    ----------
    axis : int, jax.Array
        Axis along which to take the gradient. May be a traced index, so that a loop over the axes
        can be a :func:`jax.lax.scan`, see :func:`_select_axis`.
    order : int, default=None
        If ``None``, spectral (exact) derivative, :math:`i k`.
        If 2 (4), second (fourth) order central finite differences.
    cellsize : float, array, default=1.
        Cell size, to return the gradient in physical units.
    zero_nyquist : bool, default=True
        Whether to zero the spectral kernel at the Nyquist frequency.
        The Nyquist mode of a real field is self-conjugate, hence its (purely imaginary)
        derivative is not representable on the mesh: keeping it produces aliased artifacts.
        Finite-difference kernels vanish there anyway.

    Returns
    -------
    fn : callable
        Kernel to be applied to a mesh: ``mesh.apply(fn)``.
    """
    def fn(value, kvec):
        cell = jnp.asarray(_fill(cellsize, len(kvec)))[axis]
        return value * _gradient_eigenvalue(_select_axis(kvec, axis), order=order, cellsize=cell, zero_nyquist=zero_nyquist)

    fn.kind = 'circular'
    return fn


def hessian(axis1: int, axis2: int, order: int | None=None, cellsize: float=1.):
    r"""
    Return the second derivative kernel :math:`-k_{\mathrm{axis1}} k_{\mathrm{axis2}}`.

    Contrary to :func:`gradient`, this kernel is real, hence representable at the Nyquist
    frequency, where it is *not* zeroed. See :func:`gradient` for parameters; the axes may be
    traced indices there too.
    """
    def fn(value, kvec):
        cell = jnp.asarray(_fill(cellsize, len(kvec)))
        kernel = -1.
        for axis in [axis1, axis2]:
            w = _select_axis(kvec, axis)
            if order is None:
                ki = w
            elif order == 2:
                ki = jnp.sin(w)
            elif order == 4:
                ki = (8. * jnp.sin(w) - jnp.sin(2. * w)) / 6.
            else:
                raise ValueError('only orders None (spectral), 2 and 4 are supported, got {}'.format(order))
            kernel = kernel * ki / cell[axis]
        return value * kernel

    fn.kind = 'circular'
    return fn


def laplace(order: int | None=None, cellsize: float=1.):
    r"""
    Return the Laplace kernel :math:`-k^{2}`, see :func:`gradient` for parameters.
    """
    def fn(value, kvec):
        return value * _laplace_eigenvalue(kvec, order=order, cellsize=cellsize)

    fn.kind = 'circular'
    return fn


def invlaplace(order: int | None=None, cellsize: float=1.):
    r"""
    Return the inverse Laplace kernel :math:`-1 / k^{2}`, zero at :math:`k = 0`.

    Applied to a density contrast, this returns the (rescaled) gravitational potential
    :math:`\phi` such that :math:`\nabla^{2} \phi = \delta`. See :func:`gradient` for parameters.
    """
    def fn(value, kvec):
        return value * _laplace_eigenvalue_inverse(kvec, order=order, cellsize=cellsize)

    fn.kind = 'circular'
    return fn


def _laplace_eigenvalue(kvec, order: int | None=None, cellsize: float=1.):
    r"""Eigenvalue of the Laplace operator, :math:`\simeq -k^{2}`."""
    cell = _fill(cellsize, len(kvec))
    kk = 0.
    for axis, w in enumerate(kvec):
        if order is None:
            kk = kk - (w / cell[axis])**2
        elif order == 2:
            kk = kk + 2. * (jnp.cos(w) - 1.) / cell[axis]**2
        elif order == 4:
            kk = kk - (jnp.cos(2. * w) - 16. * jnp.cos(w) + 15.) / (6. * cell[axis]**2)
        else:
            raise ValueError('only orders None (spectral), 2 and 4 are supported, got {}'.format(order))
    return kk


def gaussian(radius: float=0., cellsize: float=1.):
    r"""
    Return the Gaussian smoothing kernel :math:`e^{-(k R)^{2} / 2}`, with :math:`R` the input ``radius``.
    """
    def fn(value, kvec):
        cell = _fill(cellsize, len(kvec))
        k2 = sum((w / cell[axis])**2 for axis, w in enumerate(kvec))
        return value * jnp.exp(-0.5 * k2 * radius**2)

    fn.kind = 'circular'
    return fn


def transfer(k, values, cellsize: float=1.):
    r"""
    Return a kernel multiplying by a tabulated function of :math:`|k|`, linearly interpolated.

    This is how a calibrated correction is applied to a field --- most usefully :math:`C(k)`, the
    amplitude a particle mesh loses at finite force resolution. A coarse run keeps the *phases* of a
    converged one (the cross-correlation stays above 0.98 well past :math:`k = 0.5` at the
    resolutions of interest) and only loses power, so one function of :math:`|k|` puts the amplitude
    back, and what remains is the part that is genuinely uncorrelated.

    Beyond the tabulated range the end values are held, not extrapolated: a transfer function
    measured only where the reference is trustworthy should not be continued into the region where
    it is not.

    Parameters
    ----------
    k : array
        Wavenumbers at which ``values`` is tabulated, increasing.
    values : array
        The function to multiply by.
    cellsize : float, array, default=1.
        Cell size, since the kernel receives its coordinates in circular units.
    """
    k, values = jnp.asarray(k), jnp.asarray(values)

    def fn(value, kvec):
        cell = _fill(cellsize, len(kvec))
        knorm = jnp.sqrt(sum((w / cell[axis])**2 for axis, w in enumerate(kvec)))
        return value * jnp.interp(knorm, k, values, left=values[0], right=values[-1])

    fn.kind = 'circular'
    return fn


def tophat(kcut: float=np.inf, cellsize: float=1.):
    r"""
    Return the sharp-:math:`k` filter, :math:`1` for :math:`k < k_\mathrm{cut}`, :math:`0` beyond.
    """
    def fn(value, kvec):
        cell = _fill(cellsize, len(kvec))
        k2 = sum((w / cell[axis])**2 for axis, w in enumerate(kvec))
        return jnp.where(k2 <= kcut**2, value, 0.)

    fn.kind = 'circular'
    return fn
