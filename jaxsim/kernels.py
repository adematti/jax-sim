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


def _multiply(value, kernel):
    """Return ``value * kernel`` in the precision of ``value``."""
    # The cell size usually comes from jaxpower.MeshAttrs.cellsize, a float64 array with x64 enabled: a plain product
    # would promote a single-precision mesh to double, and every transform downstream would run in complex128
    kernel = jnp.asarray(kernel)
    real = jnp.real(jnp.zeros((), dtype=value.dtype)).dtype
    if jnp.iscomplexobj(kernel):
        return value * kernel.astype(jnp.promote_types(real, jnp.complex64))
    return value * kernel.astype(real)


def _select_axis(kvec, axis):
    """Return the coordinate along ``axis``, which may be a *traced* index (in a :func:`jax.lax.scan` over the axes)."""
    if not isinstance(axis, (int, np.integer)):
        # Masking each coordinate keeps them sparse: XLA folds the sum into the kernel it feeds
        return sum(jnp.where(axis == iaxis, 1., 0.) * kaxis for iaxis, kaxis in enumerate(kvec))
    return kvec[axis]


def _derivative_wavenumber(kaxis, order: int | None=None):
    """Return the effective wavenumber of the derivative along one axis, in circular units: ``kaxis`` itself, or its finite-difference version."""
    if order is None:
        return kaxis
    if order == 2:
        return jnp.sin(kaxis)
    if order == 4:
        return (8. * jnp.sin(kaxis) - jnp.sin(2. * kaxis)) / 6.
    raise ValueError('only orders None (spectral), 2 and 4 are supported, got {}'.format(order))


def _gradient_eigenvalue(kaxis, order: int | None=None, cellsize: float=1., zero_nyquist: bool=True):
    r"""Return the eigenvalue of the gradient operator along one axis, :math:`\simeq i k`; ``kaxis`` is in circular units."""
    if order is None and zero_nyquist:
        kaxis = jnp.where(jnp.abs(jnp.abs(kaxis) - np.pi) < 1e-9, 0., kaxis)
    return 1j * _derivative_wavenumber(kaxis, order=order) / cellsize


def _laplace_eigenvalue(kvec, order: int | None=None, cellsize: float=1.):
    r"""Return the eigenvalue of the Laplace operator, :math:`\simeq -k^{2}`."""
    cellsizes = _fill(cellsize, len(kvec))
    eigenvalue = 0.
    for axis, kaxis in enumerate(kvec):
        if order is None:
            eigenvalue = eigenvalue - (kaxis / cellsizes[axis])**2
        elif order == 2:
            eigenvalue = eigenvalue + 2. * (jnp.cos(kaxis) - 1.) / cellsizes[axis]**2
        elif order == 4:
            eigenvalue = eigenvalue - (jnp.cos(2. * kaxis) - 16. * jnp.cos(kaxis) + 15.) / (6. * cellsizes[axis]**2)
        else:
            raise ValueError('only orders None (spectral), 2 and 4 are supported, got {}'.format(order))
    return eigenvalue


def _laplace_eigenvalue_inverse(kvec, order: int | None=None, cellsize: float=1.):
    r"""Return the inverse of the Laplace eigenvalue, :math:`\simeq -1 / k^{2}`, zero at :math:`k = 0`."""
    eigenvalue = _laplace_eigenvalue(kvec, order=order, cellsize=cellsize)
    zero = eigenvalue == 0.
    return jnp.where(zero, 0., 1. / jnp.where(zero, 1., eigenvalue))


def gradient(axis: int, order: int | None=None, cellsize: float=1., zero_nyquist: bool=True):
    r"""
    Return the gradient kernel :math:`i k_{\mathrm{axis}}` along ``axis``.

    Parameters
    ----------
    axis : int, jax.Array
        Axis along which to take the gradient. It may be a traced index, so that a loop over the axes
        can be a :func:`jax.lax.scan`.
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
        cellsize_axis = jnp.asarray(_fill(cellsize, len(kvec)))[axis]
        return _multiply(value, _gradient_eigenvalue(_select_axis(kvec, axis), order=order, cellsize=cellsize_axis, zero_nyquist=zero_nyquist))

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
        cellsizes = jnp.asarray(_fill(cellsize, len(kvec)))
        kernel = -1.
        for axis in [axis1, axis2]:
            kernel = kernel * _derivative_wavenumber(_select_axis(kvec, axis), order=order) / cellsizes[axis]
        return _multiply(value, kernel)

    fn.kind = 'circular'
    return fn


def laplace(order: int | None=None, cellsize: float=1.):
    r"""
    Return the Laplace kernel :math:`-k^{2}`, see :func:`gradient` for parameters.
    """
    def fn(value, kvec):
        return _multiply(value, _laplace_eigenvalue(kvec, order=order, cellsize=cellsize))

    fn.kind = 'circular'
    return fn


def invlaplace(order: int | None=None, cellsize: float=1.):
    r"""
    Return the inverse Laplace kernel :math:`-1 / k^{2}`, zero at :math:`k = 0`.

    Applied to a density contrast, this returns the (rescaled) gravitational potential
    :math:`\phi` such that :math:`\nabla^{2} \phi = \delta`. See :func:`gradient` for parameters.
    """
    def fn(value, kvec):
        return _multiply(value, _laplace_eigenvalue_inverse(kvec, order=order, cellsize=cellsize))

    fn.kind = 'circular'
    return fn


def gaussian(radius: float=0., cellsize: float=1.):
    r"""
    Return the Gaussian smoothing kernel :math:`e^{-(k R)^{2} / 2}`, with :math:`R` the input ``radius``.
    """
    def fn(value, kvec):
        cellsizes = _fill(cellsize, len(kvec))
        k2 = sum((kaxis / cellsizes[axis])**2 for axis, kaxis in enumerate(kvec))
        return _multiply(value, jnp.exp(-0.5 * k2 * radius**2))

    fn.kind = 'circular'
    return fn


def transfer(k, values, cellsize: float=1.):
    r"""
    Return a kernel multiplying by a tabulated function of :math:`|k|`, linearly interpolated.

    This applies a calibrated correction to a field, for instance :math:`C(k)`, the amplitude a
    particle mesh loses at finite force resolution. Beyond the tabulated range the end values are held, not extrapolated.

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
        cellsizes = _fill(cellsize, len(kvec))
        knorm = jnp.sqrt(sum((kaxis / cellsizes[axis])**2 for axis, kaxis in enumerate(kvec)))
        return _multiply(value, jnp.interp(knorm, k, values, left=values[0], right=values[-1]))

    fn.kind = 'circular'
    return fn


def tophat(kcut: float=np.inf, cellsize: float=1.):
    r"""
    Return the sharp-:math:`k` filter, :math:`1` for :math:`k < k_\mathrm{cut}`, :math:`0` beyond.
    """
    def fn(value, kvec):
        cellsizes = _fill(cellsize, len(kvec))
        k2 = sum((kaxis / cellsizes[axis])**2 for axis, kaxis in enumerate(kvec))
        return jnp.where(k2 <= kcut**2, value, 0.)

    fn.kind = 'circular'
    return fn
