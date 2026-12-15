r"""
Fourier-space kernels, to be applied to a :class:`jaxpower.ComplexMeshField`, e.g. ``mesh.apply(kernels.gradient(mesh.attrs, axis=0))``.

The derivatives take the attributes of the mesh, because finite differences and the Nyquist frequency depend on its cell size.
The other kernels are functions of the wavenumber :math:`|k|` only.
"""

import numpy as np
from jax import numpy as jnp


# Fourier transforms of the first (divided by i) and second derivatives along one axis, for a cell size of 1, as functions of the
# circular wavenumber w = k * cellsize in [-pi, pi). The key is the order of the central finite differences, None for the exact derivative
_first_derivative = {None: lambda w: w,
                     2: lambda w: jnp.sin(w),
                     4: lambda w: (8. * jnp.sin(w) - jnp.sin(2. * w)) / 6.}
_second_derivative = {None: lambda w: -w**2,
                      2: lambda w: 2. * (jnp.cos(w) - 1.),
                      4: lambda w: -(jnp.cos(2. * w) - 16. * jnp.cos(w) + 15.) / 6.}


def _get_kernel(fn, kind):
    """Return the callable for ``mesh.apply`` that multiplies a mesh by ``fn(kvec)``, with ``kvec`` in units ``kind``, 'circular' or 'wavenumber'."""
    def apply(value, kvec):
        kernel = fn(kvec)
        # Cast to the precision of the mesh: a float64 radius or table would promote it, and the next transforms would run in complex128
        return value * kernel.astype(value.dtype if jnp.iscomplexobj(kernel) else jnp.finfo(value.dtype).dtype)

    apply.kind = kind
    return apply


def gradient(mattrs, axis: int, order: int | None=None):
    r"""
    Return the gradient kernel :math:`i k_{\mathrm{axis}}`.

    The exact derivative is set to zero at the Nyquist frequency: this mode of a real field is its own conjugate, and
    its derivative, purely imaginary, cannot be represented on the mesh.

    Parameters
    ----------
    mattrs : MeshAttrs
        Attributes of the mesh the kernel is applied to.
    axis : int
        Axis along which to take the gradient.
    order : int, default=None
        If ``None``, exact derivative. If 2 (4), second (fourth) order central finite differences.

    Returns
    -------
    kernel : callable
        Kernel to be applied to a mesh: ``mesh.apply(kernel)``.
    """
    def fn(kvec):
        kaxis = kvec[axis]
        if order is None:
            kaxis = jnp.where(jnp.abs(jnp.abs(kaxis) - np.pi) < 1e-9, 0., kaxis)
        return 1j * _first_derivative[order](kaxis) / mattrs.cellsize[axis]

    return _get_kernel(fn, kind='circular')


def hessian(mattrs, axis1: int, axis2: int, order: int | None=None):
    r"""
    Return the second derivative kernel :math:`-k_{\mathrm{axis1}} k_{\mathrm{axis2}}`.

    Contrary to :func:`gradient`, it is real, and kept at the Nyquist frequency. The axes may be traced indices, so that
    a loop over the components can be a :func:`jax.lax.scan`. See :func:`gradient` for the other parameters.
    """
    def fn(kvec):
        kvec = [_first_derivative[order](kaxis) / cellsize for kaxis, cellsize in zip(kvec, mattrs.cellsize)]

        def select(axis):
            if isinstance(axis, (int, np.integer)):
                return kvec[axis]
            # Traced: a sum of masked wavenumbers keeps them sparse, and XLA folds it into the product
            return sum(jnp.where(axis == iaxis, kaxis, 0.) for iaxis, kaxis in enumerate(kvec))

        return -select(axis1) * select(axis2)

    return _get_kernel(fn, kind='circular')


def laplace(mattrs, order: int | None=None):
    r"""Return the Laplace kernel :math:`-k^{2}`, see :func:`gradient` for the parameters."""
    def fn(kvec):
        return sum(_second_derivative[order](kaxis) / cellsize**2 for kaxis, cellsize in zip(kvec, mattrs.cellsize))

    return _get_kernel(fn, kind='circular')


def invlaplace(mattrs, order: int | None=None):
    r"""
    Return the inverse Laplace kernel :math:`-1 / k^{2}`, zero at :math:`k = 0`, see :func:`gradient` for the parameters.

    Applied to a density contrast, it returns the (rescaled) gravitational potential :math:`\phi` such that :math:`\nabla^{2} \phi = \delta`.
    """
    def fn(kvec):
        kernel = sum(_second_derivative[order](kaxis) / cellsize**2 for kaxis, cellsize in zip(kvec, mattrs.cellsize))
        return jnp.where(kernel == 0., 0., 1. / jnp.where(kernel == 0., 1., kernel))

    return _get_kernel(fn, kind='circular')


def gaussian(radius: float):
    r"""Return the Gaussian smoothing kernel :math:`e^{-(k R)^{2} / 2}`, with :math:`R` the input ``radius``."""
    def fn(kvec):
        return jnp.exp(-0.5 * radius**2 * sum(kaxis**2 for kaxis in kvec))

    return _get_kernel(fn, kind='wavenumber')


def transfer(k, values):
    r"""
    Return the kernel multiplying by a tabulated function of :math:`|k|`, linearly interpolated, and constant beyond the tabulated range.
    It applies a calibrated correction to a field, for instance the amplitude a particle mesh loses at finite force resolution.

    Parameters
    ----------
    k : array
        Wavenumbers at which ``values`` is tabulated, increasing.
    values : array
        The function to multiply by.
    """
    def fn(kvec):
        return jnp.interp(jnp.sqrt(sum(kaxis**2 for kaxis in kvec)), jnp.asarray(k), jnp.asarray(values))

    return _get_kernel(fn, kind='wavenumber')


def tophat(kcut: float):
    r"""Return the sharp-:math:`k` filter, :math:`1` for :math:`k \leq k_\mathrm{cut}`, :math:`0` beyond."""
    def fn(kvec):
        return jnp.where(sum(kaxis**2 for kaxis in kvec) <= kcut**2, 1., 0.)

    return _get_kernel(fn, kind='wavenumber')
