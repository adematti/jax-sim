r"""
Multiresolution pyramid force splitting, following `FlowPM <https://arxiv.org/abs/2010.11847>`_.

The force is split by scale: the long range part is solved on a coarse mesh, the short range part
on the fine mesh, from which the long wavelengths are removed so that they are not counted twice,

.. math:: F = \mathrm{EXPAND}(F_\mathrm{coarse}) + \left[ F_\mathrm{fine} - \mathrm{EXPAND}(\mathrm{REDUCE}(F_\mathrm{fine})) \right].

``REDUCE`` smooths with a B-spline kernel and subsamples by two, ``EXPAND`` inserts zeros and
smooths with the same kernel; together they are the Laplacian pyramid of image processing.

Distributed, this is what lets the fine (short range) solve stay *local* to each device --- the
expensive all-to-all of the distributed FFT is then only paid on the coarse mesh, and the local
transforms can be half-complex, which the distributed ones cannot.
"""

from functools import partial

import numpy as np
import jax
from jax import numpy as jnp

from jaxpower import MeshAttrs, RealMeshField

from . import kernels


# 1D B-spline (binomial) coefficients, as in FlowPM's get_bspline_kernel
bspline_kernels = {2: (1., 2., 1.),
                   4: (1., 4., 6., 4., 1.),
                   6: (1., 6., 15., 20., 15., 6., 1.),
                   8: (1., 8., 28., 56., 70., 56., 28., 8., 1.)}


def get_bspline_kernel(order: int=6):
    """Return the 1D B-spline kernel of given order, normalized to unit sum."""
    kernel = np.array(bspline_kernels[order], dtype='f8')
    return kernel / kernel.sum()


def smooth(value, kernel, axis: int, stride: int=1):
    """
    Convolve along ``axis`` with a 1D kernel, periodically, subsampling by ``stride`` on the way.

    Each tap is a periodic strided gather, so the output is already subsampled and the
    full-resolution smoothed field never exists.

    Note
    ----
    ``jax.lax.conv_general_dilated`` would be the natural expression of this, but with such a
    degenerate kernel (1, 1, 7, 1, 1) cuDNN picks an algorithm whose workspace is *184 bytes per
    cell* --- 70 GB per device at 1152^3 --- and is 25 times slower than these gathers.
    """
    n = value.shape[axis]
    half = len(kernel) // 2
    index = np.arange(0, n, stride)
    toret = None
    for shift, weight in enumerate(kernel):
        if weight == 0.: continue
        taken = jnp.take(value, (index + shift - half) % n, axis=axis, unique_indices=False, indices_are_sorted=False)
        term = taken * jnp.asarray(weight, dtype=value.dtype)
        toret = term if toret is None else toret + term
    return toret


def reduce_value(value, levels: int=1, order: int=6, antialias: int=2):
    """Smooth and subsample by two, ``levels`` times; see :func:`reduce_mesh`. Operates on a raw array."""
    kernel = get_bspline_kernel(order)
    for level in range(levels):
        for axis in range(value.ndim):
            value = smooth(value, kernel, axis, stride=2)
    if antialias:
        kernel = get_bspline_kernel(antialias)
        for axis in range(value.ndim):
            value = smooth(value, kernel, axis)
    return value


def expand_value(value, levels: int=1, order: int=6):
    """Insert zeros and smooth, ``levels`` times; see :func:`expand_mesh`. Operates on a raw array."""
    kernel = get_bspline_kernel(order)
    for level in range(levels):
        fine = jnp.zeros(tuple(2 * s for s in value.shape), dtype=value.dtype)
        fine = fine.at[(slice(None, None, 2),) * value.ndim].set(value)
        for axis in range(value.ndim):
            fine = smooth(fine, kernel, axis)
        value = fine * jnp.asarray(2.**value.ndim, dtype=value.dtype)
    return value


def reduce_mesh(mesh, levels: int=1, order: int=6, antialias: int=2, halo: int=16):
    """
    Return input mesh smoothed and subsampled by two, ``levels`` times (``REDUCE``).

    Parameters
    ----------
    mesh : RealMeshField
        Input mesh; its size must be a multiple of :math:`2^\\mathrm{levels}`.
    levels : int, default=1
        Number of times to halve the resolution.
    order : int, default=6
        Order of the B-spline smoothing kernel.
    antialias : int, default=2
        If not 0, order of an extra smoothing (without subsampling) applied at the end,
        as in FlowPM. Pass 0 to skip it.

    Returns
    -------
    mesh : RealMeshField
    """
    if mesh.attrs.sharding_mesh.axis_names:  # the filters reach into the neighbouring blocks
        value = _filter_halo(mesh.value, levels=levels, order=order, antialias=antialias, halo=halo, kind='reduce')
    else:
        value = reduce_value(mesh.value, levels=levels, order=order, antialias=antialias)
    return RealMeshField(value, attrs=mesh.attrs.clone(meshsize=value.shape))


def expand_mesh(mesh, levels: int=1, order: int=6, halo: int=8):
    """
    Return input mesh upsampled by two, ``levels`` times (``EXPAND``): zeros are inserted between
    cells, then smoothed with the same B-spline kernel, rescaled by :math:`2^{n}` per dimension so
    that a constant field is preserved. See :func:`reduce_mesh` for parameters.
    """
    if mesh.attrs.sharding_mesh.axis_names:
        value = _filter_halo(mesh.value, levels=levels, order=order, halo=halo, kind='expand')
    else:
        value = expand_value(mesh.value, levels=levels, order=order)
    return RealMeshField(value, attrs=mesh.attrs.clone(meshsize=value.shape))


def iter_pyramid_forces(mesh, positions=None, simattrs=None, **kwargs):
    r"""
    Yield the components of :math:`-\nabla \nabla^{-2} \delta` read at input positions, computed
    with the multiresolution pyramid: long range on a mesh :math:`2^\mathrm{levels}` times coarser,
    short range on the input mesh, high-passed so that the two do not overlap.

    Parameters
    ----------
    mesh : RealMeshField, ComplexMeshField, jax.Array
        Density contrast, or particle positions, which are then painted.
    positions : jax.Array, default=None
        Positions where to read the force.
    simattrs : SimAttrs, dict, default=None
        Numerical scheme, see :class:`~jaxsim.SimAttrs`. ``pyramid`` is what matters here,
        see :class:`~jaxsim.PyramidAttrs`. Keyword arguments update it.

    Returns
    -------
    forces : generator
    """
    from jaxpower import RealMeshField, ComplexMeshField
    from . import SimAttrs
    from .lpt import compute_potential
    from . import utils

    simattrs = SimAttrs(simattrs, **kwargs)
    pyramid = simattrs.pyramid
    levels, order, antialias, halo, local = pyramid.levels, pyramid.order, pyramid.antialias, pyramid.halo, pyramid.local
    if positions is None:  # the mesh is then the positions themselves
        assert not isinstance(mesh, (RealMeshField, ComplexMeshField)), 'provide positions where to read the force'
        positions = mesh

    # the density is kept in real space throughout: the whole point is to never transform the fine
    # mesh globally, so painting must not go through a distributed FFT either
    fine = to_real_delta(mesh, simattrs)
    attrs = fine.attrs
    if local is None:  # distributed: this is the whole point, the fine solve stays on the device
        local = bool(attrs.sharding_mesh.axis_names)

    # long range, on a mesh 2^levels coarser
    coarse = reduce_mesh(fine, levels=levels, order=order, antialias=antialias, halo=halo)
    potential_coarse = compute_potential(coarse, simattrs)
    del coarse

    if local:
        shorts = iter_local_forces(fine, halo=halo, levels=levels, order=order, antialias=antialias,
                                   gradient_order=simattrs.gradient_order, laplace_order=simattrs.laplace_order)
    else:
        potential = compute_potential(fine, simattrs)

        def iter_global_shorts():
            for axis in range(len(attrs.meshsize)):
                short = -potential.apply(kernels.gradient(axis, order=simattrs.gradient_order, cellsize=attrs.cellsize)).c2r()
                yield short - expand_mesh(reduce_mesh(short, levels=levels, order=order, antialias=antialias, halo=halo),
                                          levels=levels, order=order, halo=halo // 2**levels)

        shorts = iter_global_shorts()

    for axis, short in enumerate(shorts):
        long = -potential_coarse.apply(kernels.gradient(axis, order=simattrs.gradient_order, cellsize=potential_coarse.attrs.cellsize)).c2r()
        long = expand_mesh(long, levels=levels, order=order, halo=halo // 2**levels)
        yield utils.read(long + short, positions, resampler=simattrs.resampler, halo_add=simattrs.halo_add)


@partial(jax.jit, static_argnames=('halo_size',))
def _crop_halo(value, halo_size: int=0):
    """
    Crop the halo of a sharded array (contrary to jaxpower's ``unpad_halo``, without summing it).

    Jitted at module level: a ``shard_map`` built at each call misses jax's compilation cache.
    """
    from jax.sharding import PartitionSpec as P
    from jax import shard_map
    from jaxpower.mesh import get_sharding_mesh

    sharding_mesh = get_sharding_mesh()

    def crop(value):
        slices = []
        for axis in range(value.ndim):
            keep = axis < len(sharding_mesh.axis_names) and sharding_mesh.devices.shape[axis] > 1
            slices.append(slice(halo_size, value.shape[axis] - halo_size) if keep else slice(None))
        return value[tuple(slices)]

    return shard_map(crop, mesh=sharding_mesh, in_specs=(P(*sharding_mesh.axis_names),), out_specs=P(*sharding_mesh.axis_names))(value)


@partial(jax.jit, static_argnames=('levels', 'order', 'antialias', 'halo', 'kind'))
def _filter_halo(value, levels: int=1, order: int=6, antialias: int=2, halo: int=0, kind: str='reduce'):
    """
    Apply REDUCE or EXPAND to each device's block, with a halo taken from its neighbours,
    and crop what the change of resolution makes of that halo. Jitted at module level, see :func:`_crop_halo`.
    """
    from jax.sharding import PartitionSpec as P
    from jax import shard_map
    from jaxpower.mesh import pad_halo, exchange_halo, get_sharding_mesh

    sharding_mesh = get_sharding_mesh()
    fn = partial(reduce_value, levels=levels, order=order, antialias=antialias) if kind == 'reduce' \
         else partial(expand_value, levels=levels, order=order)
    out_scale = 0.5**levels if kind == 'reduce' else 2**levels
    crop = halo * out_scale
    assert crop == int(crop), 'halo {:d} is not a multiple of the resolution change'.format(halo)

    value, _ = pad_halo(value, halo_size=halo, factor=1, sharding_mesh=sharding_mesh)
    value = exchange_halo(value, halo_size=halo, sharding_mesh=sharding_mesh)
    value = shard_map(fn, mesh=sharding_mesh, in_specs=(P(*sharding_mesh.axis_names),),
                      out_specs=P(*sharding_mesh.axis_names))(value)
    return _crop_halo(value, halo_size=int(crop))


def to_real_delta(mesh, simattrs=None, **kwargs):
    """
    Return the density contrast of input mesh or particles, in *real* space.

    The density every source starts from, without ever transforming the fine mesh
    globally: particles are painted directly to a real mesh, which is what the pyramid needs.
    """
    from jaxpower import RealMeshField, ComplexMeshField
    from . import SimAttrs
    from . import utils

    simattrs = SimAttrs(simattrs, **kwargs)
    if not isinstance(mesh, (RealMeshField, ComplexMeshField)):  # positions
        assert simattrs.mattrs is not None, 'provide the mesh attributes, attrs=..., to paint input positions'
        toret = utils.paint(mesh, simattrs.mattrs, normalize=True, out='real', resampler=simattrs.resampler,
                            halo_add=simattrs.halo_add) - 1.
        if simattrs.compensate:  # the only place a global transform would be needed
            from jaxpower.resamplers import get_resampler
            kernel = get_resampler(simattrs.resampler).compensate
            toret = toret.r2c().apply(kernel).apply(kernel).c2r()  # painting and reading windows
        return toret
    if isinstance(mesh, ComplexMeshField):
        return mesh.c2r()
    return mesh


def iter_local_forces(delta, axis=None, halo: int=16, levels: int=2, order: int=6, antialias: int=2,
                      gradient_order: int | None=None, laplace_order: int | None=None):
    r"""
    Yield the short range force components, solved *locally* on each device.

    Each device pads its block with a halo taken from its neighbours, solves the Poisson equation on
    that block alone --- treating it as periodic, which is wrong on large scales and irrelevant here,
    since the long wavelengths are removed right after by the high-pass --- and crops the halo back.
    No global transform, and the local ones are half-complex, contrary to the distributed ones.

    Parameters
    ----------
    delta : RealMeshField
        Density contrast, sharded.
    halo : int, default=16
        Halo, in cells. It must cover the support of the pyramid filters
        (about :math:`9 \times 2^\mathrm{levels - 1}` cells) and the range of the short range force.
    levels, order, antialias : see :func:`reduce_mesh`.
    gradient_order, laplace_order : see :func:`~jaxsim.lpt.compute_forces`.

    Returns
    -------
    forces : generator of RealMeshField
    """
    from jax.sharding import PartitionSpec as P
    from jax import shard_map
    from jaxpower.mesh import pad_halo, exchange_halo

    attrs = delta.attrs
    sharding_mesh = attrs.sharding_mesh
    cellsize = np.asarray(attrs.cellsize)
    value = delta.value
    if sharding_mesh.axis_names:
        value, _ = pad_halo(value, halo_size=halo, factor=1, sharding_mesh=sharding_mesh)
        value = exchange_halo(value, halo_size=halo, sharding_mesh=sharding_mesh)

    for iaxis in range(len(attrs.meshsize)) if axis is None else [axis]:
        force = _local_force(value, axis=iaxis, levels=levels, order=order, antialias=antialias,
                             gradient_order=gradient_order, laplace_order=laplace_order,
                             cellsize=tuple(np.asarray(cellsize).tolist()),
                             sharded=bool(sharding_mesh.axis_names))
        if sharding_mesh.axis_names:
            force = _crop_halo(force, halo_size=halo)
        yield RealMeshField(force, attrs=attrs)


@partial(jax.jit, static_argnames=('axis', 'levels', 'order', 'antialias', 'gradient_order', 'laplace_order', 'cellsize', 'sharded'))
def _local_force(value, axis: int=0, levels: int=2, order: int=6, antialias: int=2,
                 gradient_order: int | None=None, laplace_order: int | None=None,
                 cellsize: tuple=(1., 1., 1.), sharded: bool=False):
    """
    Poisson solve, gradient and high-pass on one block, jitted.

    Module level and jitted, so that the compiled version is reused: building the ``shard_map``
    anew at each call misses jax's cache, and the whole graph is recompiled every time --- which
    costs two orders of magnitude more than the computation itself.
    """
    from jax.sharding import PartitionSpec as P
    from jax import shard_map
    from jaxpower.mesh import get_sharding_mesh

    cellsize = np.array(cellsize)

    def local(value):
        shape = value.shape
        kvec = [2. * np.pi * np.fft.fftfreq(s) if iaxis < len(shape) - 1 else 2. * np.pi * np.fft.rfftfreq(s)
                for iaxis, s in enumerate(shape)]  # circular units, as in jaxsim.kernels
        kvec = [k.reshape([-1 if jaxis == iaxis else 1 for jaxis in range(len(shape))]) for iaxis, k in enumerate(kvec)]
        toret = jnp.fft.rfftn(value)
        toret = toret * kernels._laplace_eigenvalue_inverse(kvec, order=laplace_order, cellsize=cellsize)
        toret = toret * kernels._gradient_eigenvalue(kvec[axis], order=gradient_order, cellsize=cellsize[axis])
        toret = -jnp.fft.irfftn(toret, s=shape).astype(value.dtype)
        # high-pass: what the coarse solve provides is subtracted here
        return toret - expand_value(reduce_value(toret, levels=levels, order=order, antialias=antialias),
                                    levels=levels, order=order)

    if not sharded:
        return local(value)
    sharding_mesh = get_sharding_mesh()
    return shard_map(local, mesh=sharding_mesh, in_specs=(P(*sharding_mesh.axis_names),),
                     out_specs=P(*sharding_mesh.axis_names))(value)
