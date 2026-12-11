"""
Particle-mesh painting and reading on the GPU, with the conventions of :mod:`jaxpower.resamplers` (equal to round-off)
for 'cic', 'tsc' and 'pcs', in a periodic box, on one device. The kernels are in ``csrc/resample.cu``.

Forward only: no derivative rules.
"""

# At 576^3 particles on a 576^3 mesh (one A100, clustered particles), jaxpower's TSC paint takes 0.13 s and each read
# 0.11 s, 95% of a particle-mesh force. Here paint is one thread per particle with atomic adds (0.078 s), summed in
# registers over runs of particles sharing a cell when sorted by cell; read gathers the three force components in one
# pass (0.063 s, 0.048 s on sorted particles). Painting in shared memory (per tile of 8^3 cells, or per chunk of
# particles) was never faster than the register runs on cell-sorted particles (jax-sim-dev).

import numpy as np
import jax
from jax import numpy as jnp

from jaxpower import RealMeshField
from jaxpower.resamplers import get_resampler

from . import kernels
from .pp import longrange_kernel


_orders = {'cic': 2, 'tsc': 3, 'pcs': 4}


def _ffi_call(name, dtype, result_shape_dtypes, **kwargs):
    """The XLA FFI call to the CUDA kernel ``name`` (paint, read, readkick) in the precision of ``dtype``."""
    from . import _cuda
    if _cuda is None:
        raise RuntimeError('jaxsim was installed without its CUDA extension: reinstall it where nvcc is available')
    precision = {np.dtype('f4'): 'f32', np.dtype('f8'): 'f64'}[np.dtype(dtype)]
    return jax.ffi.ffi_call('jaxsim_{}_{}'.format(name, precision), result_shape_dtypes, **kwargs)


def _geometry(mattrs, dtype):
    """Return the array (offset0, offset1, offset2, cellsize0, cellsize1, cellsize2): the box attributes may be traced."""
    boxsize = jnp.asarray(mattrs.boxsize, dtype=dtype)
    offset = jnp.asarray(mattrs.boxcenter, dtype=dtype) - boxsize / 2.
    cellsize = boxsize / jnp.asarray(mattrs.meshsize, dtype=dtype)
    return jnp.concatenate([offset, cellsize])


def paint(positions, mattrs, weights=None, resampler: str='tsc', runs: bool=False):
    """
    Paint particles onto a mesh: the sum of the weights in each cell, without normalization or compensation,
    as ``jaxpower.ParticleField(positions, weights).paint(resampler)``.

    Parameters
    ----------
    positions : jax.Array
        Particle positions, of shape (N, 3).
    mattrs : MeshAttrs
        Mesh attributes.
    weights : jax.Array, default=None
        Particle weights, of shape (N,). Defaults to 1.
    resampler : str, default='tsc'
        'cic', 'tsc' or 'pcs'.
    runs : bool, default=False
        If ``True``, consecutive particles sharing a cell are summed in registers before the atomic adds.
        The result is correct in any order, and faster on particles sorted by cell (:func:`sort_by_cell`).

    Returns
    -------
    mesh : RealMeshField
    """
    dtype = mattrs.rdtype
    has_weights = weights is not None
    weights = jnp.asarray(weights, dtype=dtype) if has_weights else jnp.zeros((1,), dtype=dtype)
    shape = tuple(int(size) for size in mattrs.meshsize)
    call = _ffi_call('paint', dtype, jax.ShapeDtypeStruct(shape, dtype))
    value = call(jnp.asarray(positions, dtype=dtype), weights, _geometry(mattrs, dtype),
                 order=np.int64(_orders[resampler]), has_weights=np.int64(has_weights), runs=np.int64(runs))
    return RealMeshField(value, attrs=mattrs)


def sort_by_cell(positions, mattrs, resampler: str='tsc'):
    """
    Sort particles by the mesh node they are anchored to: the nearest node for odd orders, the node below for even orders,
    as in the kernels.

    Returns
    -------
    order : jax.Array
        Indices that sort the particles.
    positions : jax.Array
        Sorted positions.
    """
    dtype = mattrs.rdtype
    meshsize = tuple(int(size) for size in mattrs.meshsize)
    positions = jnp.asarray(positions, dtype=dtype)
    geometry = _geometry(mattrs, dtype)
    position_in_cells = (positions - geometry[:3]) / geometry[3:]
    anchor = jnp.round(position_in_cells) if _orders[resampler] % 2 else jnp.floor(position_in_cells)
    anchor = jnp.mod(anchor.astype('i4'), jnp.array(meshsize, dtype='i4'))
    key = (anchor[:, 0] * meshsize[1] + anchor[:, 1]) * meshsize[2] + anchor[:, 2]
    order = jax.lax.sort((key, jnp.arange(positions.shape[0], dtype='i4')), num_keys=1, is_stable=False)[1]
    return order, positions[order]


def compute_forces(positions, mattrs, resampler: str='tsc', compensate: bool=True, method: str='sorted', gradient_order: int=None, kick=None,
                   low_memory: bool=False, longrange_rsplit: float=None):
    r"""
    Compute the particle-mesh force :math:`-\nabla \nabla^{-2} \delta` at the particle positions, as :func:`jaxsim.compute_forces`
    with ``SimAttrs(mattrs=mattrs, resampler=resampler, compensate=compensate, gradient_order=gradient_order)``.

    Parameters
    ----------
    positions : jax.Array
        Particle positions, of shape (N, 3).
    mattrs : MeshAttrs
        Mesh attributes.
    resampler : str, default='tsc'
        'cic', 'tsc' or 'pcs'.
    compensate : bool, default=True
        If ``True``, divide by the painting and reading windows.
    method : str, default='sorted'
        'atomic' paints particles in the order given; 'sorted' sorts them by cell, paints them by runs, reads the force in that order
        and returns it in the input order; 'presorted' paints by runs and reads in the order given, for particles that the caller keeps sorted
        (see :func:`jaxsim.nbody.nbody`).
    gradient_order : int, default=None
        ``None`` for the spectral gradient (three inverse transforms); 2 or 4 for finite differences of the potential in real space
        (one inverse transform), equal to round-off to the spectral kernel of the same order.
    kick : tuple, default=None
        ``(velocities, alpha, factor)``: return ``alpha * velocities + factor * forces`` instead. With the spectral gradient and
        method 'presorted' or 'atomic', one kernel reads the force and updates the velocities in place, without a force array.
    low_memory : bool, default=False
        With ``kick``, compute, read and apply one gradient component at a time: 16 instead of 24 bytes of mesh temporaries a particle,
        at the cost of three passes over the particles.
    longrange_rsplit : float, default=None
        If not ``None``, the long-range part only of a P3M split of this scale, in physical units: the potential is multiplied
        by :math:`e^{-k^{2} r_{s}^{2}}` (:func:`jaxsim.pp.longrange_kernel`).

    Returns
    -------
    forces : jax.Array
        Forces of shape (N, 3), or updated velocities with ``kick``.
    """
    dtype = mattrs.rdtype
    order = None
    if method == 'sorted':
        order, sorted_positions = sort_by_cell(positions, mattrs, resampler=resampler)
        density = paint(sorted_positions, mattrs, resampler=resampler, runs=True)
    elif method in ['atomic', 'presorted']:
        sorted_positions = jnp.asarray(positions, dtype=dtype)
        density = paint(sorted_positions, mattrs, resampler=resampler, runs=method == 'presorted')
    else:
        raise ValueError('unknown method {}, choose from [\'atomic\', \'sorted\', \'presorted\']'.format(method))
    meshsize = tuple(int(size) for size in mattrs.meshsize)
    density = (density * jnp.asarray(np.prod(meshsize) / positions.shape[0], dtype=dtype)).r2c()
    cellsize = density.attrs.cellsize
    hermitian = density.value.shape[-1] == meshsize[-1] // 2 + 1
    compensate_kernel = get_resampler(resampler).compensate
    resampler_order = np.int64(_orders[resampler])

    def get_kick_call(velocities):
        return _ffi_call('readkick', velocities.dtype, jax.ShapeDtypeStruct(velocities.shape, velocities.dtype), input_output_aliases={2: 0})

    def get_coefficients(alpha, factor, dtype):
        return jnp.stack([jnp.asarray(alpha, dtype=dtype), jnp.asarray(factor, dtype=dtype)])

    if kick is not None and low_memory and gradient_order is None and hermitian and order is None:
        # Each component straight from the density: windows, inverse Laplacian and gradient in one elementwise pass,
        # no potential array kept across the components
        velocities, alpha, factor = kick
        call = get_kick_call(velocities)
        coefficients = get_coefficients(alpha, factor, velocities.dtype)
        for axis in range(3):
            gradient = density
            if compensate:
                gradient = gradient.apply(compensate_kernel).apply(compensate_kernel)
            gradient = gradient.apply(kernels.invlaplace(cellsize=cellsize))
            if longrange_rsplit is not None:
                gradient = gradient.apply(longrange_kernel(longrange_rsplit, cellsize=cellsize))
            gradient = gradient.apply(kernels.gradient(axis, cellsize=cellsize))
            component = jnp.fft.irfftn(-gradient.value, s=meshsize).astype(dtype)[None]
            velocities = call(component, sorted_positions, velocities, _geometry(mattrs, velocities.dtype), coefficients,
                              order=resampler_order, component=np.int64(axis))
        return velocities

    if compensate:  # painting and reading windows
        density = density.apply(compensate_kernel).apply(compensate_kernel)
    potential = density.apply(kernels.invlaplace(cellsize=cellsize))
    if longrange_rsplit is not None:
        potential = potential.apply(longrange_kernel(longrange_rsplit, cellsize=cellsize))
    planar = gradient_order is None and hermitian
    if planar:
        # The three components written (3, n0, n1, n2) and read in that planar layout, without an interleaving copy.
        # One inverse transform per component: a batched one needs a cuFFT scratch the size of the three (it failed at 864^3 on an 80 GB A100)
        stacked = jnp.stack([jnp.fft.irfftn(-potential.apply(kernels.gradient(axis, cellsize=cellsize)).value, s=meshsize).astype(dtype)
                             for axis in range(3)], axis=0)
    elif gradient_order is None:
        stacked = jnp.stack([-potential.apply(kernels.gradient(axis, cellsize=cellsize)).c2r().value for axis in range(3)], axis=-1)
    else:
        # One inverse transform, central finite differences in real space: jaxsim.kernels.gradient(order=gradient_order), exactly
        potential = potential.c2r().value
        components = []
        for axis, spacing in enumerate(np.asarray(mattrs.boxsize, dtype='f8') / np.asarray(meshsize)):
            difference = lambda shift: jnp.roll(potential, -shift, axis=axis) - jnp.roll(potential, shift, axis=axis)
            if gradient_order == 2:
                gradient = difference(1) / (2. * spacing)
            elif gradient_order == 4:
                gradient = (8. * difference(1) - difference(2)) / (12. * spacing)
            else:
                raise ValueError('finite differences of order 2 or 4, got {}'.format(gradient_order))
            components.append(-gradient)
        stacked = jnp.stack(components, axis=-1)
    if kick is not None and planar and order is None:  # v <- alpha v + factor F in place, without a force array
        velocities, alpha, factor = kick
        return get_kick_call(velocities)(stacked, sorted_positions, velocities, _geometry(mattrs, velocities.dtype), get_coefficients(alpha, factor, velocities.dtype),
                                         order=resampler_order, component=np.int64(-1))
    call = _ffi_call('read', dtype, jax.ShapeDtypeStruct((positions.shape[0], 3), dtype))
    forces = call(stacked, sorted_positions, _geometry(mattrs, dtype), order=resampler_order, planar=np.int64(planar))
    if order is not None:  # back to the order the particles came in
        forces = jnp.zeros_like(forces).at[order].set(forces, unique_indices=True)
    if kick is not None:  # not fused (interleaved layout, or particles sorted here): the same update
        velocities, alpha, factor = kick
        return alpha * velocities + factor * forces.astype(velocities.dtype)
    return forces


def read(meshes, positions, resampler: str='tsc'):
    """
    Read one mesh, or several meshes on the same grid at once, at the particle positions.

    Parameters
    ----------
    meshes : RealMeshField, list
        One mesh or a list of K meshes.
    positions : jax.Array
        Particle positions, of shape (N, 3).
    resampler : str, default='tsc'
        'cic', 'tsc' or 'pcs'.

    Returns
    -------
    values : jax.Array
        Shape (N,) for one mesh, (N, K) for a list of K meshes.
    """
    single = isinstance(meshes, RealMeshField)
    meshes = [meshes] if single else list(meshes)
    mattrs = meshes[0].attrs
    dtype = meshes[0].value.dtype
    # Interleaved (n0, n1, n2, K): the K values of a node are contiguous, read together
    stacked = jnp.stack([mesh.value for mesh in meshes], axis=-1)
    call = _ffi_call('read', dtype, jax.ShapeDtypeStruct((positions.shape[0], len(meshes)), dtype))
    values = call(stacked, jnp.asarray(positions, dtype=dtype), _geometry(mattrs, dtype), order=np.int64(_orders[resampler]), planar=np.int64(0))
    return values[:, 0] if single else values
