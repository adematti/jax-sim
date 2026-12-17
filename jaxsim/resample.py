"""
Particle-mesh painting and reading on the GPU for 'cic', 'tsc' and 'pcs', in a periodic box, with the CUDA kernels of jaxpower
(``csrc/resample.cu`` of jaxpower, which :mod:`jaxpower.resamplers` calls too). On top of what :mod:`jaxpower.resamplers` exposes,
this module paints runs of particles sorted by cell, reads several meshes in one pass, and reads the force and updates the velocities
in place.

On a mesh sharded over several devices, that is under ``with sharding_mesh:``, each device paints and reads its own particles on its
block of the mesh, as :meth:`jaxpower.ParticleField.paint` and :meth:`jaxpower.RealMeshField.read` do. The particles of a device must
be at most ``halo_add`` cells out of its block. The halos are summed into the neighbouring blocks after painting, and filled from them
before reading.

Forward only: no derivative rules.
"""

# At 576^3 particles on a 576^3 mesh (one A100, clustered particles), jaxpower's JAX TSC paint (backend='jax') takes 0.13 s
# and each read 0.11 s, 95% of a particle-mesh force. The kernel paints one thread per particle with atomic adds (0.078 s), summed in
# registers over runs of particles sharing a cell when sorted by cell; read gathers the three force components in one
# pass (0.063 s, 0.048 s on sorted particles). Painting in shared memory (per tile of 8^3 cells, or per chunk of
# particles) was never faster than the register runs on cell-sorted particles (jax-sim-dev).
# The CUDA kernels run on the block of each device inside jax.shard_map. Their outputs are not marked as varying over the devices,
# hence check_vma=False.

import math
from functools import partial

import numpy as np
import jax
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P

from jaxpower import RealMeshField, iter_gradient
from jaxpower.mesh import get_sharding_mesh, pad_halo, unpad_halo, exchange_halo
from jaxpower.resamplers import get_resampler, _ffi_call

from . import kernels
from .utils import get_block_attrs


def _get_geometry(mattrs, dtype):
    """Lower corner of the mesh and cell size in one array, as the kernels take them."""
    return jnp.concatenate([mattrs.boxcenter - mattrs.boxsize / 2., mattrs.cellsize]).astype(dtype)


def _check_halo(mattrs, sharding_mesh, halo):
    """Raise an error if ``halo`` cells are more than a block of the mesh along a sharded axis."""
    for size, ndevices in zip(mattrs.meshsize.tolist(), sharding_mesh.devices.shape):
        if ndevices > 1 and halo > size // ndevices:
            raise ValueError(f'the halo ({halo:d} cells) must be at most a block ({size // ndevices:d} cells): fewer devices, or a smaller halo_add')


def _exchange_halos(values, halo, sharding_mesh):
    """Pad the blocks of each sharded mesh of ``values`` with ``halo`` cells along the sharded axes, filled from the neighbouring blocks."""
    # indexed rather than iterated: a global array cannot be iterated over eagerly on several processes
    return [exchange_halo(pad_halo(values[index], halo_size=halo, sharding_mesh=sharding_mesh)[0], halo_size=halo, sharding_mesh=sharding_mesh) for index in range(len(values))]


def paint(positions, mattrs, weights=None, resampler: str='tsc', runs: bool=False, halo_add: int=0):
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
    halo_add : int, default=0
        On a sharded mesh, largest distance in cells of the particles of a device out of its block.

    Returns
    -------
    mesh : RealMeshField
    """
    dtype = mattrs.rdtype
    order = get_resampler(resampler).order
    has_weights = weights is not None
    weights = jnp.asarray(weights, dtype=dtype) if has_weights else jnp.zeros((1,), dtype=dtype)

    def paint_block(positions, weights, mattrs):
        shape = tuple(int(size) for size in mattrs.meshsize)
        call = _ffi_call('paint', dtype, jax.ShapeDtypeStruct(shape, dtype))
        return call(jnp.asarray(positions, dtype=dtype), weights, _get_geometry(mattrs, dtype), order=np.int64(order),
                    has_weights=np.int64(has_weights), runs=np.int64(runs))

    sharding_mesh = mattrs.sharding_mesh
    if not sharding_mesh.axis_names:
        return RealMeshField(paint_block(positions, weights, mattrs), attrs=mattrs)
    halo = halo_add + order
    _check_halo(mattrs, sharding_mesh, halo)
    names = sharding_mesh.axis_names
    value = jax.shard_map(lambda positions, weights: paint_block(positions, weights, get_block_attrs(mattrs, sharding_mesh, halo)), mesh=sharding_mesh,
                          in_specs=(P(names), P(names) if has_weights else P()), out_specs=P(*names), check_vma=False)(positions, weights)
    # the halos go to the blocks of the neighbouring devices
    return RealMeshField(unpad_halo(value, halo_size=halo, sharding_mesh=sharding_mesh), attrs=mattrs)


def sort_by_cell(positions, mattrs, resampler: str='tsc', halo_add: int=0):
    """
    Sort particles by the mesh node they are anchored to: the nearest node for odd orders, the node below for even orders,
    as in the kernels. On a sharded mesh, the particles of each device are sorted by the node of its block and halo.

    Returns
    -------
    order : jax.Array
        Indices that sort the particles, within each device.
    positions : jax.Array
        Sorted positions.
    """
    dtype = mattrs.rdtype
    resampler_order = get_resampler(resampler).order

    def sort_block(positions, mattrs):
        meshsize = tuple(int(size) for size in mattrs.meshsize)
        positions = jnp.asarray(positions, dtype=dtype)
        position_in_cells = (positions - (mattrs.boxcenter - mattrs.boxsize / 2.)) / mattrs.cellsize
        anchor = jnp.round(position_in_cells) if resampler_order % 2 else jnp.floor(position_in_cells)
        anchor = jnp.mod(anchor.astype('i4'), jnp.array(meshsize, dtype='i4'))
        key = (anchor[:, 0] * meshsize[1] + anchor[:, 1]) * meshsize[2] + anchor[:, 2]
        order = jax.lax.sort((key, jnp.arange(positions.shape[0], dtype='i4')), num_keys=1, is_stable=False)[1]
        return order, positions[order]

    sharding_mesh = mattrs.sharding_mesh
    if not sharding_mesh.axis_names:
        return sort_block(positions, mattrs)
    halo = halo_add + resampler_order
    names = sharding_mesh.axis_names
    return jax.shard_map(lambda positions: sort_block(positions, get_block_attrs(mattrs, sharding_mesh, halo)), mesh=sharding_mesh,
                         in_specs=P(names), out_specs=(P(names), P(names)), check_vma=False)(positions)


@partial(jax.jit, static_argnames=('inverse',), donate_argnums=(0,))
def reorder(value, order, inverse=False):
    """
    Reorder particles within each device.

    Parameters
    ----------
    value : jax.Array
        Particle array, of shape (N, ...), donated.
    order : jax.Array
        Indices within each device, of shape (N,), see :func:`sort_by_cell`.
    inverse : bool, default=False
        If ``True``, put the particles ``value[order]`` back in the order of ``value``.

    Returns
    -------
    value : jax.Array
    """
    def reorder_block(value, order):
        if inverse:
            return jnp.zeros_like(value).at[order].set(value, unique_indices=True)
        return value[order]

    sharding_mesh = get_sharding_mesh()
    if not sharding_mesh.axis_names:
        return reorder_block(value, order)
    names = sharding_mesh.axis_names
    return jax.shard_map(reorder_block, mesh=sharding_mesh, in_specs=(P(names), P(names)), out_specs=P(names), check_vma=False)(value, order)


def _read_values(stacked, positions, mattrs, resampler, planar, halo_add):
    """
    Read the meshes ``stacked`` at the particle positions: of shape (K, n0, n1, n2) if ``planar``, else (n0, n1, n2, K).
    Return the values, of shape (N, K).
    """
    dtype = stacked.dtype
    order = get_resampler(resampler).order
    nvalues = stacked.shape[0] if planar else stacked.shape[-1]

    def read_block(stacked, positions, mattrs):
        call = _ffi_call('read', dtype, jax.ShapeDtypeStruct((positions.shape[0], nvalues), dtype))
        return call(stacked, jnp.asarray(positions, dtype=dtype), _get_geometry(mattrs, dtype), order=np.int64(order), planar=np.int64(planar))

    sharding_mesh = mattrs.sharding_mesh
    if not sharding_mesh.axis_names:
        return read_block(stacked, positions, mattrs)
    halo = halo_add + order
    _check_halo(mattrs, sharding_mesh, halo)
    names = sharding_mesh.axis_names
    if planar:
        stacked, spec = jnp.stack(_exchange_halos(stacked, halo, sharding_mesh)), P(None, *names)
    else:
        stacked, spec = jnp.stack(_exchange_halos(jnp.moveaxis(stacked, -1, 0), halo, sharding_mesh), axis=-1), P(*names)
    return jax.shard_map(lambda stacked, positions: read_block(stacked, positions, get_block_attrs(mattrs, sharding_mesh, halo)), mesh=sharding_mesh,
                         in_specs=(spec, P(names)), out_specs=P(names), check_vma=False)(stacked, positions)


def compute_forces(positions, mattrs, resampler: str='tsc', compensate: bool=True, method: str='sorted', gradient_order: int=None, kick=None,
                   low_memory: bool=False, filters=(), halo_add: int=0):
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
    filters : list, default=()
        Fourier kernels applied to the potential, such as the long-range kernel of a force split (:func:`jaxsim.pp.longrange_kernel`).
    halo_add : int, default=0
        On a sharded mesh, largest distance in cells of the particles of a device out of its block.

    Returns
    -------
    forces : jax.Array
        Forces of shape (N, 3), or updated velocities with ``kick``.
    """
    dtype = mattrs.rdtype
    order = None
    if method == 'sorted':
        order, sorted_positions = sort_by_cell(positions, mattrs, resampler=resampler, halo_add=halo_add)
        density = paint(sorted_positions, mattrs, resampler=resampler, runs=True, halo_add=halo_add)
    elif method in ['atomic', 'presorted']:
        sorted_positions = jnp.asarray(positions, dtype=dtype)
        density = paint(sorted_positions, mattrs, resampler=resampler, runs=method == 'presorted', halo_add=halo_add)
    else:
        raise ValueError(f'unknown method {method}, choose from [\'atomic\', \'sorted\', \'presorted\']')
    # 1 + delta, exactly in Python integers: the number of particles may exceed 2^31
    density = (density * jnp.asarray(math.prod(mattrs.meshsize.tolist()) / positions.shape[0], dtype=dtype)).r2c()
    attrs = density.attrs
    # painting and reading windows
    windows = [get_resampler(resampler).compensate] * 2 if compensate else []
    gradient_kernel = partial(kernels.gradient, attrs)

    def read_kick_components(components, velocities, alpha, factor):
        # the components one after the other, each released once read
        for axis, component in enumerate(components):
            velocities = read_kick(component[None], sorted_positions, velocities, alpha, factor, mattrs, resampler=resampler, axis=axis, halo_add=halo_add)
        return velocities

    if kick is not None and low_memory and gradient_order is None and order is None:
        velocities, alpha, factor = kick
        if attrs.is_pencil:
            # the pencil transform shares the transform along x between the components, see jaxpower.iter_gradient
            potential = density
            for kernel in windows + [kernels.invlaplace(attrs)] + list(filters):
                potential = potential.apply(kernel)
            components = ((-component).value for component in iter_gradient(potential, gradient_kernel))
        else:
            # each component straight from the density, windows, inverse Laplacian and gradient in one elementwise pass, without a potential
            # array kept across the components
            def iter_components():
                for axis in range(3):
                    gradient = density
                    for kernel in windows + [kernels.invlaplace(attrs)] + list(filters) + [gradient_kernel(axis)]:
                        gradient = gradient.apply(kernel)
                    yield (-gradient).c2r().value

            components = iter_components()
        return read_kick_components(components, velocities, alpha, factor)

    potential = density
    for kernel in windows + [kernels.invlaplace(attrs)] + list(filters):
        potential = potential.apply(kernel)
    planar = gradient_order is None
    if planar:
        # the three components (3, n0, n1, n2), read in that planar layout, without an interleaving copy; one inverse transform per
        # component, since a batched one needs a cuFFT scratch the size of the three (it failed at 864^3 on an 80 GB A100)
        stacked = jnp.stack([(-component).value for component in iter_gradient(potential, gradient_kernel)], axis=0)
    else:
        # one inverse transform, central finite differences in real space: jaxsim.kernels.gradient(order=gradient_order), exactly
        potential = potential.c2r().value
        components = []
        for axis, spacing in enumerate(mattrs.cellsize):
            difference = lambda shift: jnp.roll(potential, -shift, axis=axis) - jnp.roll(potential, shift, axis=axis)
            if gradient_order == 2:
                gradient = difference(1) / (2. * spacing)
            elif gradient_order == 4:
                gradient = (8. * difference(1) - difference(2)) / (12. * spacing)
            else:
                raise ValueError(f'finite differences of order 2 or 4, got {gradient_order}')
            components.append(-gradient)
        stacked = jnp.stack(components, axis=-1)
    if kick is not None and planar and order is None:
        # v <- alpha v + factor F in place, without a force array
        velocities, alpha, factor = kick
        return read_kick(stacked, sorted_positions, velocities, alpha, factor, mattrs, resampler=resampler, halo_add=halo_add)
    forces = _read_values(stacked, sorted_positions, mattrs, resampler, planar, halo_add)
    if order is not None:
        # back to the order the particles came in
        forces = reorder(forces, order, inverse=True)
    if kick is not None:
        # not fused (interleaved layout, or particles sorted here): the same update
        velocities, alpha, factor = kick
        return alpha * velocities + factor * forces.astype(velocities.dtype)
    return forces


def read_kick(components, positions, velocities, alpha, factor, mattrs, resampler: str='tsc', axis: int=None, halo_add: int=0):
    """
    Read the force at the particle positions and update the velocities in place, ``alpha * velocities + factor * forces``, without a force array.

    Parameters
    ----------
    components : jax.Array
        Force components on the mesh, of shape (3, n0, n1, n2), or (1, n0, n1, n2) with ``axis``.
    positions : jax.Array
        Particle positions, of shape (N, 3).
    velocities : jax.Array
        Particle velocities, of shape (N, 3).
    alpha, factor : float
        Coefficients of the velocities and of the force.
    mattrs : MeshAttrs
        Mesh attributes.
    resampler : str, default='tsc'
        'cic', 'tsc' or 'pcs'.
    axis : int, default=None
        Only component to read and update. Defaults to the three components.
    halo_add : int, default=0
        On a sharded mesh, largest distance in cells of the particles of a device out of its block.

    Returns
    -------
    velocities : jax.Array
    """
    dtype = velocities.dtype
    order = get_resampler(resampler).order
    coefficients = jnp.stack([jnp.asarray(alpha, dtype=dtype), jnp.asarray(factor, dtype=dtype)])

    def kick_block(components, positions, velocities, coefficients, mattrs):
        call = _ffi_call('readkick', dtype, jax.ShapeDtypeStruct(velocities.shape, dtype), input_output_aliases={2: 0})
        return call(components, positions, velocities, _get_geometry(mattrs, dtype), coefficients, order=np.int64(order),
                    component=np.int64(-1 if axis is None else axis))

    sharding_mesh = mattrs.sharding_mesh
    if not sharding_mesh.axis_names:
        return kick_block(components, positions, velocities, coefficients, mattrs)
    halo = halo_add + order
    _check_halo(mattrs, sharding_mesh, halo)
    names = sharding_mesh.axis_names
    components = jnp.stack(_exchange_halos(components, halo, sharding_mesh))
    return jax.shard_map(lambda *args: kick_block(*args, get_block_attrs(mattrs, sharding_mesh, halo)), mesh=sharding_mesh,
                         in_specs=(P(None, *names), P(names), P(names), P()), out_specs=P(names), check_vma=False)(components, positions, velocities, coefficients)


def read(meshes, positions, resampler: str='tsc', halo_add: int=0):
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
    halo_add : int, default=0
        On a sharded mesh, largest distance in cells of the particles of a device out of its block.

    Returns
    -------
    values : jax.Array
        Shape (N,) for one mesh, (N, K) for a list of K meshes.
    """
    single = isinstance(meshes, RealMeshField)
    meshes = [meshes] if single else list(meshes)
    # interleaved (n0, n1, n2, K): the K values of a node are contiguous, read together
    stacked = jnp.stack([mesh.value for mesh in meshes], axis=-1)
    values = _read_values(stacked, positions, meshes[0].attrs, resampler, False, halo_add)
    return values[:, 0] if single else values


def get_halo_excess(positions, mattrs, halo_add: int=0):
    """
    Return the largest distance in cells by which the particles of a device are beyond ``halo_add`` cells out of its block, along the
    sharded axes. It is positive if the halo is too small, and ``-halo_add`` on a single device.
    """
    sharding_mesh = mattrs.sharding_mesh
    if not sharding_mesh.axis_names:
        return jnp.asarray(-halo_add, dtype=positions.dtype)

    def get_excess(positions):
        block_attrs = get_block_attrs(mattrs, sharding_mesh)
        excess = [jnp.asarray(0., dtype=positions.dtype)]
        for axis, size in enumerate(sharding_mesh.devices.shape):
            if size == 1: continue
            distance = jnp.abs(positions[:, axis] - block_attrs.boxcenter[axis]) / block_attrs.cellsize[axis]
            excess.append(jnp.max(distance) - int(block_attrs.meshsize[axis]) / 2.)
        return jax.lax.pmax(jnp.max(jnp.stack(excess)), sharding_mesh.axis_names)

    names = sharding_mesh.axis_names
    return jax.shard_map(get_excess, mesh=sharding_mesh, in_specs=P(names), out_specs=P(), check_vma=False)(positions) - halo_add
