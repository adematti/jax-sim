r"""
Two-mesh force split: the long range of the force on a mesh :math:`2^{\mathrm{levels}}` times coarser, the short range on the force mesh.

The potential is split with a Gaussian of scale :math:`r_{s}`, as in the P3M force (:mod:`~jaxsim.pp`),

.. math:: \phi = e^{-k^{2} r_{s}^{2}} \phi + \left(1 - e^{-k^{2} r_{s}^{2}}\right) \phi,

the first term solved on the coarse mesh, the second on the fine one. The short-range force falls off within a few :math:`r_{s}`
(:attr:`~jaxsim.PyramidAttrs.rcut`), so that on a mesh sharded over several devices each device solves it on its own block, with a halo
of that depth plus the drift of its particles (``halo_add``), with a local Fourier transform: only the coarse mesh pays the all-to-alls
of the distributed transform. The local transform treats the block and halo as periodic, which is wrong only within the reach of the force
from its edges, where no particle reads it.

On one device the split brings nothing but the coarser long range: both meshes are solved periodically.
"""

# The P3M force (pp) is the same split, the short range summed over pairs of particles instead of solved on a mesh.

import math

import numpy as np
import jax
from jax import numpy as jnp
from jax.sharding import PartitionSpec as P

from jaxpower import RealMeshField, iter_gradient
from jaxpower.mesh import pad_halo, exchange_halo, next_fft_size
from jaxpower.resamplers import get_resampler

from . import kernels, resample
from .pp import get_cellsize, longrange_kernel
from .utils import get_block_attrs, local_sharding_mesh


def get_shortrange_halo(simattrs):
    """
    Return the halo, in cells, of the block on which a device solves the short-range force of the split ``simattrs.pyramid``: the drift of the
    particles, the painting window and the reach of the force, rounded up so that the block sizes have no prime factor beyond 7.
    """
    mattrs, pyramid = simattrs.mattrs, simattrs.pyramid
    ndevices = list(mattrs.sharding_mesh.devices.shape) + [1] * (len(mattrs.meshsize) - mattrs.sharding_mesh.devices.ndim)
    meshsize = mattrs.meshsize.tolist()
    cellsize = (np.asarray(mattrs.boxsize, dtype='f8') / np.asarray(mattrs.meshsize)).tolist()
    rsplit = pyramid.rsplit * 2**pyramid.levels * get_cellsize(mattrs)
    sharded = [axis for axis, ndevice in enumerate(ndevices) if ndevice > 1]
    halo = simattrs.halo_add + get_resampler(simattrs.resampler).order + max(math.ceil(pyramid.rcut * rsplit / cellsize[axis]) for axis in sharded)
    # an FFT of 718 = 2 x 359 took 1.4x that of 700
    while any(next_fft_size(meshsize[axis] // ndevices[axis] + 2 * halo) > meshsize[axis] // ndevices[axis] + 2 * halo for axis in sharded):
        halo += 1
    for axis in sharded:
        if halo > meshsize[axis] // ndevices[axis]:
            raise ValueError(f'the short-range halo ({halo:d} cells) must be at most a block ({meshsize[axis] // ndevices[axis]:d} cells): fewer devices, or fewer levels')
    return halo


def compute_pyramid_forces(positions, simattrs, method: str='sorted', kick=None):
    r"""
    Compute the force :math:`-\nabla \nabla^{-2} \delta` at the particle positions, split between the force mesh ``simattrs.mattrs`` and a mesh
    ``2**simattrs.pyramid.levels`` times coarser.

    Parameters
    ----------
    positions : jax.Array
        Particle positions, of shape (N, 3). On a sharded mesh, those of a device at most ``simattrs.halo_add`` cells out of its block.
    simattrs : SimAttrs
        Numerical scheme, with ``pyramid``.
    method : str, default='sorted'
        Painting method, see :func:`jaxsim.resample.compute_forces`.
    kick : tuple, default=None
        ``(velocities, alpha, factor)``: return ``alpha * velocities + factor * forces`` instead.

    Returns
    -------
    forces : jax.Array
        Forces of shape (N, 3), or updated velocities with ``kick``.
    """
    for name, default in [('interlacing', 1), ('gradient_order', None), ('laplace_order', None), ('smoothing', 0.)]:
        if getattr(simattrs, name) != default:
            raise NotImplementedError(f'{name} = {getattr(simattrs, name)} is not available with the pyramid')
    if simattrs.pp:
        raise ValueError('pyramid and pp both add the short-range force: choose one')
    mattrs, pyramid = simattrs.mattrs, simattrs.pyramid
    ratio = 2**pyramid.levels
    if not np.all(mattrs.meshsize % ratio == 0):
        raise ValueError(f'the mesh size must be a multiple of {ratio:d}')
    longrange = longrange_kernel(pyramid.rsplit * ratio * get_cellsize(mattrs))

    def shortrange(value, kvec):
        return value - longrange(value, kvec)

    shortrange.kind = longrange.kind
    kwargs = dict(resampler=simattrs.resampler, compensate=simattrs.compensate, low_memory=simattrs.low_memory)
    if kick is None:
        kick = (jnp.zeros_like(positions), jnp.zeros((), dtype=positions.dtype), jnp.ones((), dtype=positions.dtype))
    velocities, alpha, factor = kick

    sharding_mesh = mattrs.sharding_mesh
    if not sharding_mesh.axis_names:
        velocities = resample.compute_forces(positions, mattrs, method=method, kick=(velocities, alpha, factor), filters=[shortrange], **kwargs)
    else:
        halo = get_shortrange_halo(simattrs)
        windows = [get_resampler(simattrs.resampler).compensate] * 2 if simattrs.compensate else []
        density = resample.paint(positions, mattrs, resampler=simattrs.resampler, runs=True, halo_add=simattrs.halo_add)
        density = pad_halo(density.value * jnp.asarray(math.prod(mattrs.meshsize.tolist()) / positions.shape[0], dtype=density.dtype), halo_size=halo, sharding_mesh=sharding_mesh)[0]
        density = exchange_halo(density, halo_size=halo, sharding_mesh=sharding_mesh)

        def kick_block(density, positions, velocities, alpha, factor):
            block_attrs = get_block_attrs(mattrs, sharding_mesh, halo)
            # local transforms of the block and its halo
            with local_sharding_mesh:
                potential = RealMeshField(density, attrs=block_attrs).r2c()
                for kernel in windows + [kernels.invlaplace(block_attrs), shortrange]:
                    potential = potential.apply(kernel)
                for axis, gradient in enumerate(iter_gradient(potential, lambda axis: kernels.gradient(block_attrs, axis))):
                    velocities = resample.read_kick((-gradient.value)[None], positions, velocities, alpha, factor, block_attrs, resampler=simattrs.resampler, axis=axis)
            return velocities

        names = sharding_mesh.axis_names
        velocities = jax.shard_map(kick_block, mesh=sharding_mesh, in_specs=(P(*names), P(names), P(names), P(), P()), out_specs=P(names),
                                   check_vma=False)(density, positions, velocities, alpha, factor)
    # the velocities are already multiplied by alpha
    with jax.ensure_compile_time_eval():
        coarse_mattrs = mattrs.clone(meshsize=mattrs.meshsize // ratio)
    velocities = resample.compute_forces(positions, coarse_mattrs, method=method, kick=(velocities, jnp.ones_like(alpha), factor), filters=[longrange],
                                         halo_add=-(-simattrs.halo_add // ratio), **kwargs)
    return velocities
