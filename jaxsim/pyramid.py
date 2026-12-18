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

from jaxpower import RealMeshField
from jaxpower.mesh import pad_halo, exchange_halo, get_block_attrs, next_fft_size
from jaxpower.resamplers import get_resampler

from . import utils
from .lpt import iter_forces
from .pp import get_cellsize, longrange_kernel
from .utils import local_sharding_mesh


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


def compute_pyramid_forces(positions, simattrs, kick=None):
    r"""
    Compute the force :math:`-\nabla \nabla^{-2} \delta` at the particle positions, split between the force mesh ``simattrs.mattrs`` and a mesh
    ``2**simattrs.pyramid.levels`` times coarser.

    Parameters
    ----------
    positions : jax.Array
        Particle positions, of shape (N, 3). On a sharded mesh, those of a device at most ``simattrs.halo_add`` cells out of its block.
    simattrs : SimAttrs
        Numerical scheme, with ``pyramid``.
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
    if kick is None:
        kick = (jnp.zeros_like(positions), jnp.zeros((), dtype=positions.dtype), jnp.ones((), dtype=positions.dtype))
    velocities, alpha, factor = kick

    sharding_mesh = mattrs.sharding_mesh
    if not sharding_mesh.axis_names:
        # On one device, the short range is solved periodically on the force mesh
        for axis, force in enumerate(iter_forces(positions, simattrs=simattrs, filters=[shortrange])):
            velocities = velocities.at[..., axis].set(alpha * velocities[..., axis] + factor * force)
    else:
        halo = get_shortrange_halo(simattrs)
        # The mesh painted by each device, with its halo, is given to the solve of the short range: its windows are deconvolved there
        windows = [get_resampler(simattrs.resampler).compensate] * 2 if simattrs.compensate else []
        density = utils.paint(positions, mattrs, normalize=True, resampler=simattrs.resampler, halo_add=simattrs.halo_add)
        density = exchange_halo(pad_halo(density.value, halo_size=halo, sharding_mesh=sharding_mesh)[0], halo_size=halo, sharding_mesh=sharding_mesh)

        def kick_block(density, positions, velocities, alpha, factor):
            block_attrs = get_block_attrs(mattrs, halo_size=halo, sharding_mesh=sharding_mesh)
            # Local transforms and reads of the block and its halo
            with local_sharding_mesh:
                block_simattrs = simattrs.clone(mattrs=block_attrs, halo_add=0)
                for axis, force in enumerate(iter_forces(RealMeshField(density, attrs=block_attrs), positions, simattrs=block_simattrs, filters=windows + [shortrange])):
                    velocities = velocities.at[..., axis].set(alpha * velocities[..., axis] + factor * force)
            return velocities

        names = sharding_mesh.axis_names
        velocities = jax.shard_map(kick_block, mesh=sharding_mesh, in_specs=(P(*names), P(names), P(names), P(), P()), out_specs=P(names),
                                   check_vma=False)(density, positions, velocities, alpha, factor)
    # The long range on the coarse mesh, the velocities being already multiplied by alpha
    with jax.ensure_compile_time_eval():
        coarse_mattrs = mattrs.clone(meshsize=mattrs.meshsize // ratio)
    coarse_simattrs = simattrs.clone(mattrs=coarse_mattrs, halo_add=-(-simattrs.halo_add // ratio))
    for axis, force in enumerate(iter_forces(positions, simattrs=coarse_simattrs, filters=[longrange])):
        velocities = velocities.at[..., axis].add(factor * force)
    return velocities
