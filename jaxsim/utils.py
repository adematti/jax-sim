"""Utilities: particle grids, and conversions between the internal and physical velocity units."""

from functools import partial

import numpy as np
import jax
from jax import numpy as jnp

from jax.sharding import PartitionSpec as P

from jaxpower import MeshAttrs, ParticleField
from jaxpower.mesh import default_sharding_mesh
from jax.experimental.shard_map import shard_map


@default_sharding_mesh
def _local_ravel(value, shape: tuple=-1, sharding_mesh: jax.sharding.Mesh=None):
    """
    Flatten an array, *within* each device when it is sharded.

    A global reshape would reorder the array across devices --- under a pencil decomposition a
    device's block is not a contiguous range of the flat index --- and every use of the result would
    start with a redistribution. Applying the reshape inside a :func:`shard_map` instead keeps each
    element on the device that already held it. Same helper as :mod:`webjax`'s, where it also serves
    the inverse direction; it would be better placed in :mod:`jaxpower`, next to the mesh attributes.
    """
    value = getattr(value, 'value', value)  # in case it is a mesh
    if not sharding_mesh.axis_names:
        return jnp.reshape(value, shape)
    return shard_map(lambda value: jnp.reshape(value, shape), mesh=sharding_mesh,
                     in_specs=P(*sharding_mesh.axis_names), out_specs=P(sharding_mesh.axis_names))(value)


def generate_grid_positions(mattrs: MeshAttrs, meshsize=None):
    """
    Return positions on a regular grid filling the box, of shape ``(meshsize.prod(), ndim)``.

    Positions are the mesh nodes themselves (when ``meshsize`` is that of ``mattrs``), such that
    painting or reading with any resampler is exact. Under sharding each device ends up with the
    particles of the mesh block it owns, so painting and reading only ever exchange a halo.

    Parameters
    ----------
    mattrs : MeshAttrs
        Mesh attributes, providing ``boxsize`` and ``boxcenter``.
    meshsize : int, array, default=None
        Number of particles per dimension. Defaults to ``mattrs.meshsize``.

    Returns
    -------
    positions : jax.Array
    """
    if meshsize is not None:
        mattrs = mattrs.clone(meshsize=meshsize)

    # jitted: eagerly every broadcast is materialised, and a grid worth 12 bytes a particle peaks at
    # 76 to build (2.7 s at 512^3 over four GPUs, against 2 ms compiled) --- the largest transient of
    # a whole run, hence what sets the mesh that fits: see claude_cosmosim/README.md.
    @jax.jit
    def build():
        # `rcoords` is sharding aware: each device already gets the coordinates of its own block
        coords = mattrs.rcoords(kind='position', sparse=False)
        return jnp.column_stack([_local_ravel(coord) for coord in coords])

    return build()


def paint(positions, attrs: MeshAttrs, weights=None, normalize: bool=False,
          resampler: str='cic', compensate: bool=False, **kwargs):
    r"""
    Paint positions of shape ``(N, ndim)`` to a mesh.

    With ``normalize``, divide by the mean number of particles per cell, so that what comes out is
    :math:`1 + \delta` --- which is what every density source wants.

    ``compensate`` deconvolves the painting window, as in :mod:`jaxpower`. A field that is read back
    at the very positions it was painted from carries the reading window too, and the solvers
    deconvolve that second one where they read it, see :func:`~jaxsim.lpt.compute_potential`.
    """
    toret = ParticleField(positions, weights, attrs=attrs).paint(resampler=resampler, compensate=compensate, **kwargs)
    if normalize:
        size = np.prod(positions.shape[:-1])
        toret = toret * jnp.asarray(attrs.meshsize.prod(dtype=float) / size, dtype=attrs.rdtype)
    return toret


def read(mesh, positions, **kwargs):
    """Read a mesh at positions of shape ``(N, ndim)``."""
    return mesh.read(positions, **kwargs)


def rsd_positions(positions, velocities, attrs: MeshAttrs=None, background=None, a: float=1., los='z'):
    r"""
    Return positions displaced by redshift-space distortions.

    Velocities are stored in growth units, :math:`v = dx / dD_{1}`, hence the redshift-space
    displacement simply reads :math:`\Delta x = D_{1} f_{1} (v \cdot \hat{n}) \hat{n}`.

    Parameters
    ----------
    positions, velocities : jax.Array
        Particle positions and velocities, as returned by :func:`~jaxsim.lpt.lpt` or :func:`~jaxsim.nbody.nbody`.
    attrs : MeshAttrs, default=None
        Mesh attributes, required for a local line-of-sight, which is measured from ``boxcenter``.
    background : Background
        Background cosmology.
    a : float, default=1.
        Scale factor of the snapshot.
    los : str, array, default='z'
        Line-of-sight: 'x', 'y', 'z', 'local' (radial, from ``boxcenter``), or a vector.

    Returns
    -------
    positions : jax.Array
    """
    z = 1. / a - 1.  # the background follows cosmoprimo and takes redshift
    growth = background.growth_factor(z) * background.growth_rate(z)
    if isinstance(los, str) and los == 'local':
        assert attrs is not None, 'provide the mesh attributes, attrs=..., for a local line-of-sight'
        vlos = positions - attrs.boxcenter
        vlos = vlos / jnp.sqrt(jnp.sum(vlos**2, axis=-1))[..., None]
    else:
        if isinstance(los, str):
            vlos = np.zeros(positions.shape[-1], dtype='f8')
            vlos['xyz'.index(los)] = 1.
        else:
            vlos = np.asarray(los, dtype='f8')
            vlos = vlos / np.sqrt(np.sum(vlos**2))
    return positions + growth * jnp.sum(velocities * vlos, axis=-1)[..., None] * vlos


def velocity_to_peculiar(velocities, background=None, a: float=1.):
    r"""
    Convert growth-time velocities :math:`v = dx / dD_{1}` to peculiar velocities in :math:`\mathrm{km} / \mathrm{s}`,
    :math:`v_\mathrm{pec} = a H(a) D_{1}(a) f_{1}(a) v`.
    """
    z = 1. / a - 1.  # the background follows cosmoprimo and takes redshift
    return a * background.hubble_function(z) * background.growth_factor(z) * background.growth_rate(z) * velocities
