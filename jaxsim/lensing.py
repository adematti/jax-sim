r"""
Weak lensing convergence maps, built on the light cone as the simulation steps.

The convergence in the Born approximation is a weighted integral of the density contrast along the
line of sight,

.. math:: \kappa(\hat{n}) = \int_{0}^{\chi_{s}} d\chi\, W(\chi)\, \delta(\chi \hat{n}; a(\chi)),
          \qquad W(\chi) = \frac{3}{2} \Omega_\mathrm{m} \left(\frac{H_{0}}{c}\right)^{2}
          \frac{\chi (\chi_{s} - \chi)}{\chi_{s}\, a(\chi)},

which for a set of equal mass particles becomes a sum over those that cross the light cone,

.. math:: \kappa_{p} = \sum_{\chi < \chi_{s}} \frac{W(\chi)}{\bar{n} \chi^{2} \Delta\Omega}
                       - \int_{0}^{\chi_{s}} d\chi\, W(\chi),

the last term removing the mean density. Both terms are sums over shells of the light cone. The map is
therefore the sum of those of the shells swept by each step of a run, which :func:`compute_convergence`
returns: no particle has to be stored, and each is used at the time it is actually seen.
"""

from functools import partial

import numpy as np
import jax
from jax import numpy as jnp

import jax_healpy as jhp


HUBBLE_DISTANCE = 2997.92458  # c / H0, in Mpc/h


def compute_convergence(positions, zrange, zsource: float=0.35, background=None, boxsize: float=2000., nside: int=1024, observer=0., nreplica: int=0):
    r"""
    Compute the full-sky convergence map of one shell of the light cone, with the mean density removed.

    The convergence up to the source plane is the sum of the maps of the shells from redshift 0 to ``zsource``:

    .. code-block:: python

        shells = []

        def step_callback(positions, *zrange):
            shells.append(compute_convergence(positions, zrange, zsource=0.35, background=background, boxsize=2000., nside=1024))

        nbody(mesh, background=background, a=1., nsteps=20, scan=False, step_callback=step_callback)
        convergence = sum(shells)

    Parameters
    ----------
    positions : jax.Array
        Positions of all the particles of the box, of shape (N, 3), in Mpc/h, when the light cone crosses the shell. The box is centred on 0.
    zrange : tuple
        Redshifts of the two edges of the shell, in any order. The part of the shell behind the source plane does not contribute.
    zsource : float, default=0.35
        Redshift of the source plane.
    background : Background
        Background cosmology.
    boxsize : float, default=2000.
        Size of the periodic box, in Mpc/h.
    nside : int, default=1024
        HEALPix resolution of the map.
    observer : float, array, default=0.
        Position of the observer. Defaults to the box centre.
    nreplica : int, default=0
        Number of periodic images of the box to include on each side. With 0, the light cone must fit in the box:
        the map misses the particles beyond half the box size otherwise.

    Returns
    -------
    convergence : jax.Array
        HEALPix map, of shape ``(12 * nside**2,)``.
    """
    npix = jhp.nside2npix(nside)
    convergence = jnp.zeros(npix)
    if min(zrange) >= zsource:  # the shell is entirely behind the source plane
        return convergence
    # The redshift is clipped, rather than the distance, which is not defined at the infinite redshift a run starts from
    near, far, distance_source = (float(background.comoving_radial_distance(float(min(z, zsource)))) for z in [*sorted(zrange), zsource])

    def get_efficiency(distance):
        # Lensing efficiency W, in h/Mpc
        return 1.5 * background.Omega0_m / HUBBLE_DISTANCE**2 * distance * (1. - distance / distance_source) * (1. + background.redshift_at_distance(distance))

    distances = jnp.linspace(0., distance_source, 2048)  # W is interpolated at the particles
    efficiency = get_efficiency(distances)
    norm = boxsize**3 / positions.shape[0] / (4. * np.pi / npix)  # 1 / (mean density x solid angle of a pixel)
    observer = np.broadcast_to(np.asarray(observer, dtype='f8'), 3)
    for image in np.ndindex((2 * nreplica + 1,) * 3):
        shift = (np.array(image) - nreplica) * boxsize
        # Closest distance of this image of the box to the observer
        if np.linalg.norm(np.maximum(np.abs(shift - observer) - boxsize / 2., 0.)) < far:
            relative_positions = positions + jnp.asarray(shift - observer, dtype=positions.dtype)
            convergence = _add_particles(convergence, relative_positions, nside, near, far, distances, efficiency, norm)
    shell = jnp.linspace(near, far, 256)
    return convergence - jnp.trapezoid(get_efficiency(shell), shell)


# At the module level, so that its compilation is reused from one shell to the next
@partial(jax.jit, static_argnames=('nside',))
def _add_particles(convergence, positions, nside, near, far, distances, efficiency, norm):
    """Add to the map the particles between the distances ``near`` and ``far`` of the observer, which is at the origin, with their lensing weight."""
    distance = jnp.sqrt(jnp.sum(positions**2, axis=-1))
    inside = (distance >= near) & (distance < far) & (distance > 0.)
    distance = jnp.where(inside, distance, 1.)
    weight = jnp.where(inside, jnp.interp(distance, distances, efficiency) * norm / distance**2, 0.)
    pixel = jhp.vec2pix(nside, positions[..., 0], positions[..., 1], positions[..., 2])
    return convergence.at[pixel].add(weight.astype(convergence.dtype))
