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

the last term removing the mean density. The sum is accumulated *during* the run: between two steps
the particles that fall in the shell the light cone has swept are added to the map, so nothing has to
be stored, and each particle is used at the time it is actually seen.
"""

import numpy as np
import jax
from jax import numpy as jnp

import jax_healpy as jhp


HUBBLE_DISTANCE = 2997.92458  # c / H0, in Mpc/h


class ConvergenceMap(object):
    r"""
    A full-sky convergence map, filled shell by shell as a simulation steps.

    Parameters
    ----------
    nside : int
        HEALPix resolution of the map.
    background : Background
        Provides the comoving distance, its inverse, and :math:`\Omega_\mathrm{m}`.
    z_source : float
        Redshift of the source plane.
    boxsize : float
        Size of the (periodic) box, in Mpc/h.
    nparticles : int
        Number of particles in the box, which sets the mean density.
    observer : array, default=None
        Where the observer sits, in the box coordinates. Defaults to the box centre.
    nreplica : int, default=0
        Periodic images of the box to include on each side. Zero keeps the light cone inside the box,
        which requires ``chi_source`` below half the box; the map is otherwise incomplete at large
        distance, which :meth:`report` checks.
    """
    def __init__(self, nside: int, background=None, z_source: float=0.35, boxsize: float=2000.,
                 nparticles: int=None, observer=None, nreplica: int=0, dtype='f8'):
        self.nside = int(nside)
        self.npix = jhp.nside2npix(self.nside)
        self.background = background
        self.z_source = float(z_source)
        self.chi_source = float(background.comoving_radial_distance(self.z_source))
        self.boxsize = float(boxsize)
        self.nparticles = int(nparticles)
        self.observer = np.zeros(3) if observer is None else np.asarray(observer)
        self.nreplica = int(nreplica)
        self.dtype = dtype
        self.map = jnp.zeros(self.npix, dtype=dtype)
        self.nadded = 0

    @property
    def mean_density(self):
        """Mean number density of particles, in (h/Mpc)^3."""
        return self.nparticles / self.boxsize**3

    @property
    def pixel_area(self):
        """Solid angle of a pixel, in steradians."""
        return 4. * np.pi / self.npix

    def kernel(self, chi):
        r"""Lensing efficiency :math:`W(\chi)`, in :math:`(\mathrm{Mpc}/h)^{-1}`."""
        a = 1. / (1. + self.background.redshift_at_distance(chi))
        return 1.5 * self.background.Omega0_m / HUBBLE_DISTANCE**2 * chi * (self.chi_source - chi) / (self.chi_source * a)

    def mean_convergence(self, steps: int=4096):
        r"""The subtraction term :math:`\int_{0}^{\chi_{s}} W d\chi`, which the mean density gives."""
        chi = jnp.linspace(0., self.chi_source, steps)
        return jnp.trapezoid(jnp.where(chi > 0., self.kernel(jnp.where(chi > 0., chi, 1.)), 0.), chi)

    def accumulate(self, positions, z_start, z_end):
        """
        Add the particles the light cone has swept between two redshifts.

        Positions are those of the *end* of the step: within a step the light cone moves by much less
        than the shell is thick, so they are taken as they are.
        """
        chi_far = float(self.background.comoving_radial_distance(max(z_start, z_end)))
        chi_near = float(self.background.comoving_radial_distance(min(z_start, z_end)))
        if chi_near >= self.chi_source:  # the shell is entirely behind the source plane
            return self
        chi_far = min(chi_far, self.chi_source)
        self.map = _accumulate(self.map, positions, self.nside, jnp.asarray(self.observer, dtype=positions.dtype),
                               self.boxsize, self.nreplica, chi_near, chi_far,
                               self._weight_table(), 1. / (self.mean_density * self.pixel_area))
        self.nadded += 1
        return self

    def _weight_table(self, steps: int=2048):
        """The kernel on a distance grid, to be interpolated inside the jitted accumulation."""
        chi = jnp.linspace(0., self.chi_source, steps)
        return chi, jnp.where(chi > 0., self.kernel(jnp.where(chi > 0., chi, 1.)), 0.)

    def value(self):
        """The convergence map, with the mean density removed."""
        return self.map - self.mean_convergence()

    def report(self):
        """A line on how well the light cone was covered, and what the map looks like."""
        kappa = np.asarray(self.value())
        empty = np.mean(kappa == -float(self.mean_convergence()))
        return ('nside {:d}, z_source {:.2f} (chi = {:.0f} Mpc/h), {:d} shells: '
                'mean {:+.2e}, rms {:.4f}, {:.1%} of pixels empty').format(
                self.nside, self.z_source, self.chi_source, self.nadded, kappa.mean(), kappa.std(), empty)


def _accumulate(kmap, positions, nside, observer, boxsize, nreplica, chi_near, chi_far, weights, norm):
    """Scatter one shell of particles into the map, over the periodic images that can reach it."""
    chi_grid, kernel_grid = weights
    shifts = np.arange(-nreplica, nreplica + 1) * boxsize
    for ix in shifts:
        for iy in shifts:
            for iz in shifts:
                offset = jnp.asarray([ix, iy, iz], dtype=positions.dtype)
                # the closest this image can come to the observer, to skip the ones that cannot reach
                corner = np.abs(np.array([ix, iy, iz])) - boxsize / 2.
                if np.sqrt(np.sum(np.maximum(corner, 0.)**2)) > chi_far:
                    continue
                kmap = _accumulate_one(kmap, positions + offset, nside, observer, chi_near, chi_far,
                                       chi_grid, kernel_grid, norm)
    return kmap


@jax.jit
def _accumulate_one(kmap, positions, nside, observer, chi_near, chi_far, chi_grid, kernel_grid, norm):
    """One image: pixel index and weight per particle, scattered into the map."""
    relative = positions - observer
    chi = jnp.sqrt(jnp.sum(relative**2, axis=-1))
    inside = (chi >= chi_near) & (chi < chi_far) & (chi > 0.)
    safe = jnp.where(inside, chi, 1.)
    weight = jnp.where(inside, jnp.interp(safe, chi_grid, kernel_grid) * norm / safe**2, 0.)
    pixel = jhp.vec2pix(nside, relative[..., 0], relative[..., 1], relative[..., 2])
    return kmap.at[pixel].add(weight.astype(kmap.dtype))


_accumulate_one = jax.jit(_accumulate_one.__wrapped__, static_argnames=('nside',))
