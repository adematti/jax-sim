"""
Compare the power spectrum of LPT and particle-mesh simulations to linear theory.

Usage
-----
srun -n 1 --gpus-per-node=4 python scripts/compare_spectra.py --meshsize 256 --boxsize 500 --output $SCRATCH/jax-sim/scripts/spectra.png
"""

import argparse
from pathlib import Path

import numpy as np
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp

from jaxpower import MeshAttrs, BinMesh2SpectrumPoles, compute_mesh2_spectrum, compute_mesh2_spectrum_mean, generate_gaussian_mesh

from jaxsim import Background, lpt, nbody


def make_cosmology(Omega_m=0.31, h=0.6736, **kwargs):
    """A cosmoprimo cosmology with the requested matter density, on a jax-native engine."""
    from cosmoprimo import Cosmology
    Omega_b = kwargs.pop('Omega_b', 0.05)
    return Cosmology(Omega_cdm=Omega_m - Omega_b, Omega_b=Omega_b, h=h, engine='eisenstein_hu', **kwargs)


def get_pk(cosmo=None, z: float=0., krange=(1e-5, 1e2), size: int=2048):
    """
    Linear power spectrum of a :mod:`cosmoprimo` cosmology, from the Eisenstein & Hu transfer function.

    Tabulated once and interpolated in log-log, so that what comes back is a jax-traceable callable:
    cosmoprimo's own interpolator falls back to scipy when the cosmological parameters are plain
    floats, and could not be evaluated on a traced wavevector.
    """
    if cosmo is None:
        cosmo = make_cosmology()
    k = np.geomspace(*krange, size)
    values = np.asarray(cosmo.get_fourier().pk_interpolator().to_1d(z=z)(k))
    logk, logpk = np.log(k), np.log(values)

    def pk(k):
        # zero at k = 0, which the log would send off the table --- and which carries no power anyway
        nonzero = k > 0.
        return jnp.where(nonzero, jnp.exp(jnp.interp(jnp.log(jnp.where(nonzero, k, 1.)), logk, logpk)), 0.)

    return pk


pk = get_pk()


def pkvec(kvec):
    return pk(jnp.sqrt(sum(kk**2 for kk in kvec)))


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--meshsize', type=int, default=256, help='number of mesh cells (and particles) per dimension')
    parser.add_argument('--boxsize', type=float, default=500., help='box size in Mpc/h')
    parser.add_argument('--a', type=float, default=1., help='output scale factor')
    parser.add_argument('--seed', type=int, default=42, help='random seed of the initial conditions')
    parser.add_argument('--output', type=str, default='spectra.png', help='output figure')
    args = parser.parse_args()

    mattrs = MeshAttrs(meshsize=args.meshsize, boxsize=args.boxsize)
    background = Background(make_cosmology(Omega_m=0.31, h=0.6736))
    mesh = generate_gaussian_mesh(mattrs, pkvec, seed=args.seed, unitary_amplitude=True)
    bin = BinMesh2SpectrumPoles(mattrs, edges={'step': 0.01}, ells=0)

    def spectrum(particles):
        painted = particles.paint(resampler='tsc', interlacing=3, compensate=True)
        painted = painted / painted.mean() - 1.
        return np.asarray(compute_mesh2_spectrum(painted, bin=bin, los='x').get(0).value())

    spectra = {}
    for order in [1, 2]:
        spectra['{:d}LPT'.format(order)] = spectrum(lpt(mesh, background=background, a=args.a, order=order)[0])
    for solver in ['bullfrog', 'fastpm']:
        for nsteps in [5, 20]:
            # FastPM is only first order accurate, hence must be started at a non-zero scale factor
            a_init = 0. if solver == 'bullfrog' else 0.05
            positions = nbody(mesh, background=background, a=args.a, a_init=a_init, nsteps=nsteps, solver=solver)[0]
            spectra['{} {:d}'.format(solver, nsteps)] = spectrum(positions)

    k = np.asarray(bin.xavg)
    growth = background.growth_factor(args.a)
    # the theory in bins, one around each distinct wavenumber norm of the mesh: the mean of the power spectrum on the mesh modes
    knorms = np.unique(np.sqrt(sum(np.asarray(kaxis)**2 for kaxis in mattrs.kcoords(sparse=True))))
    kedges = np.concatenate([[0.], (knorms[:-1] + knorms[1:]) / 2., [2. * knorms[-1]]])
    ref = growth**2 * np.asarray(compute_mesh2_spectrum_mean(mattrs, theory=(kedges, [np.asarray(pk(knorms))]), bin=bin, los='x').get(0).value())

    print('P / Plin at k = ' + ' '.join('{:6.2f}'.format(kk) for kk in [0.05, 0.1, 0.2, 0.4]))
    idx = [np.argmin(np.abs(k - kk)) for kk in [0.05, 0.1, 0.2, 0.4]]
    for name, value in spectra.items():
        print('{:14s} ' .format(name) + ' '.join('{:6.3f}'.format(value[i] / ref[i]) for i in idx))

    from matplotlib import pyplot as plt
    fig, lax = plt.subplots(2, 1, sharex=True, figsize=(6, 7), gridspec_kw={'height_ratios': [3, 2]})
    lax[0].loglog(k, ref, color='k', ls='--', label='linear')
    for name, value in spectra.items():
        lax[0].loglog(k, value, label=name)
        lax[1].semilogx(k, value / ref - 1.)
    lax[0].set_ylim(0.5 * ref[ref > 0.].min(), 2. * ref.max())
    lax[0].legend(fontsize=9)
    lax[0].set_ylabel(r'$P(k)$ [$(\mathrm{Mpc}/h)^3$]')
    lax[0].set_title(r'${:d}^3$ particles, ${:.0f} \; \mathrm{{Mpc}}/h$ box, $a = {:.2f}$'.format(args.meshsize, args.boxsize, args.a))
    lax[1].set_ylabel(r'$P / P_{\rm lin} - 1$')
    lax[1].set_xlabel(r'$k$ [$h/\mathrm{Mpc}$]')
    lax[1].axhline(0., color='k', ls='--')
    lax[1].set_ylim(-0.2, 1.5)
    for ax in lax: ax.grid(True, alpha=0.3)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches='tight')
    print('Saved {}'.format(output))
