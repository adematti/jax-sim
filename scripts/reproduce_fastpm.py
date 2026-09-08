r"""
Reproduce `FastPM <https://github.com/rainwoodman/fastpm-python>`_ with :mod:`jaxsim`.

The two codes are run from *the same* linear field, on the same particle grid, with the same force
kernels and the same time steps, and their particles are compared one by one --- not only through
summary statistics. What is being tested is the solver, so everything around it is matched exactly:

- **the background**. FastPM integrates a matter + :math:`\Lambda` growth, no radiation and no
  massive neutrinos (:class:`fastpm.background.MatterDominated` takes a single ``Om0``). A
  :mod:`cosmoprimo` cosmology with ``T_cmb = 0`` is exactly that, and the two :math:`D_{1}` then
  agree to 3e-8 --- checked by the script itself, before anything is run.
- **the force**. FastPM applies a spectral inverse Laplacian and a *fourth order* finite-difference
  gradient, :math:`(8 \sin w - \sin 2w) / 6`, which is :func:`jaxsim.kernels.gradient` with
  ``order=4``; it paints and reads with cic and deconvolves neither window. Hence
  ``gradient_order=4``, ``laplace_order=None``, ``resampler='cic'``, ``compensate=False``.
- **the time steps**. FastPM steps in the scale factor, :mod:`jaxsim` in the growth factor
  :math:`D_{1}`. Passing the FastPM stages as ``a=[...]`` with one step each makes the two schemes
  visit the very same times, so what is left between them is the scheme itself.

And that is the point: the two are *not* the same scheme. FastPM is kick-drift-kick with the force
at the end of the drift, :mod:`jaxsim` is drift-kick-drift with the force at mid-step, both with the
same FastPM kick coefficient (Eq. 3.16 of `Rampf, List & Hahn 2024
<https://arxiv.org/abs/2409.19049>`_) and one force evaluation per step. They agree to second order
in the step, so their difference is a truncation error which must fall as the steps are refined.
Running a range of ``--nsteps`` is what shows it.

Usage
-----
srun -n 1 --gpus-per-node=1 python scripts/reproduce_fastpm.py
srun -n 1 --gpus-per-node=1 python scripts/reproduce_fastpm.py --meshsize 256 --nsteps 1 2 5 10 20

``fastpm-python`` is pure python on top of ``pmesh``, ``pfft`` and ``mpsort``, all of which the
cosmodesi stack ships; it imports ``nbodykit`` for a single ``isinstance`` check, which
:func:`_import_fastpm` stands in for rather than pulling the whole package in.
"""

import os
import sys
import time
import types
import logging
import argparse
from pathlib import Path

import numpy as np
from jax import config
config.update('jax_enable_x64', bool(int(os.getenv('JAX_ENABLE_X64', '1'))))
import jax
from jax import numpy as jnp

from jaxpower import MeshAttrs, RealMeshField, ParticleField, BinMesh2SpectrumPoles, compute_mesh2_spectrum
from jaxsim import Background, SimAttrs, nbody, lpt, generate_grid_positions


logger = logging.getLogger('reproduce_fastpm')


def log(message):
    logger.info(message)


# FastPM's own test power spectrum: a smooth shape with a turnover, so that no Boltzmann code sits
# between the two solvers. Amplitude in (Mpc/h)^3, k in h/Mpc.
def power(k, kp=0.05):
    return 2.4e4 * (k / kp)**0.96 / (1. + (k / kp)**2)**2


def _import_fastpm(path=None):
    """Import :mod:`fastpm`, standing in for the one ``nbodykit`` symbol it type-checks against.

    ``fastpm.core`` does ``from nbodykit.cosmology import Cosmology`` for a single ``isinstance``,
    and the only attribute it ever reads off the cosmology is ``Om0`` --- everything else comes from
    its own :class:`fastpm.background.MatterDominated`. Installing nbodykit for that would drag in a
    stack that no longer builds; a two-line module does instead.
    """
    if path is None:
        path = Path(__file__).resolve().parent.parent.parent / 'fastpm-python'
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    if 'nbodykit.cosmology' not in sys.modules:
        module, cosmology = types.ModuleType('nbodykit'), types.ModuleType('nbodykit.cosmology')

        class Cosmology(object):
            """Everything FastPM asks of a cosmology."""
            def __init__(self, Om0):
                self.Om0 = float(Om0)

        cosmology.Cosmology = Cosmology
        module.cosmology = cosmology
        sys.modules['nbodykit'], sys.modules['nbodykit.cosmology'] = module, cosmology
    import fastpm.core
    return fastpm


def get_cosmology(Om0=0.3, Ob0=0.05, h=0.7):
    """The cosmology both codes run, as (cosmoprimo, fastpm) --- radiation-free, so that they match.

    FastPM's growth is matter + :math:`\\Lambda` only. ``T_cmb = 0`` switches off photons *and* the
    massless relics that come with them, leaving :math:`\\Omega_{r} = 0` and
    :math:`\\Omega_{\\Lambda} = 1 - \\Omega_{m}` --- exactly what FastPM integrates.
    """
    from cosmoprimo import Cosmology
    # engine is irrelevant here: the background ODE is the engine-independent one, and the power
    # spectrum is the analytic `power` above
    cosmo = Cosmology(engine='eisenstein_hu', Omega_cdm=Om0 - Ob0, Omega_b=Ob0, h=h,
                      T_cmb=0., N_ur=0., m_ncdm=[])
    fastpm = _import_fastpm()
    return cosmo, sys.modules['nbodykit.cosmology'].Cosmology(Om0=Om0)


def check_background(background, fastpm_cosmology, a):
    """Assert the two growth factors are the same function, and return the worst relative difference."""
    from fastpm.background import MatterDominated
    pt = MatterDominated(fastpm_cosmology.Om0, a=a, a_normalize=1.)
    z = 1. / np.asarray(a) - 1.
    growth = np.asarray(background.growth_factor(z))
    rate = np.asarray(background.growth_rate(z))
    dgrowth = np.max(np.abs(growth / np.array([pt.D1(aa) for aa in a]) - 1.))
    drate = np.max(np.abs(rate / np.array([pt.f1(aa) for aa in a]) - 1.))
    log('growth factor agrees to {:.1e}, growth rate to {:.1e}'.format(dgrowth, drate))
    assert dgrowth < 1e-6 and drate < 1e-6, 'the two backgrounds are not the same cosmology'
    return dgrowth, drate


def get_linear(meshsize, boxsize, seed=42, dtype='f8'):
    """Draw the linear field *with FastPM*, and hand the very same field to both codes.

    Returned as (fastpm complex field, jaxsim real mesh, particle grid). The field crosses over in
    *real* space, where there is no transform convention to get wrong: both codes hold
    :math:`\\delta_\\mathrm{lin}(x)` linearly extrapolated to :math:`a = 1`.
    """
    from pmesh.pm import ParticleMesh
    pm = ParticleMesh(BoxSize=float(boxsize), Nmesh=[int(meshsize)] * 3, dtype=dtype, resampler='cic')
    from fastpm.core import Solver
    solver = Solver(pm, get_cosmology()[1], B=1)
    linear = solver.linear(solver.whitenoise(int(seed)), lambda k: power(k))
    # boxcenter at half the box, so that jaxsim's grid is FastPM's [0, L) rather than [-L/2, L/2)
    mattrs = MeshAttrs(meshsize=int(meshsize), boxsize=float(boxsize), boxcenter=float(boxsize) / 2., dtype=dtype)
    mesh = RealMeshField(jnp.asarray(np.asarray(linear.c2r())), attrs=mattrs)
    log('linear field: sigma(delta) = {:.4f} (fastpm), {:.4f} (jaxsim)'.format(
        float(np.std(np.asarray(linear.c2r()))), float(jnp.std(mesh.value))))
    return pm, linear, mesh, mattrs


def get_grid(pm, mattrs):
    """FastPM's Lagrangian grid and jaxsim's, checked to be the same particles in the same order."""
    Q = pm.generate_uniform_particle_grid(shift=0.)
    positions = np.asarray(generate_grid_positions(mattrs))
    diff = np.max(np.abs(positions - Q))
    log('Lagrangian grids agree to {:.1e} Mpc/h'.format(diff))
    assert diff < 1e-6 * mattrs.boxsize.max(), 'the two particle grids are not in the same order'
    return Q, positions


def run_fastpm(pm, linear, Q, cosmology, a, a_init, order=2, B=1):
    """FastPM: 2LPT at ``a_init``, then leapfrog through the stages ``a``. Returns positions."""
    from fastpm.core import Solver, leapfrog
    solver = Solver(pm, cosmology, B=B)
    t0 = time.time()
    state = solver.lpt(linear, Q, a=a_init, order=order)
    lpt_positions = state.X.copy()
    stages = np.concatenate([[a_init], np.atleast_1d(a)])
    solver.nbody(state, leapfrog(stages))
    log('fastpm: {:d} stage(s) in {:.2f} s'.format(len(stages) - 1, time.time() - t0))
    return lpt_positions, state.X.copy()


def run_jaxsim(mesh, background, positions, a, a_init, order=2, B=1, dtype='f8'):
    """jaxsim, with every setting matched to FastPM's. Returns positions, LPT and evolved."""
    mattrs = mesh.attrs
    # fourth order finite-difference gradient and spectral Laplacian, cic, no window deconvolution
    simattrs = SimAttrs(mattrs=mattrs, resampler='cic', compensate=False,
                        gradient_order=4, laplace_order=None)
    a = np.atleast_1d(a)
    t0 = time.time()
    lpt_simattrs = simattrs
    lpt_positions = lpt(mesh, positions=positions, background=background, a=a_init,
                        order=order, with_velocity=False, simattrs=lpt_simattrs)[0]
    # FastPM solves the force on B times the particle grid, which is the scheme's own mesh
    if B != 1:
        simattrs = simattrs.clone(mattrs=mattrs.clone(meshsize=B * mattrs.meshsize))
    # the initial conditions at the LPT order asked for, matching FastPM's own, built here since
    # nbody makes only 2LPT ones of its own
    state = lpt(mesh, positions=positions, background=background, a=a_init, order=order,
                simattrs=lpt_simattrs)
    # one step per FastPM stage, so that both schemes visit the same times
    evolved = nbody(state, background=background, a=a, a_init=a_init,
                    nsteps=[1] * len(a), simattrs=simattrs, solver='fastpm')
    evolved = jax.block_until_ready(evolved)
    log('jaxsim: {:d} step(s) in {:.2f} s'.format(len(a), time.time() - t0))
    return np.asarray(lpt_positions), np.asarray(evolved[-1][0])


def compare_positions(positions, ref, boxsize, label=''):
    """Particle by particle, wrapping the periodic box. Returns (rms difference, rms displacement)."""
    diff = positions - ref
    diff -= np.round(diff / boxsize) * boxsize  # the box is periodic: a particle may have wrapped
    rms = float(np.std(diff))
    log('{}: rms difference {:.4f} Mpc/h, max {:.4f}'.format(label, rms, float(np.abs(diff).max())))
    return rms


def measure(positions, mattrs, kstep=0.01, resampler='tsc', interlacing=3):
    """Paint and measure, identically for both codes, so the estimator cancels in the comparison."""
    mesh = ParticleField(jnp.asarray(positions), attrs=mattrs).paint(
        resampler=resampler, interlacing=interlacing, compensate=True)
    return mesh / mesh.mean() - 1.


def spectra(meshes, mattrs, kstep=None, los='z'):
    """Auto and cross spectra of the two fields, and the derived transfer and correlation.

    ``kstep`` defaults to twice the fundamental: a bin narrower than :math:`2 \pi / L` can hold no
    mode at all, and an empty bin poisons the mean of whatever band it falls in.
    """
    if kstep is None:
        kstep = 2. * 2. * np.pi / float(mattrs.boxsize.max())
    bin = BinMesh2SpectrumPoles(mattrs, edges={'step': kstep}, ells=0)
    spectrum = lambda *fields: np.asarray(compute_mesh2_spectrum(*fields, bin=bin, los=los).get(0).value().real)
    meshes = [mesh.r2c() for mesh in meshes]
    k = np.asarray(bin.xavg)
    pk = [spectrum(mesh) for mesh in meshes]
    pkx = spectrum(*meshes)
    transfer = np.sqrt(pk[0] / pk[1])
    r = pkx / np.sqrt(pk[0] * pk[1])
    # a bin with no mode in it comes back non-finite: drop it rather than average it in
    good = np.isfinite(k) & np.isfinite(transfer) & np.isfinite(r)
    return k[good], [p[good] for p in pk], transfer[good], r[good]


def plot(results, mattrs, fn=None, dpi=200):
    """Against FastPM: the amplitude, the correlation, and how both converge with the step count."""
    from matplotlib import pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(6.5, 8.5), gridspec_kw={'hspace': 0.28})
    knyq = np.pi * mattrs.meshsize[0] / mattrs.boxsize[0]
    colors = plt.cm.viridis(np.linspace(0., 0.82, len(results)))
    for (nsteps, res), color in zip(results, colors):
        label = '{:d} step{}'.format(nsteps, 's' if nsteps > 1 else '')
        axes[0].plot(res['k'], res['transfer'] - 1., color=color, label=label)
        axes[1].plot(res['k'], 1. - res['r'], color=color, label=label)
    for ax in axes[:2]:
        ax.axvline(knyq, color='k', ls=':', lw=1.)
        ax.set_xscale('log')
        ax.set_xlabel(r'$k$ [$h/\mathrm{Mpc}$]')
        ax.grid(True, alpha=0.3)
    axes[0].axhline(0., color='k', lw=0.8)
    axes[0].set_ylabel(r'$\sqrt{P_\mathrm{jaxsim} / P_\mathrm{fastpm}} - 1$')
    axes[1].set_yscale('log')
    axes[1].set_ylabel(r'$1 - r$')
    axes[0].legend(fontsize=8, ncol=2)

    # the convergence itself: the two schemes differ by a truncation error, which must fall away
    nsteps = np.array([n for n, _ in results], dtype=float)
    relative = np.array([res['rms'] / res['displacement'] for _, res in results])
    axes[2].plot(nsteps, relative, 'o-', color='C0', label='rms difference / rms displacement')
    reference = relative[-1] * (nsteps[-1] / nsteps)**2
    axes[2].plot(nsteps, reference, 'k--', lw=1., label=r'$\propto n_\mathrm{steps}^{-2}$')
    axes[2].set_xscale('log')
    axes[2].set_yscale('log')
    axes[2].set_xlabel('number of steps')
    axes[2].set_ylabel('particle by particle')
    axes[2].grid(True, alpha=0.3)
    axes[2].legend(fontsize=8)

    axes[0].set_title('jaxsim against fastpm: same linear field, same grid, same kernels, same stages\n'
                      '{:d}$^3$ particles, {:.0f} Mpc/h (dotted: Nyquist)'.format(
                          int(mattrs.meshsize[0]), float(mattrs.boxsize[0])), fontsize=10)
    if fn is not None:
        Path(fn).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(fn, dpi=dpi, bbox_inches='tight')
        log('saved {}'.format(fn))
    return fig


if __name__ == '__main__':

    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(message)s', datefmt='%H:%M:%S')

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--meshsize', type=int, default=128, help='particles and force mesh per dimension')
    parser.add_argument('--boxsize', type=float, default=512., help='box size in Mpc/h')
    parser.add_argument('--nsteps', type=int, nargs='*', default=[1, 2, 5, 10], help='numbers of steps to compare at')
    parser.add_argument('--a-init', type=float, default=0.1, help='scale factor of the LPT initial conditions')
    parser.add_argument('--a', type=float, default=1., help='scale factor of the comparison')
    parser.add_argument('--order', type=int, default=2, help='LPT order of the initial conditions')
    parser.add_argument('--B', type=int, default=1, help='force mesh, in units of the particle grid')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--dtype', type=str, default='f8')
    parser.add_argument('--kstep', type=float, default=None, help='wavenumber bin width, default twice the fundamental')
    parser.add_argument('--output', type=str, default='_figures/reproduce_fastpm.png')
    args = parser.parse_args()

    cosmo, fastpm_cosmology = get_cosmology()
    background = Background(cosmo, mass='m')
    check_background(background, fastpm_cosmology, [args.a_init, 0.5, args.a])

    pm, linear, mesh, mattrs = get_linear(args.meshsize, args.boxsize, seed=args.seed, dtype=args.dtype)
    Q, positions = get_grid(pm, mattrs)
    positions = jnp.asarray(positions)

    # the initial conditions first: same LPT order, same field, so these must agree to round-off
    ref_lpt, _ = run_fastpm(pm, linear, Q, fastpm_cosmology, [args.a_init], args.a_init, order=args.order, B=args.B)
    lpt_positions, _ = run_jaxsim(mesh, background, positions, [args.a_init], args.a_init, order=args.order, B=args.B)
    compare_positions(ref_lpt, Q, args.boxsize, label='fastpm {:d}LPT displacement at a_init'.format(args.order))
    compare_positions(lpt_positions, ref_lpt, args.boxsize, label='{:d}LPT, jaxsim against fastpm'.format(args.order))

    results = []
    for nsteps in args.nsteps:
        # FastPM's stages, which jaxsim is then given one step at a time
        stages = np.linspace(args.a_init, args.a, nsteps + 1)[1:]
        log('--- {:d} step(s), a = {:.3f} to {:.3f} ---'.format(nsteps, args.a_init, args.a))
        _, ref = run_fastpm(pm, linear, Q, fastpm_cosmology, stages, args.a_init, order=args.order, B=args.B)
        _, evolved = run_jaxsim(mesh, background, positions, stages, args.a_init, order=args.order, B=args.B)
        rms = compare_positions(evolved, ref, args.boxsize, label='{:d} step(s), jaxsim against fastpm'.format(nsteps))
        # the scale that makes that number mean something is how far the particles have moved
        displacement = compare_positions(ref, Q, args.boxsize, label='{:d} step(s), fastpm displacement'.format(nsteps))
        k, pk, transfer, r = spectra([measure(p, mattrs) for p in (evolved, ref)], mattrs, kstep=args.kstep)
        low = k < 0.1
        log('{:d} step(s): transfer - 1 = {:+.2e} at k < 0.1, 1 - r = {:.2e}, rms / displacement = {:.4f}'.format(
            nsteps, float(np.mean(transfer[low]) - 1.), float(np.mean(1. - r[low])), rms / displacement))
        results.append((nsteps, dict(k=k, pk=pk, transfer=transfer, r=r, rms=rms, displacement=displacement)))

    plot(results, mattrs, fn=args.output)
