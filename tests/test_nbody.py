from pathlib import Path

import numpy as np
import jax
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp

from jaxpower import MeshAttrs, BinMesh2SpectrumPoles, compute_mesh2_spectrum, compute_mesh2_spectrum_mean, generate_gaussian_mesh

from jaxsim import Background, lpt, nbody, generate_grid_positions, paint, alpha_bullfrog, alpha_fastpm

def make_cosmology(Omega_m=0.31, h=0.6736, **kwargs):
    """A cosmoprimo cosmology with the requested matter density, on a jax-native engine."""
    from cosmoprimo import Cosmology
    Omega_b = kwargs.pop('Omega_b', 0.05)
    return Cosmology(Omega_cdm=Omega_m - Omega_b, Omega_b=Omega_b, h=h, engine='eisenstein_hu', **kwargs)
from test_lpt import pk, pkvec, get_setup


dirname = Path(__file__).parent / '_tests'


def get_lowk_setup(meshsize=64, boxsize=500., kcut=0.05, seed=42):
    """Initial conditions with power on large scales only, where the mesh is exact."""
    return get_setup(meshsize=meshsize, boxsize=boxsize, seed=seed, kcut=kcut)


def test_alpha():
    r"""
    Kick coefficients: sanity checks, and the vanishing step size limit.

    In an Einstein-de Sitter universe, the equation of motion in growth time reads
    :math:`d^{2} x / dD^{2} + (3 / 2D) dx / dD = (3 / 2D^{2}) F`, i.e.
    :math:`dv / dD = (3 / 2D) (F / D - v)`, so that both solvers must satisfy
    :math:`(1 - \alpha) / \Delta D \rightarrow 3 / 2D`.
    """
    background = Background(make_cosmology(Omega_m=0.31))
    for growth, dgrowth in [(0., 1.), (0.2, 0.1), (0.5, 0.05)]:
        alpha = alpha_bullfrog(background, growth, dgrowth)
        assert np.isfinite(alpha)
        print('bullfrog alpha(D1 = {:.2f}, dD1 = {:.2f}) = {:.4f}'.format(growth, dgrowth, alpha))
    for growth, dgrowth in [(0.2, 0.1), (0.5, 0.05)]:
        alpha = alpha_fastpm(background, growth, dgrowth)
        assert np.isfinite(alpha) and 0. < alpha < 1.
        print('fastpm alpha(D1 = {:.2f}, dD1 = {:.2f}) = {:.4f}'.format(growth, dgrowth, alpha))

    # an *exactly* Einstein-de Sitter universe: cosmoprimo keeps radiation and neutrinos otherwise,
    # and the limit below is then only reached to the per cent
    background = Background(make_cosmology(Omega_m=1., T_cmb=0., N_ur=0., m_ncdm=[]))
    dgrowth = 1e-5
    for growth in [0.2, 0.5, 0.9]:
        ref = 1.5 / growth
        for name, alpha_fun in [('bullfrog', alpha_bullfrog), ('fastpm', alpha_fastpm)]:
            alpha = alpha_fun(background, growth, dgrowth)
            print('{}: (1 - alpha) / dD1 = {:.6f} at D1 = {:.2f}, vs 3 / 2D1 = {:.6f}'.format(name, (1. - alpha) / dgrowth, growth, ref))
            assert np.allclose((1. - alpha) / dgrowth, ref, rtol=1e-3)


def test_bullfrog_is_2lpt():
    """
    A single BullFrog step from :math:`D_{1} = 0` reproduces 2LPT.

    The residual is one order higher in perturbation theory, so it must be a small fraction of the
    second order displacement itself, and decrease with the amplitude of the initial conditions ---
    down to the floor set by the accuracy of the mesh force (a few percent, see :func:`~test_lpt.test_force2`).
    """
    mattrs, mesh, background = get_lowk_setup()
    positions = generate_grid_positions(mattrs)
    kwargs = dict(resampler='pcs', compensate=True)
    errors = []
    epsilons = [1., 0.5, 0.25]
    for eps in epsilons:
        ref1 = lpt(eps * mesh, positions, background=background, a=1., order=1, **kwargs)[0]
        ref2 = lpt(eps * mesh, positions, background=background, a=1., order=2, **kwargs)[0]
        sim = nbody(eps * mesh, positions, background=background, a=1., a_init=0., nsteps=1, solver='bullfrog', lpt_resampler=kwargs['resampler'], **kwargs)[0]
        # Difference to 2LPT, relative to the second order displacement itself
        errors.append(np.std(sim - ref2) / np.std(ref2 - ref1))
        print('eps = {:.3f}: |bullfrog - 2LPT| / |2LPT - 1LPT| = {:.2e}'.format(eps, errors[-1]))
    errors = np.array(errors)
    assert np.all(errors < 0.1)
    assert np.all(np.diff(errors) < 0.)
    # A single BullFrog step is much closer to 2LPT than 1LPT is
    sim = nbody(mesh, positions, background=background, a=1., a_init=0., nsteps=1, solver='bullfrog', lpt_resampler=kwargs['resampler'], **kwargs)[0]
    ref1 = lpt(mesh, positions, background=background, a=1., order=1, **kwargs)[0]
    ref2 = lpt(mesh, positions, background=background, a=1., order=2, **kwargs)[0]
    assert np.std(sim - ref2) < 0.1 * np.std(sim - ref1)


def test_snapshots():
    """Snapshots at several scale factors."""
    mattrs, mesh, background = get_setup(meshsize=32)
    a = [0.4, 0.7, 1.]
    particles = nbody(mesh, background=background, a=a, nsteps=6, solver='bullfrog')
    assert len(particles) == len(a)
    positions = generate_grid_positions(mattrs)
    displacements = [np.std(p - positions) for p, _ in particles]
    print('rms displacement at a = {}: {}'.format(a, np.around(displacements, 3)))
    assert np.all(np.diff(displacements) > 0.)
    # A single output is returned as such
    ref = nbody(mesh, background=background, a=1., nsteps=2, solver='bullfrog')[0]
    assert np.allclose(nbody(mesh, background=background, a=[1.], nsteps=2, solver='bullfrog')[0][0], ref)
    # Splitting the same number of steps at intermediate snapshots changes the steps, hence the result, but only slightly
    ref = nbody(mesh, background=background, a=1., nsteps=6, solver='bullfrog')[0]
    print('rms difference to a single 6-step run: {:.3f} Mpc/h, for a {:.3f} Mpc/h displacement'.format(
          np.std(particles[-1][0] - ref), displacements[-1]))
    assert np.std(particles[-1][0] - ref) < 0.15 * displacements[-1]


def test_fastpm():
    """FastPM runs, starting from a non-zero scale factor."""
    mattrs, mesh, background = get_setup(meshsize=32)
    positions = nbody(mesh, background=background, a=1., a_init=0.05, nsteps=5, solver='fastpm', lpt_order=2)[0]
    assert np.all(np.isfinite(positions))
    ref = nbody(mesh, background=background, a=1., a_init=0.05, nsteps=5, solver='bullfrog', lpt_order=2)[0]
    print('fastpm vs bullfrog: rms displacement difference {:.3f} Mpc/h'.format(np.std(positions - ref)))
    assert np.std(positions - ref) < 5.


def test_jax():
    """The simulation is jit-able and differentiable."""
    mattrs, mesh, background = get_setup(meshsize=32)

    @jax.jit
    def displacement_variance(mesh, background):
        positions = nbody(mesh, background=background, a=1., nsteps=2)[0]
        return jnp.var(positions - generate_grid_positions(mattrs))

    value = displacement_variance(mesh, background)
    assert np.isfinite(value)
    grad = jax.grad(displacement_variance)(mesh, background)
    assert np.all(np.isfinite(grad.value)) and np.any(grad.value != 0.)


def test_spectrum(plot=False):
    """Non-linear power spectrum: LPT vs BullFrog, and convergence with the number of steps."""
    mattrs, mesh, background = get_setup(meshsize=128, boxsize=500.)
    bin = BinMesh2SpectrumPoles(mattrs, edges={'step': 0.01}, ells=0)

    def spectrum(particles):
        painted = paint(particles[0], mattrs, resampler='tsc', interlacing=3, compensate=True)
        painted = painted / painted.mean() - 1.
        # No shot noise subtraction: particles start on a regular grid, hence are far from Poisson
        return compute_mesh2_spectrum(painted, bin=bin, los='x')

    spectra = {}
    for order in [1, 2]:
        spectra['{:d}LPT'.format(order)] = spectrum(lpt(mesh, background=background, a=1., order=order))
    for nsteps in [1, 5, 20]:
        spectra['bullfrog {:d}'.format(nsteps)] = spectrum(nbody(mesh, background=background, a=1., nsteps=nsteps))

    # Bin-averaged linear power spectrum, the fair reference for a measurement
    k = spectra['1LPT'].get(0).coords('k')
    ref = compute_mesh2_spectrum_mean(mattrs, theory=pkvec, bin=bin, los='x').get(0).value()
    value = lambda name: spectra[name].get(0).value() / ref
    low, high = (k > 0.005) & (k < 0.05), (k > 0.1) & (k < 0.3)
    for name in spectra:
        print('{}: P / Plin = {:.4f} for k < 0.05, {:.4f} for 0.1 < k < 0.3'.format(
              name, np.mean(value(name)[low]), np.mean(value(name)[high])))
        # Linear on large scales
        assert np.allclose(value(name)[low], 1., atol=0.05)

    # Zel'dovich smears the small-scale power away rather than growing it, and second order
    # recovers only part of that: at this amplitude the shell crossing LPT cannot follow dominates
    assert np.mean(value('1LPT')[high]) < 1.
    assert np.mean(value('2LPT')[high]) > np.mean(value('1LPT')[high])
    # the particle mesh, integrating the dynamics, is the one that grows power there
    assert np.mean(value('bullfrog 20')[high]) > 1.05
    assert np.mean(value('bullfrog 20')[high]) > np.mean(value('2LPT')[high])
    # The number of steps only mildly changes the answer, at this resolution
    assert np.allclose(value('bullfrog 5')[high] / value('bullfrog 20')[high], 1., atol=0.05)

    if plot:
        from matplotlib import pyplot as plt
        fig, lax = plt.subplots(2, 1, sharex=True, figsize=(6, 6), gridspec_kw={'height_ratios': [3, 2]})
        lax[0].loglog(k, ref, color='k', ls='--', label='linear')
        for name in spectra:
            lax[0].loglog(k, spectra[name].get(0).value(), label=name)
            lax[1].semilogx(k, value(name) - 1., label=name)
        lax[0].set_ylim(0.5 * ref[ref > 0.].min(), 2. * ref.max())
        lax[0].legend(fontsize=9)
        lax[0].set_ylabel(r'$P(k)$ [$(\mathrm{Mpc}/h)^3$]')
        lax[1].set_ylabel(r'$P / P_{\rm lin} - 1$')
        lax[1].set_xlabel(r'$k$ [$h/\mathrm{Mpc}$]')
        lax[1].set_ylim(-0.2, 1.)
        lax[1].axhline(0., color='k', ls='--')
        dirname.mkdir(parents=True, exist_ok=True)
        fig.savefig(dirname / 'nbody_spectrum.png', dpi=150, bbox_inches='tight')
        plt.close(fig)


if __name__ == '__main__':

    test_alpha()
    test_bullfrog_is_2lpt()
    test_snapshots()
    test_fastpm()
    test_jax()
    test_spectrum(plot=True)
    print('nbody tests passed')
