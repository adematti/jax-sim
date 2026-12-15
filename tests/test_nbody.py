from pathlib import Path

import numpy as np
import jax
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp

from jaxpower import MeshAttrs, BinMesh2SpectrumPoles, compute_mesh2_spectrum, compute_mesh2_spectrum_mean, generate_gaussian_mesh

from jaxsim import Background, SimAttrs, lpt, nbody, generate_grid_positions, unravel_grid, paint, alpha_bullfrog, alpha_fastpm

def make_cosmology(Omega_m=0.31, h=0.6736, **kwargs):
    """A cosmoprimo cosmology with the requested matter density, on a jax-native engine."""
    from cosmoprimo import Cosmology
    Omega_b = kwargs.pop('Omega_b', 0.05)
    return Cosmology(Omega_cdm=Omega_m - Omega_b, Omega_b=Omega_b, h=h, engine='eisenstein_hu', **kwargs)
from test_lpt import pk, pkvec, get_binned_spectrum, get_setup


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
        # the initial conditions read with the force's own resampler, hence built here
        state = lpt(eps * mesh, positions, background=background, a=0., order=2, **kwargs)
        sim = nbody(state, background=background, a=1., a_init=0., nsteps=1, solver='bullfrog',
                    mattrs=mattrs, **kwargs)[0]
        # Difference to 2LPT, relative to the second order displacement itself
        errors.append(np.std(sim - ref2) / np.std(ref2 - ref1))
        print('eps = {:.3f}: |bullfrog - 2LPT| / |2LPT - 1LPT| = {:.2e}'.format(eps, errors[-1]))
    errors = np.array(errors)
    assert np.all(errors < 0.1)
    assert np.all(np.diff(errors) < 0.)
    # A single BullFrog step is much closer to 2LPT than 1LPT is
    state = lpt(mesh, positions, background=background, a=0., order=2, **kwargs)
    sim = nbody(state, background=background, a=1., a_init=0., nsteps=1, solver='bullfrog',
                mattrs=mattrs, **kwargs)[0]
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
    # the Python loop donates the state, which must not eat the snapshots taken along the way
    for p1, p2 in zip(nbody(mesh, background=background, a=a, nsteps=6, solver='bullfrog', scan=False), particles):
        assert np.allclose(p1[0], p2[0], atol=1e-4)
    # Splitting the same number of steps at intermediate snapshots changes the steps, hence the result, but only slightly
    ref = nbody(mesh, background=background, a=1., nsteps=6, solver='bullfrog')[0]
    print('rms difference to a single 6-step run: {:.3f} Mpc/h, for a {:.3f} Mpc/h displacement'.format(
          np.std(particles[-1][0] - ref), displacements[-1]))
    assert np.std(particles[-1][0] - ref) < 0.15 * displacements[-1]


def test_fastpm():
    """FastPM runs, starting from a non-zero scale factor."""
    mattrs, mesh, background = get_setup(meshsize=32)
    positions = nbody(mesh, background=background, a=1., a_init=0.05, nsteps=5, solver='fastpm')[0]
    assert np.all(np.isfinite(positions))
    ref = nbody(mesh, background=background, a=1., a_init=0.05, nsteps=5, solver='bullfrog')[0]
    print('fastpm vs bullfrog: rms displacement difference {:.3f} Mpc/h'.format(np.std(positions - ref)))
    assert np.std(positions - ref) < 5.


def test_simattrs():
    """A scheme passed in is the scheme that runs, and the particle mesh's defaults fill in for none."""
    from jaxsim.nbody import _pm_defaults
    mattrs, mesh, background = get_setup(meshsize=32)
    run = lambda **kwargs: nbody(mesh, background=background, a=1., nsteps=2, solver='bullfrog', **kwargs)[0]
    # no scheme at all: the particle mesh's own defaults, which are not SimAttrs' bare ones
    assert _pm_defaults['resampler'] != SimAttrs().resampler
    assert np.allclose(run(), run(**_pm_defaults))
    # a scheme that is passed in wins --- it used to be silently overwritten by the signature
    simattrs = SimAttrs(resampler='pcs', compensate=True)
    assert np.allclose(run(simattrs=simattrs), run(resampler='pcs', compensate=True))
    assert not np.allclose(run(simattrs=simattrs), run())
    # and an explicit keyword still overrides the scheme it is passed alongside
    assert np.allclose(run(simattrs=simattrs, resampler='tsc'), run(resampler='tsc', compensate=True))


def test_displaced_input():
    """The initial conditions may be handed in already displaced, instead of built from the mesh."""
    from jaxsim.nbody import _pm_defaults
    mattrs, mesh, background = get_setup(meshsize=32)
    a_init, kwargs = 0.05, dict(background=background, a=1., nsteps=3, solver='fastpm')
    ref = nbody(mesh, a_init=a_init, **kwargs)[0]
    # the very initial conditions nbody would have built, built by the caller instead --- with the
    # scheme it would have used for each stage, the particle mesh's, and cic to read the displacement
    simattrs = SimAttrs(mattrs=mattrs, **_pm_defaults)
    state = lpt(mesh, background=background, a=a_init, order=2, simattrs=simattrs.clone(resampler='cic'))
    positions = nbody(state, a_init=a_init, simattrs=simattrs, **kwargs)[0]
    print('displaced input vs internal LPT: rms {:.2e} Mpc/h'.format(float(np.std(positions - ref))))
    assert np.allclose(positions, ref, atol=1e-4)


def test_unravel_grid():
    """Positions out of nbody go back to the grid they started on, indexed by Lagrangian node."""
    mattrs, mesh, background = get_setup(meshsize=32)
    meshsize = int(mattrs.meshsize[0])
    positions = nbody(mesh, background=background, a=1., nsteps=2, solver='bullfrog')[0]
    grid = unravel_grid(mattrs, positions)
    assert grid.shape == (meshsize,) * 3 + (3,)
    assert np.allclose(grid.reshape(-1, 3), positions)  # single device: the plain reshape agrees
    # the displacement field, which is what the shape is for
    displacement = grid - unravel_grid(mattrs, generate_grid_positions(mattrs))
    displacement -= np.round(displacement / mattrs.boxsize) * mattrs.boxsize
    print('rms displacement from the unravelled grid: {:.3f} Mpc/h'.format(float(np.std(displacement))))
    assert np.allclose(np.std(displacement), np.std(positions - generate_grid_positions(mattrs)), rtol=1e-6)
    # trailing shapes are carried through, and a scalar per particle has none
    assert unravel_grid(mattrs, positions[..., 0]).shape == (meshsize,) * 3
    assert unravel_grid(mattrs, positions, meshsize=meshsize).shape == grid.shape        # scalar, broadcast
    assert unravel_grid(mattrs, positions, meshsize=(meshsize,) * 3).shape == grid.shape  # or spelled out


def test_early_start():
    """FastPM from before the first node of the growth grid, a = 1 / 501: finite, and no jump across it."""
    mattrs, mesh, background = get_setup(meshsize=32)
    run = lambda a_init: nbody(mesh, background=background, a=1., a_init=a_init, nsteps=5, solver='fastpm')[0]
    amin = float(1. / (1. + background._growth_tables()[0][0]))
    ref = run(amin)
    for a_init in [1e-3, 1.5e-3]:
        positions = run(a_init)
        assert np.all(np.isfinite(positions))
        # starting earlier moves the answer, but only by the little the extra steps of growth carry
        diff = np.std(positions - ref)
        print('fastpm from a_init = {:.1e} vs from the first node: rms {:.3f} Mpc/h'.format(a_init, diff))
        assert diff < 1.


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
    ref = compute_mesh2_spectrum_mean(mattrs, theory=get_binned_spectrum(mattrs), bin=bin, los='x').get(0).value()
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
    test_simattrs()
    test_displaced_input()
    test_unravel_grid()
    test_early_start()
    test_jax()
    test_spectrum(plot=True)
    print('nbody tests passed')
