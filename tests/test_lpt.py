from pathlib import Path

import numpy as np
import jax
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp

from jaxpower import MeshAttrs, RealMeshField, BinMesh2SpectrumPoles, compute_mesh2_spectrum, compute_mesh2_spectrum_mean, generate_gaussian_mesh

from jaxsim import (Background, lpt, kernels, generate_grid_positions, compute_forces, compute_potential,
                      compute_lpt2_source, compute_lpt_displacements, paint)
def make_cosmology(Omega_m=0.31, h=0.6736, **kwargs):
    """A cosmoprimo cosmology with the requested matter density, on a jax-native engine."""
    from cosmoprimo import Cosmology
    Omega_b = kwargs.pop('Omega_b', 0.05)
    return Cosmology(Omega_cdm=Omega_m - Omega_b, Omega_b=Omega_b, h=h, engine='eisenstein_hu', **kwargs)


dirname = Path(__file__).parent / '_tests'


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


def get_setup(meshsize=64, boxsize=1000., seed=42, kcut=None, **kwargs):
    """
    Return mesh attributes, a Gaussian linear density contrast at :math:`a = 1`, and a background cosmology.

    With ``kcut``, the initial power is cut above ``kcut``: the mesh is then free of Nyquist modes,
    on which spectral derivatives are ill-defined, and painting windows are close to 1,
    which makes exact (perturbative) comparisons possible.
    """
    mattrs = MeshAttrs(meshsize=meshsize, boxsize=boxsize, **kwargs)
    power = pkvec
    if kcut is not None:
        power = lambda kvec: jnp.where(jnp.sqrt(sum(kk**2 for kk in kvec)) < kcut, pkvec(kvec), 0.)
    mesh = generate_gaussian_mesh(mattrs, power, seed=seed, unitary_amplitude=True)
    background = Background(make_cosmology(Omega_m=0.31, h=0.6736))
    return mattrs, mesh, background


def to_mesh(values, mattrs):
    """Reshape a per-particle array, on the grid, back to a mesh."""
    return RealMeshField(values.reshape(tuple(mattrs.meshsize)), attrs=mattrs)


def test_forces():
    """The divergence of the first order displacement is minus the density contrast."""
    # Cut the initial power below the Nyquist frequency, where spectral derivatives are set to zero
    mattrs, mesh, _ = get_setup(meshsize=32, kcut=0.05)
    positions = generate_grid_positions(mattrs)
    psi1 = compute_forces(mesh, positions, resampler='ngp')
    div = 0.
    for axis in range(3):
        div = div + to_mesh(psi1[..., axis], mattrs).r2c().apply(kernels.gradient(axis, cellsize=mattrs.cellsize))
    assert np.allclose(div.c2r().value, -mesh.value, atol=1e-9 * mesh.value.std())

    # Finite-difference kernels only approximate the spectral ones, and converge on large scales
    mattrs, mesh, _ = get_setup(meshsize=32, kcut=0.02)
    positions = generate_grid_positions(mattrs)
    psi1 = compute_forces(mesh, positions, resampler='ngp')
    for order in [2, 4]:
        psi1_fd = compute_forces(mesh, positions, resampler='ngp', gradient_order=order, laplace_order=order)
        print('order {:d}: max. relative difference to the spectral displacement {:.2e}'.format(
              order, np.max(np.abs(psi1_fd - psi1)) / np.std(psi1)))
        assert np.allclose(psi1_fd, psi1, rtol=0.05, atol=0.05 * np.std(psi1))


def test_kernels():
    """Finite-difference kernels converge to the spectral ones on large scales."""
    mattrs = MeshAttrs(meshsize=64, boxsize=1000.)
    cellsize = mattrs.cellsize
    ones = mattrs.create(kind='complex', fill=1.)
    knorm = np.sqrt(sum(kk**2 for kk in mattrs.kcoords(kind='wavenumber', sparse=True)))
    low = knorm < mattrs.knyq.min() / 5.
    for order in [2, 4]:
        for axis in range(3):
            ref = ones.apply(kernels.gradient(axis, cellsize=cellsize)).value
            value = ones.apply(kernels.gradient(axis, order=order, cellsize=cellsize)).value
            assert np.allclose(value[low], ref[low], rtol=0.05, atol=0.05 * np.abs(ref[low]).max())
        ref = ones.apply(kernels.laplace(cellsize=cellsize)).value
        value = ones.apply(kernels.laplace(order=order, cellsize=cellsize)).value
        assert np.allclose(value[low], ref[low], rtol=0.05, atol=0.05 * np.abs(ref[low]).max())
    # The inverse Laplace kernel is the inverse of the Laplace one, except at k = 0
    for order in [None, 2, 4]:
        value = ones.apply(kernels.laplace(order=order, cellsize=cellsize)).apply(kernels.invlaplace(order=order, cellsize=cellsize)).value
        assert np.allclose(value[knorm > 0.], 1.)
        assert np.allclose(value[knorm == 0.], 0.)


def test_lpt2_source():
    """Second order source against a direct computation of the Hessian trace terms."""
    mattrs, mesh, _ = get_setup(meshsize=32, kcut=0.05)
    source = compute_lpt2_source(mesh)

    potential = compute_potential(mesh)
    cellsize = mattrs.cellsize
    hess = [[potential.apply(kernels.hessian(i, j, cellsize=cellsize)).c2r().value
             for j in range(3)] for i in range(3)]
    hess = np.array(hess)
    trace = sum(hess[i, i] for i in range(3))
    trace2 = sum(hess[i, j] * hess[j, i] for i in range(3) for j in range(3))
    ref = 0.5 * (trace**2 - trace2)
    assert np.allclose(source.value, ref, rtol=1e-10, atol=1e-10 * np.std(ref))

    # The trace of the Hessian is the density contrast itself
    assert np.allclose(trace, mesh.value, atol=1e-9 * mesh.value.std())


def test_force2():
    r"""
    Second order response of the mesh force to a first order displacement.

    Displacing particles by :math:`\lambda \Psi^{(1)}`, the force they feel reads
    :math:`F = \lambda \Psi^{(1)} - \lambda^{2} \Psi^{(2)} + \mathcal{O}(\lambda^{3})`.
    The coefficient :math:`-1` follows from the growth-time equation of motion
    :math:`x^{\prime\prime} + (3 / 2D) x^{\prime} = (3 / 2D^{2}) F` and its second order
    solution :math:`D_{2} = -3/7 D_{1}^{2}`; it is what makes a single BullFrog step exact at second order.
    """
    mattrs, mesh, _ = get_setup(meshsize=64, boxsize=500., kcut=0.05)
    positions = generate_grid_positions(mattrs)
    # PCS painting and reading, with both windows deconvolved, is required to resolve
    # the second order force to the percent level
    kwargs = dict(resampler='pcs', compensate=True)
    psi1, psi2 = compute_lpt_displacements(mesh, positions, order=2, **kwargs)
    for lam in [0.4, 0.2]:
        pos = positions + lam * psi1
        force2 = (compute_forces(pos, pos, mattrs=mattrs, **kwargs) - lam * psi1) / lam**2
        coeff = np.sum(force2 * psi2) / np.sum(psi2**2)
        residual = np.std(force2 - coeff * psi2) / np.std(force2)
        print('lambda = {:.2f}: force2 = {:.4f} Psi2 (expected -1), residual {:.1%}'.format(lam, coeff, residual))
        assert np.allclose(coeff, -1., rtol=0.05)
        assert residual < 0.1


def test_growth_scaling():
    """First order displacement scales as D1, second order as D2."""
    mattrs, mesh, background = get_setup(meshsize=32)
    positions = generate_grid_positions(mattrs)
    psi1, psi2 = compute_lpt_displacements(mesh, positions, order=2, resampler='ngp')
    for a in [0.3, 0.7, 1.]:
        z = 1. / a - 1.
        displaced, _ = lpt(mesh, positions, background=background, a=a, order=1, resampler='ngp')
        assert np.allclose(displaced - positions, background.growth_factor(z) * psi1)
        displaced, velocities = lpt(mesh, positions, background=background, a=a, order=2, resampler='ngp')
        ref = background.growth_factor(z) * psi1 + background.growth_factor(z, order=2) * psi2
        assert np.allclose(displaced - positions, ref)
        assert np.allclose(velocities, psi1 + background.dgrowth_dgrowth(z, order=2) * psi2)


def test_zeldovich_spectrum(plot=False):
    """On large scales, the Zel'dovich (and 2LPT) power spectrum matches the linear one."""
    mattrs, mesh, background = get_setup(meshsize=128, boxsize=2000.)
    bin = BinMesh2SpectrumPoles(mattrs, edges={'step': 0.005}, ells=0)

    def spectrum(particles):
        mesh = paint(particles[0], mattrs, resampler='tsc', interlacing=3, compensate=True)
        mesh = mesh / mesh.mean() - 1.
        # No shot noise subtraction: particles start on a regular grid, hence are far from Poisson
        return compute_mesh2_spectrum(mesh, bin=bin, los='x')

    spectra = {order: spectrum(lpt(mesh, background=background, a=1., order=order, resampler='ngp')) for order in [1, 2]}
    # Bin-averaged linear power spectrum, the fair reference for a measurement
    k = spectra[1].get(0).coords('k')
    ref = compute_mesh2_spectrum_mean(mattrs, theory=pkvec, bin=bin, los='x').get(0).value()
    for order, spec in spectra.items():
        ratio = spec.get(0).value() / ref
        low = (k > 0.005) & (k < 0.05)
        print('order {:d}: P / Plin = {:.4f} +- {:.4f} for k < 0.05'.format(order, np.mean(ratio[low]), np.std(ratio[low])))
        assert np.allclose(ratio[low], 1., atol=0.05)

    if plot:
        from matplotlib import pyplot as plt
        fig, lax = plt.subplots(2, 1, sharex=True, figsize=(5, 5), gridspec_kw={'height_ratios': [3, 2]})
        lax[0].loglog(k, ref, color='k', ls='--', label='linear')
        for order, spec in spectra.items():
            lax[0].loglog(k, spec.get(0).value(), label='{:d}LPT'.format(order))
            lax[1].plot(k, spec.get(0).value() / ref - 1., label='{:d}LPT'.format(order))
        lax[0].set_ylim(0.5 * ref[ref > 0.].min(), 2. * ref.max())
        lax[0].legend()
        lax[0].set_ylabel(r'$P(k)$ [$(\mathrm{Mpc}/h)^3$]')
        lax[1].set_ylabel(r'$P / P_{\rm lin} - 1$')
        lax[1].set_xlabel(r'$k$ [$h/\mathrm{Mpc}$]')
        lax[1].set_ylim(-0.5, 0.5)
        lax[1].axhline(0., color='k', ls='--')
        dirname.mkdir(parents=True, exist_ok=True)
        fig.savefig(dirname / 'lpt_spectrum.png', dpi=150, bbox_inches='tight')
        plt.close(fig)


def test_alpt():
    """Augmented LPT: limits, and consistency with 2LPT and the Zel'dovich approximation."""
    from jaxsim import alpt, compute_sc_delta
    mattrs, mesh, background = get_setup(meshsize=64, boxsize=500.)
    positions = generate_grid_positions(mattrs)
    a = 1.

    # Zero smoothing: the Gaussian filter is 1 everywhere, ALPT is exactly 2LPT
    ref_positions, ref_velocities = lpt(mesh, positions, background=background, a=a, order=2)
    displaced, velocities = alpt(mesh, positions, background=background, a=a, order=2, smoothing=0.)
    assert np.allclose(displaced, ref_positions)
    assert np.allclose(velocities, ref_velocities)

    # Spherical collapse is Zel'dovich at linear order, so ALPT is 1LPT for vanishing amplitude
    ref1 = lambda eps: lpt(eps * mesh, positions, background=background, a=a, order=1)[0]
    errors = []
    for eps in [0.1, 0.05]:
        displaced = alpt(eps * mesh, positions, background=background, a=a, order=1, smoothing=4.)[0]
        errors.append(np.std(displaced - ref1(eps)) / np.std(ref1(eps) - positions))
    print('|ALPT - 1LPT| / |1LPT| = {:.2e}, {:.2e} for eps = 0.1, 0.05'.format(*errors))
    assert errors[0] / errors[1] > 1.5  # the difference is second order

    # The spherical collapse source saturates at collapse, and is linear at low amplitude
    delta = mesh.clone(value=jnp.linspace(-3., 3., mesh.size).reshape(mesh.shape))
    sc = compute_sc_delta(delta, regularize=False)
    assert np.all(sc.value <= 3.) and np.all(np.isfinite(sc.value))
    assert np.all(sc.value[delta.value >= 1.5] == 3.)
    small = np.abs(delta.value) < 1e-3
    assert np.allclose(sc.value[small], delta.value[small], rtol=1e-3)
    # And its derivative matches finite differences
    eps = 1e-5
    ref = (compute_sc_delta(delta + eps, regularize=False).value - compute_sc_delta(delta - eps, regularize=False).value) / (2. * eps)
    mask = delta.value < 1.4
    assert np.allclose(compute_sc_delta(delta, derivative=True, regularize=False).value[mask], ref[mask], rtol=1e-4)
    # Regularization can only add collapsed cells
    reg = compute_sc_delta(delta, regularize=True)
    assert np.all(reg.value >= sc.value)


def test_rsd():
    """Redshift-space distortions and velocity conversions."""
    from jaxsim import rsd_positions, velocity_to_peculiar
    mattrs, mesh, background = get_setup(meshsize=32)
    a = 0.7
    displaced, velocities = lpt(mesh, background=background, a=a, order=2)
    z = 1. / a - 1.
    growth = background.growth_factor(z) * background.growth_rate(z)
    for los in ['x', 'y', 'z', [0., 0., 1.]]:
        positions = rsd_positions(displaced, velocities, background=background, a=a, los=los)
        axis = 'xyz'.index(los) if isinstance(los, str) else 2
        ref = displaced.at[:, axis].add(growth * velocities[:, axis])
        assert np.allclose(positions, ref)
    positions = rsd_positions(displaced, velocities, attrs=mattrs, background=background, a=a, los='local')
    assert np.all(np.isfinite(positions))
    # Peculiar velocities, in km / s
    velocities = velocity_to_peculiar(velocities, background=background, a=a)
    print('rms peculiar velocity at a = {:.1f}: {:.0f} km / s'.format(a, np.std(velocities)))
    assert 10. < np.std(velocities) < 1000.


def test_jax():
    """LPT is jit-able and differentiable."""
    mattrs, mesh, background = get_setup(meshsize=32)

    @jax.jit
    def displacement_variance(mesh, background):
        displaced = lpt(mesh, background=background, a=0.5, order=2)[0]
        return jnp.var(displaced - generate_grid_positions(mattrs))

    value = displacement_variance(mesh, background)
    assert np.isfinite(value)
    grad = jax.grad(displacement_variance)(mesh, background)
    assert np.all(np.isfinite(grad.value)) and np.any(grad.value != 0.)


if __name__ == '__main__':

    test_forces()
    test_kernels()
    test_lpt2_source()
    test_force2()
    test_growth_scaling()
    test_alpt()
    test_rsd()
    test_zeldovich_spectrum(plot=True)
    test_jax()
    print('lpt tests passed')
