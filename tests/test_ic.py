"""Initial conditions drawn directly in Fourier space, against the usual white-noise route."""
import numpy as np
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp

from jaxpower import (MeshAttrs, BinMesh2SpectrumPoles, compute_mesh2_spectrum, compute_mesh2_spectrum_mean,
                      generate_gaussian_mesh as generate_from_white_noise)

from jaxsim import generate_gaussian_mesh
from jaxsim.ic import _hermitian_from_real

from test_lpt import pk, pkvec


def test_remap():
    """The real to hermitian remap is a bijection: it must lose neither a mode nor an ounce of power."""
    from numpy import fft
    rng = np.random.RandomState(seed=42)
    for shape in [(8,) * 3, (6, 8, 10), (5, 8, 7), (9,) * 3, (4, 6)]:
        value = rng.standard_normal(shape)
        modes = np.asarray(_hermitian_from_real(jnp.asarray(value)))
        assert modes.shape == shape[:-1] + (shape[-1] // 2 + 1,)
        # hermitian: the modes are those of a real field
        assert np.allclose(fft.rfftn(fft.irfftn(modes, s=shape)), modes, atol=1e-10)
        # and a bijection: every input Gaussian ends up in the field, exactly once (Parseval)
        power = np.prod(shape) * np.sum(fft.irfftn(modes, s=shape)**2) / (2. * np.sum(value**2))
        print('shape {}: remapped power ratio {:.12f}'.format(shape, power))
        assert np.allclose(power, 1., atol=1e-10)


def test_hermitian():
    """The drawn field must be the transform of a real field: transforming back and forth changes nothing."""
    for meshsize in [(32,) * 3, (16, 24, 32)]:
        mattrs = MeshAttrs(meshsize=meshsize, boxsize=500., fft_backend='jax')
        mesh = generate_gaussian_mesh(mattrs, pkvec, seed=42)
        value = mesh.c2r().r2c().value
        diff = np.max(np.abs(value - mesh.value)) / np.std(np.abs(mesh.value))
        print('meshsize {}: |r2c(c2r(delta)) - delta| = {:.2e}'.format(meshsize, diff))
        assert diff < 1e-10, 'the drawn modes are not hermitian consistent'


def test_zero_mode():
    """A power spectrum that misbehaves at k = 0 must not take the whole field with it."""
    mattrs = MeshAttrs(meshsize=32, boxsize=500., fft_backend='jax')
    # what a log-log interpolator returns there, as cosmoprimo's does
    mesh = generate_gaussian_mesh(mattrs, lambda kvec: jnp.where(sum(kk**2 for kk in kvec) > 0., pkvec(kvec), np.nan), seed=42)
    value = np.asarray(mesh.c2r().value)
    print('P(k = 0) = nan: sigma(delta) = {:.4f}'.format(value.std()))
    assert np.all(np.isfinite(value))
    assert abs(value.mean()) < 1e-9  # and the mean density is untouched


def test_spectrum():
    """Its power spectrum must be the input one; with unitary amplitude, exactly."""
    mattrs = MeshAttrs(meshsize=128, boxsize=1000., fft_backend='jax')
    bin = BinMesh2SpectrumPoles(mattrs, edges={'step': 0.01}, ells=0)
    ref = np.asarray(compute_mesh2_spectrum_mean(mattrs, theory=pkvec, bin=bin, los='z').get(0).value().real)
    for unitary in [True, False]:
        mesh = generate_gaussian_mesh(mattrs, pkvec, seed=42, unitary_amplitude=unitary)
        value = np.asarray(compute_mesh2_spectrum(mesh, bin=bin, los='z').get(0).value().real)
        ratio = value / ref
        print('unitary_amplitude={}: P / Pin = {:.4f} +- {:.4f}'.format(unitary, np.mean(ratio), np.std(ratio)))
        if unitary:
            assert np.allclose(ratio, 1., atol=2e-3)
        else:
            assert abs(np.mean(ratio) - 1.) < 0.05
    # the white-noise route, for comparison: same statistics, one transform more
    mesh = generate_from_white_noise(mattrs, pkvec, seed=42, unitary_amplitude=True)
    value = np.asarray(compute_mesh2_spectrum(mesh.r2c(), bin=bin, los='z').get(0).value().real)
    print('white noise route: P / Pin = {:.4f} +- {:.4f}'.format(np.mean(value / ref), np.std(value / ref)))
    assert np.allclose(value / ref, 1., atol=2e-3)


if __name__ == '__main__':

    test_remap()
    test_hermitian()
    test_zero_mode()
    test_spectrum()
    print('initial conditions tests passed')
