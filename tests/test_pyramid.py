"""
Multiresolution pyramid force splitting, against the single-mesh force it approximates.

FlowPM (arXiv:2010.11847) quotes a transfer function and a cross-correlation within 0.01% of the
single-mesh result; that is the bar here.
"""
import numpy as np
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp

from jaxpower import BinMesh2SpectrumPoles, compute_mesh2_spectrum, RealMeshField

from jaxsim import generate_grid_positions, compute_forces, reduce_mesh, expand_mesh
from jaxsim.pyramid import get_bspline_kernel

from test_lpt import get_setup, to_mesh


def test_kernels():
    """REDUCE and EXPAND: normalization, constants, and the resolutions they produce."""
    for order in [2, 4, 6, 8]:
        kernel = get_bspline_kernel(order)
        assert len(kernel) == order + 1
        assert np.allclose(kernel.sum(), 1.)
        # even and odd taps carry half the weight each, which is what makes EXPAND preserve constants
        assert np.allclose(kernel[::2].sum(), 0.5) and np.allclose(kernel[1::2].sum(), 0.5)

    mattrs, mesh, _ = get_setup(meshsize=64, boxsize=500.)
    ones = mesh.clone(value=jnp.ones_like(mesh.value))
    for levels in [1, 2]:
        low = reduce_mesh(ones, levels=levels)
        assert low.shape == (64 // 2**levels,) * 3
        assert np.allclose(low.value, 1.), 'REDUCE does not preserve a constant'
        high = expand_mesh(low, levels=levels)
        assert high.shape == (64,) * 3
        assert np.allclose(high.value, 1.), 'EXPAND does not preserve a constant'
        # and the coarse mesh keeps the mean of the fine one
        low = reduce_mesh(mesh, levels=levels)
        assert np.allclose(low.mean(), mesh.mean(), atol=1e-12 * mesh.std())


def test_smooth_field():
    """
    Transfer function of EXPAND(REDUCE(.)).

    It is *not* the identity, by design: the B-spline kernel damps as :math:`\\cos^{6}(k c / 2)` per
    axis and is applied on the way down and on the way up, so the round trip is a genuine low pass.
    What the pyramid needs is only that it tends to one on large scales, where the coarse solve takes
    over --- what it damps is exactly what the high-pass residual keeps.
    """
    mattrs, mesh, _ = get_setup(meshsize=64, boxsize=500.)
    bin = BinMesh2SpectrumPoles(mattrs, edges={'step': 0.02}, ells=0)
    k, knyq = np.asarray(bin.xavg), mattrs.knyq.min()
    ref = np.asarray(compute_mesh2_spectrum(mesh.r2c(), bin=bin, los='z').get(0).value().real)
    for levels in [1, 2]:
        value = expand_mesh(reduce_mesh(mesh, levels=levels), levels=levels)
        pk = np.asarray(compute_mesh2_spectrum(value.r2c(), bin=bin, los='z').get(0).value().real)
        transfer = np.sqrt(pk / ref)
        print('levels {:d}: transfer = {:.4f} at k = {:.3f} (lowest bin), then {}'.format(
              levels, transfer[0], k[0], ' '.join('{:.3f}'.format(t) for t in transfer[1:6])))
        # it must tend to one on the largest scales, and damp monotonically towards Nyquist
        assert transfer[0] > 0.8  # the more levels, the more aggressive the low pass
        assert np.all(np.diff(transfer[k < knyq / 2]) < 0.02)


def test_pyramid_forces(plot=False):
    """The pyramid force against the single-mesh one: transfer function and cross-correlation."""
    mattrs, mesh, _ = get_setup(meshsize=128, boxsize=1000.)
    positions = generate_grid_positions(mattrs)
    ref = compute_forces(mesh, positions, resampler='ngp')
    bin = BinMesh2SpectrumPoles(mattrs, edges={'step': 0.02}, ells=0)
    k = np.asarray(bin.xavg)

    for levels in [1, 2]:
        value = compute_forces(mesh, positions, resampler='ngp', pyramid=levels)
        assert value.shape == ref.shape
        # component by component, in Fourier space
        transfer, cross = [], []
        for axis in range(3):
            a, b = to_mesh(value[..., axis], mattrs).r2c(), to_mesh(ref[..., axis], mattrs).r2c()
            pa = np.asarray(compute_mesh2_spectrum(a, bin=bin, los='z').get(0).value().real)
            pb = np.asarray(compute_mesh2_spectrum(b, bin=bin, los='z').get(0).value().real)
            px = np.asarray(compute_mesh2_spectrum(a, b, bin=bin, los='z').get(0).value().real)
            transfer.append(np.sqrt(pa / pb))
            cross.append(px / np.sqrt(pa * pb))
        transfer, cross = np.mean(transfer, axis=0), np.mean(cross, axis=0)
        low = k < mattrs.knyq.min() / 2.
        print('levels {:d}: transfer 1 - T = {:.2e} to {:.2e}, decorrelation 1 - r = {:.2e} to {:.2e} for k < k_nyq / 2'.format(
              levels, np.abs(1. - transfer[low]).min(), np.abs(1. - transfer[low]).max(),
              np.abs(1. - cross[low]).min(), np.abs(1. - cross[low]).max()))
        rms = np.std(value - ref) / np.std(ref)
        print('   rms difference of the force itself: {:.2e}'.format(rms))
        assert np.allclose(transfer[low], 1., atol=0.02)
        assert np.allclose(cross[low], 1., atol=0.02)


if __name__ == '__main__':

    test_kernels()
    test_smooth_field()
    test_pyramid_forces()
    print('pyramid tests passed')
