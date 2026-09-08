"""
Fit the three third order coefficients against a converged particle mesh, to see what they should be.

The residual of 2LPT against a converged run is, at small amplitude, exactly the third order
displacement. Projecting it on the three basis fields built by `compute_lpt3_sources` gives the
coefficients the sources actually require --- which can then be compared with the growth factors, and
tells which term (if any) carries a wrong normalisation.
"""
import numpy as np
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp
import sys
sys.path.insert(0, '/global/u2/a/adematti/cosmodesi/jax-sim/tests')
from test_nbody import get_lowk_setup
from jaxsim import lpt, nbody, generate_grid_positions, kernels
from jaxsim.lpt import compute_lpt3_sources, compute_forces
from jaxsim import utils


if __name__ == '__main__':

    mattrs, mesh, background = get_lowk_setup()
    positions = generate_grid_positions(mattrs)
    kwargs = dict(resampler='pcs', compensate=True)
    epsilons = [float(e) for e in sys.argv[1:]] or [0.5, 0.25, 0.125, 0.0625]

    growth = [float(background.growth_factor(0., order='3' + kind)) for kind in 'abc']
    print('\n  {:>8s} {:>10s} {:>10s} {:>10s} {:>12s}'.format('eps', 'c3a/D3a', 'c3b/D3b', 'c3c/D3c', 'unexplained'))
    for eps in epsilons:
        scaled = eps * mesh
        state = lpt(scaled, positions, background=background, a=0., order=2, **kwargs)
        ref = nbody(state, background=background, a=1., a_init=0., nsteps=40,
                    solver='bullfrog', mattrs=mattrs, **kwargs)[0]
        two = lpt(scaled, positions, background=background, a=1., order=2, **kwargs)[0]
        residual = np.asarray(ref - two)   # the third order displacement, at small eps

        delta = scaled.r2c()
        source3a, source3b, source3c = compute_lpt3_sources(delta)
        laplace = kernels.invlaplace(cellsize=mattrs.cellsize)
        basis = [-np.asarray(compute_forces(source.r2c(), positions, **kwargs)) for source in [source3a, source3b]]
        # the transverse displacement is the curl of the vector potential, as in monofonIC and DISCO-DJ
        vector = [source.r2c().apply(laplace) for source in source3c]
        gradient = lambda mesh, axis: mesh.apply(kernels.gradient(axis, cellsize=mattrs.cellsize))
        curl = []
        for i in range(3):
            j, k = (i + 1) % 3, (i + 2) % 3
            curl.append(np.asarray(utils.read((gradient(vector[j], k) - gradient(vector[k], j)).c2r(),
                                              positions, resampler=kwargs['resampler'])))
        basis.append(np.stack(curl, axis=-1))

        A = np.stack([b.reshape(-1) for b in basis], axis=-1)
        coeffs, *_ = np.linalg.lstsq(A, residual.reshape(-1), rcond=None)
        unexplained = np.std(residual.reshape(-1) - A @ coeffs) / np.std(residual)
        print('  {:8.4f} {:10.4f} {:10.4f} {:10.4f} {:12.3f}'.format(eps, *[c / g for c, g in zip(coeffs, growth)], unexplained))
