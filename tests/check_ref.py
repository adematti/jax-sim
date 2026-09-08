"""Is the particle-mesh reference of the 3LPT test converged, and is its residual really third order?"""
import numpy as np
from jax import config
config.update('jax_enable_x64', True)
import sys
sys.path.insert(0, '/global/u2/a/adematti/cosmodesi/jax-sim/tests')
from test_nbody import get_lowk_setup
from jaxsim import lpt, nbody, generate_grid_positions

if __name__ == '__main__':
    mattrs, mesh, background = get_lowk_setup()
    positions = generate_grid_positions(mattrs)
    kwargs = dict(resampler='pcs', compensate=True)
    print('  {:>6s} {:>10s} {:>12s} {:>12s} {:>12s}'.format('eps', 'steps', '|PM - 2LPT|', 'vs 80 steps', 'ratio to eps^3'))
    for eps in [0.5, 0.25, 0.125]:
        two = lpt(eps * mesh, positions, background=background, a=1., order=2, **kwargs)[0]
        refs = {}
        for nsteps in [40, 80]:
            state = lpt(eps * mesh, positions, background=background, a=0., order=2, **kwargs)
            refs[nsteps] = nbody(state, background=background, a=1., a_init=0., nsteps=nsteps,
                                 solver='bullfrog', mattrs=mattrs, **kwargs)[0]
        res = np.std(np.asarray(refs[80] - two))
        drift = np.std(np.asarray(refs[80] - refs[40]))
        print('  {:6.3f} {:10d} {:12.3e} {:12.3e} {:12.3e}'.format(eps, 80, res, drift, res / eps**3))
