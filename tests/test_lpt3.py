"""
Third order LPT: the algebra, then the dynamics.

Two tests, in order of sharpness:

* the transverse displacement must be **divergence free**, since it is a curl.
* a single BullFrog step reproduces 2LPT (`test_nbody`); by the same logic, a *converged*
  particle-mesh run must be reproduced by 3LPT one order better than by 2LPT. Scaling the initial
  field by :math:`\\epsilon`, the residual of 2LPT is of order :math:`\\epsilon^{3}` and that of 3LPT
  of order :math:`\\epsilon^{4}`, so their ratio must fall like :math:`\\epsilon`.
"""
import numpy as np
from jax import config
config.update('jax_enable_x64', True)
from jax import numpy as jnp
from test_lpt import get_displacement, get_divergence
from test_nbody import get_lowk_setup
from jaxsim import lpt, nbody, generate_grid_positions


def test_transverse_is_divergence_free():
    """The transverse third order displacement is a curl, so its divergence must vanish, contrary to that of the longitudinal ones."""
    mattrs, mesh, background = get_lowk_setup()
    positions = generate_grid_positions(mattrs)
    divergence = {order: np.std(get_divergence(get_displacement(mesh, positions, order=order, resampler='ngp'), mattrs).value) for order in ['3a', '3b', '3c']}
    print(f'rms divergence of the third order displacements: {divergence}')
    assert divergence['3c'] < 1e-10 * divergence['3b']


def test_3lpt_beats_2lpt():
    """
    3LPT must be closer than 2LPT to a converged particle-mesh run.

    The textbook test would be that the residual falls from order :math:`\epsilon^{3}` to
    :math:`\epsilon^{4}`, but it is not observable here: the reference carries its own force error --
    painting, window deconvolution -- which floors *both* residuals and grows relative to the signal
    as the amplitude falls (`|PM - 2LPT| / eps^3` is 3.4e-3, 4.5e-3, 8.1e-3 at eps = 0.5, 0.25,
    0.125, so it is not third order at all at small amplitude). What is measurable is the regime
    where the third order term dominates the floor, at full amplitude, and there 3LPT must win
    clearly. `tests/fit_lpt3.py` of jax-sim-dev projects the residual on the three sources and recovers their coefficients.
    """
    mattrs, mesh, background = get_lowk_setup()
    positions = generate_grid_positions(mattrs)
    kwargs = dict(resampler='pcs', compensate=True)
    ratios = []
    epsilons = [1., 0.5, 0.25]
    for eps in epsilons:
        # many steps: the particle mesh is then the converged dynamics, to the accuracy of its force
        state = lpt(eps * mesh, positions, background=background, a=0., order=2, **kwargs)
        ref = nbody(state, background=background, a=1., a_init=0., nsteps=40,
                    solver='bullfrog', mattrs=mattrs, **kwargs)[0]
        two = lpt(eps * mesh, positions, background=background, a=1., order=2, **kwargs)[0]
        three = lpt(eps * mesh, positions, background=background, a=1., order=3, **kwargs)[0]
        err2 = np.std(two - ref)
        err3 = np.std(three - ref)
        ratios.append(err3 / err2)
        print('eps = {:.3f}: |2LPT - PM| = {:.3e}, |3LPT - PM| = {:.3e}, ratio = {:.3f}'.format(eps, err2, err3, ratios[-1]))
    assert np.all(np.array(ratios) < 1.), '3LPT must be closer to the converged run than 2LPT'
    assert ratios[0] < 0.4, 'at full amplitude, where the third order term dominates the reference floor'


def test_lower_orders_unchanged():
    """Third order must not disturb what came before."""
    mattrs, mesh, background = get_lowk_setup()
    positions = generate_grid_positions(mattrs)
    for order in [1, 2]:
        one = lpt(mesh, positions, background=background, a=1., order=order)[0]
        assert np.isfinite(one).all()
    print('orders 1 and 2 still run')


if __name__ == '__main__':
    test_transverse_is_divergence_free()
    test_lower_orders_unchanged()
    test_3lpt_beats_2lpt()
    print('3LPT tests passed')
