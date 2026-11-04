r"""
Monotonic rational-quadratic splines (`Durkan et al. 2019 <https://arxiv.org/abs/1906.04032>`_), with the conventions of
:class:`distrax.RationalQuadraticSpline` and identity boundary slopes: the spline is the identity outside ``[low, high]``
and joins it with unit slope.

The ``3 nbins - 1`` unconstrained parameters along the last axis are the bin widths and heights (``nbins`` each,
through a softmax, floored at ``1e-4`` in the units of the range) and the ``nbins - 1`` interior knot slopes (through a softplus shifted such that
zero gives a unit slope, floored at ``1e-4``). Zero parameters give the identity.
"""

import math

import jax
from jax import numpy as jnp


_min_bin, _min_slope = 1e-4, 1e-4


def nparams(nbins):
    """Number of parameters of a spline with ``nbins`` bins."""
    return 3 * nbins - 1


def _knots(params, low, high):
    nbins = (params.shape[-1] + 1) // 3
    size = high - low

    def bins(p):
        # as distrax: the minimum bin size is in the units of the range
        w = jax.nn.softmax(p, axis=-1) * (size - nbins * _min_bin) + _min_bin
        # the last knot is exactly at high, not a cumulative sum that may miss it by a rounding
        x = jnp.concatenate([jnp.full_like(w[..., :1], low), low + jnp.cumsum(w[..., :-1], axis=-1), jnp.full_like(w[..., :1], high)], axis=-1)
        return x, w

    xk, w = bins(params[..., :nbins])
    yk, h = bins(params[..., nbins:2 * nbins])
    offset = math.log(math.expm1(1. - _min_slope))
    d = jax.nn.softplus(params[..., 2 * nbins:] + offset) + _min_slope
    ones = jnp.ones_like(d[..., :1])
    d = jnp.concatenate([ones, d, ones], axis=-1)
    return xk, yk, w, h, d


def _take(array, index):
    return jnp.take_along_axis(array, index[..., None], axis=-1)[..., 0]


def forward(x, params, low=0., high=1.):
    """Return ``y = spline(x)`` and ``log |dy / dx|``; ``params`` broadcasts against ``x`` with an extra last axis."""
    params = jnp.broadcast_to(params, x.shape + params.shape[-1:])
    xk, yk, w, h, d = _knots(params, low, high)
    k = jnp.clip(jnp.sum(x[..., None] >= xk[..., 1:-1], axis=-1), 0, w.shape[-1] - 1)
    xk, yk, w, h, d0, d1 = (_take(a, k) for a in (xk, yk, w, h, d[..., :-1], d[..., 1:]))
    s = h / w
    xi = jnp.clip((x - xk) / w, 0., 1.)
    xi1 = xi * (1. - xi)
    denominator = s + (d1 + d0 - 2. * s) * xi1
    y = yk + h * (s * xi**2 + d0 * xi1) / denominator
    logdet = 2. * jnp.log(s) + jnp.log(d1 * xi**2 + 2. * s * xi1 + d0 * (1. - xi)**2) - 2. * jnp.log(denominator)
    inside = (x > low) & (x < high)
    return jnp.where(inside, y, x), jnp.where(inside, logdet, 0.)


def inverse(y, params, low=0., high=1.):
    """Return ``x = spline^{-1}(y)`` and ``log |dx / dy|``."""
    params = jnp.broadcast_to(params, y.shape + params.shape[-1:])
    xk, yk, w, h, d = _knots(params, low, high)
    k = jnp.clip(jnp.sum(y[..., None] >= yk[..., 1:-1], axis=-1), 0, w.shape[-1] - 1)
    xk, yk, w, h, d0, d1 = (_take(a, k) for a in (xk, yk, w, h, d[..., :-1], d[..., 1:]))
    s = h / w
    v = jnp.clip((y - yk) / h, 0., 1.)
    # root of a xi^2 + b xi + c = 0 on [0, 1], in its numerically stable form
    b = d0 - (d1 + d0 - 2. * s) * v
    a = s - b
    c = -s * v
    disc = b**2 - 4. * a * c
    sqrt = jnp.sqrt(jnp.maximum(disc, 1e-30))
    # both branches are evaluated by jnp.where: their denominators are kept away from zero, or the discarded branch
    # would put NaN in the gradient
    positive = b >= 0.
    denominator = jnp.where(positive, -b - sqrt, 2. * a)
    denominator = jnp.where(jnp.abs(denominator) > 1e-30, denominator, -1e-30)
    xi = jnp.where(positive, 2. * c, -b + sqrt) / denominator
    xi = jnp.clip(xi, 0., 1.)
    x = xk + w * xi
    xi1 = xi * (1. - xi)
    denominator = s + (d1 + d0 - 2. * s) * xi1
    logdet = -(2. * jnp.log(s) + jnp.log(d1 * xi**2 + 2. * s * xi1 + d0 * (1. - xi)**2) - 2. * jnp.log(denominator))
    inside = (y > low) & (y < high)
    return jnp.where(inside, x, y), jnp.where(inside, logdet, 0.)
