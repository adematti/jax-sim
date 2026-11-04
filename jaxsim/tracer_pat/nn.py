r"""
Neural network building blocks of the tracer models, in :mod:`flax.nnx`.

Everything acts on the last axis and takes an optional boolean ``mask`` broadcastable to the input without its
last axis, so that the empty slots of a cell --- or the empty cells of a batch --- never enter a statistic.
"""

import math

import jax
from jax import numpy as jnp
from flax import nnx


def normal_init(stddev):
    """Plain (untruncated) normal initializer."""
    return jax.nn.initializers.normal(stddev=stddev)


class Linear(nnx.Linear):
    """
    :class:`flax.nnx.Linear`, with both kernel and bias drawn from :math:`\mathcal{N}(0, \sigma^{2})` when ``stddev`` is given,
    else the flax defaults (LeCun normal kernel, zero bias).
    """

    def __init__(self, din, dout, *, use_bias=True, stddev=None, rngs):
        kwargs = {}
        if stddev is not None:
            kwargs = dict(kernel_init=normal_init(stddev), bias_init=normal_init(stddev))
        super().__init__(din, dout, use_bias=use_bias, rngs=rngs, **kwargs)


class BatchNorm(nnx.Module):
    r"""
    Batch normalization over all leading axes, restricted to the rows where ``mask`` is true.

    Statistics are two-pass, :math:`\mathrm{var} = \langle (x - \langle x \rangle)^{2} \rangle`; the running averages
    follow ``r = momentum r + (1 - momentum) batch``. :meth:`flax.nnx.Module.eval` switches to the running averages,
    as for :class:`flax.nnx.BatchNorm`.
    """

    def __init__(self, num_features, *, momentum=0.97, epsilon=1e-5, scale_init=1.):
        self.momentum, self.epsilon = momentum, epsilon
        self.scale = nnx.Param(jnp.full((num_features,), scale_init, dtype='f4'))
        self.bias = nnx.Param(jnp.zeros((num_features,), dtype='f4'))
        self.mean = nnx.BatchStat(jnp.zeros((num_features,), dtype='f4'))
        self.var = nnx.BatchStat(jnp.ones((num_features,), dtype='f4'))
        self.use_running_average = False

    def __call__(self, x, mask=None):
        if self.use_running_average:
            mean, var = self.mean[...], self.var[...]
        else:
            axes = tuple(range(x.ndim - 1))
            where = None if mask is None else jnp.broadcast_to(mask[..., None], x.shape)
            mean = jnp.mean(x, axis=axes, where=where)
            var = jnp.mean((x - mean)**2, axis=axes, where=where)
            self.mean[...] = self.momentum * self.mean[...] + (1. - self.momentum) * jax.lax.stop_gradient(mean)
            self.var[...] = self.momentum * self.var[...] + (1. - self.momentum) * jax.lax.stop_gradient(var)
        return (x - mean) / jnp.sqrt(var + self.epsilon) * self.scale[...] + self.bias[...]


class MLP(nnx.Module):
    r"""
    Multi-layer perceptron.

    With ``batchnorm``, each hidden block is ``Linear (no bias) -> BatchNorm -> activation``, the batch normalization
    scale starting at ``stddev`` (1 if ``None``); without, ``Linear -> activation``. The output layer is linear.

    Parameters
    ----------
    din, dout : int
        Input and output dimensions.
    hidden : int
        Width of the hidden layers.
    nhidden : int
        Number of hidden layers.
    activation : callable, default=jax.nn.relu
    batchnorm : bool, default=False
    stddev : float, default=None
        Standard deviation of the normal initialization of every kernel and bias; ``None`` for the flax defaults.
    out_stddev : float, default=None
        If not ``None``, the output kernel is drawn from :math:`\mathcal{N}(0, \sigma^{2})` with this ``stddev`` and
        the output bias is zero (0 gives an output layer of zeros).
    """

    def __init__(self, din, dout, *, hidden, nhidden, activation=jax.nn.relu, batchnorm=False, stddev=None,
                 out_stddev=None, rngs):
        self.activation = activation
        layers, norms = [], []
        for i in range(nhidden):
            layers.append(Linear(din if i == 0 else hidden, hidden, use_bias=not batchnorm, stddev=stddev, rngs=rngs))
            if batchnorm:
                norms.append(BatchNorm(hidden, scale_init=1. if stddev is None else stddev))
        self.layers, self.norms = nnx.List(layers), nnx.List(norms)
        self.output = Linear(hidden if nhidden else din, dout, stddev=stddev, rngs=rngs)
        if out_stddev is not None:
            kernel = self.output.kernel[...]
            self.output.kernel[...] = out_stddev * jax.random.normal(rngs.params(), kernel.shape, kernel.dtype) if out_stddev else jnp.zeros_like(kernel)
            self.output.bias[...] = jnp.zeros_like(self.output.bias[...])

    def __call__(self, x, mask=None):
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if self.norms:
                x = self.norms[i](x, mask=mask)
            x = self.activation(x)
        return self.output(x)


def _gelu(x):
    return jax.nn.gelu(x, approximate=True)


class SetEncoder(nnx.Module):
    r"""
    Permutation-equivariant encoder of the galaxies of a cell: a linear embedding, ``nblocks`` pre-layer-norm self-attention
    blocks (multi-head attention, then a two-layer GELU feed-forward of width ``ffmult * dim``, both residual), and a
    final layer norm. Empty slots are excluded as keys and their outputs are zero.

    Parameters
    ----------
    din : int
        Dimension of the input tokens (without the species one-hot, which is appended when ``nspecies > 1``).
    dim : int, default=32
    nheads : int, default=4
    nblocks : int, default=2
    ffmult : int, default=2
    nspecies : int, default=1
    """

    def __init__(self, din, *, dim=32, nheads=4, nblocks=2, ffmult=2, nspecies=1, rngs):
        self.nspecies = nspecies
        self.embed = nnx.Linear(din + (nspecies if nspecies > 1 else 0), dim, rngs=rngs)
        self.ln1 = nnx.List([nnx.LayerNorm(dim, epsilon=1e-3, rngs=rngs) for _ in range(nblocks)])
        self.attention = nnx.List([nnx.MultiHeadAttention(num_heads=nheads, in_features=dim, decode=False, rngs=rngs) for _ in range(nblocks)])
        self.ln2 = nnx.List([nnx.LayerNorm(dim, epsilon=1e-3, rngs=rngs) for _ in range(nblocks)])
        self.ff1 = nnx.List([nnx.Linear(dim, ffmult * dim, rngs=rngs) for _ in range(nblocks)])
        self.ff2 = nnx.List([nnx.Linear(ffmult * dim, dim, rngs=rngs) for _ in range(nblocks)])
        self.ln = nnx.LayerNorm(dim, epsilon=1e-3, rngs=rngs)

    def __call__(self, tokens, mask, species=None):
        """``tokens`` of shape ``(..., N, din)``, ``mask`` ``(..., N)``, ``species`` ``(..., N)`` integers; returns ``(..., N, dim)``."""
        tokens = tokens.astype('f4')
        if self.nspecies > 1:
            tokens = jnp.concatenate([tokens, jax.nn.one_hot(species, self.nspecies, dtype=tokens.dtype)], axis=-1)
        # an empty set attends to everything, to avoid a 0/0; its output is zeroed anyway
        keys = mask | ~jnp.any(mask, axis=-1, keepdims=True)
        attention_mask = keys[..., None, None, :]
        h = self.embed(tokens)
        for ln1, attention, ln2, ff1, ff2 in zip(self.ln1, self.attention, self.ln2, self.ff1, self.ff2):
            h = h + attention(ln1(h), mask=attention_mask)
            h = h + ff2(_gelu(ff1(ln2(h))))
        return jnp.where(mask[..., None], self.ln(h), 0.)


class SurroundEncoder(nnx.Module):
    r"""
    DeepSets summary of the galaxies already placed in the neighbouring cells.

    Each neighbour, at position :math:`q` relative to the centre of the target cell (in cell units), is described by
    :math:`q`, its offset from the cell walls :math:`\delta = q - \mathrm{clip}(q, -1/2, 1/2)`, the softened norms of both,
    and 8 radial basis functions of :math:`|\delta|`; a two-layer SiLU network maps it to ``dim`` features, which are
    summed over neighbours and divided by 10. :math:`\log(1 + n)` of the number of neighbours (per species) is appended.
    The output has ``dim + nspecies`` features.

    Parameters
    ----------
    dim : int, default=16
    hidden : int, default=32
    nrbf : int, default=8
    rmax : float, default=1.5
    eps : float, default=1e-2
    nspecies : int, default=1
    """

    def __init__(self, *, dim=16, hidden=32, nrbf=8, rmax=1.5, eps=1e-2, nspecies=1, rngs):
        self.nspecies, self.eps, self.nrbf, self.rmax = nspecies, eps, nrbf, rmax
        din = 8 + nrbf + (nspecies if nspecies > 1 else 0)
        self.lin1 = nnx.Linear(din, hidden, rngs=rngs)
        self.lin2 = nnx.Linear(hidden, dim, rngs=rngs)
        self.dim = dim

    @property
    def dout(self):
        return self.dim + self.nspecies

    def __call__(self, surround):
        """``surround`` of shape ``(B, S, 7)``: ``[flag, q (3), v (3)]``, flag 0 for an empty slot, else 1 + species; returns ``(B, dout)``."""
        if surround is None or surround.shape[-2] == 0:
            return None
        surround = surround.astype('f4')
        flag, q = surround[..., 0], surround[..., 1:4]
        occupied = flag > 0.5
        delta = q - jnp.clip(q, -0.5, 0.5)
        dcenter = jnp.sqrt(jnp.sum(q**2, axis=-1, keepdims=True) + self.eps**2)
        dwall = jnp.sqrt(jnp.sum(delta**2, axis=-1, keepdims=True) + self.eps**2)
        rbf = jnp.exp(-((dwall - jnp.linspace(0., self.rmax, self.nrbf, dtype='f4')) / (self.rmax / (self.nrbf - 1)))**2)
        features = [q, delta, dcenter, dwall, rbf]
        species = jnp.clip(jnp.round(flag).astype('i4') - 1, 0, self.nspecies - 1)
        if self.nspecies > 1:
            features.append(jax.nn.one_hot(species, self.nspecies, dtype='f4'))
        h = self.lin2(jax.nn.silu(self.lin1(jnp.concatenate(features, axis=-1))))
        pooled = jnp.sum(jnp.where(occupied[..., None], h, 0.), axis=-2) / 10.
        counts = jnp.sum(occupied[..., None] * jax.nn.one_hot(species, self.nspecies, dtype='f4'), axis=-2)
        return jnp.concatenate([pooled, jnp.log1p(counts)], axis=-1)

    def zeros(self, size):
        """Output for cells with no neighbour information at all (first octant)."""
        return jnp.zeros((size, self.dout), dtype='f4')


def log_rbf(r2, scales, width, softening):
    r"""
    Gaussian radial basis in :math:`\log r`, on the softened distance :math:`\sqrt{r^{2} + s_{0}^{2}}`:
    :math:`\exp\{-[\ln(\sqrt{r^{2} + s_{0}^{2}} / s_{k}) / w]^{2} / 2\}`, of shape ``r2.shape + (len(scales),)``.
    """
    return jnp.exp(-0.5 * ((0.5 * jnp.log(r2[..., None] + softening**2) - jnp.log(scales)) / width)**2)


def log_scales(minscale, maxscale, nbasis):
    """Geometric scales and the log-spacing width of :func:`log_rbf`."""
    return jnp.geomspace(minscale, maxscale, nbasis, dtype='f4'), math.log(maxscale / minscale) / (nbasis - 1)
