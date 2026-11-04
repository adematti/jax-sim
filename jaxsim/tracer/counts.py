r"""
Stage 1: the number of galaxies of each species in each cell.

The base model is a categorical distribution over :math:`n = 0 \dots N_\mathrm{max}`, whose logits are a generalized
Poisson term anchored to the linear bias-model prediction :math:`\bar{N}` of the cell,

.. math:: \ell(n) = -\gamma \ln n! + n \ln \mu + c_{1} \ln(n + 1) - \mathrm{softplus}(c_{2}) (n / N_\mathrm{max})^{2} + \sum_{j} w_{j} B_{j}(n),
          \quad \ln \mu = \ln \bar{N} + p_{0}, \; \gamma = \mathrm{softplus}(p_{1} + \mathrm{softplus}^{-1}(1)),

on a smooth count basis :math:`B` (Kronecker deltas at low counts, a constant, a ramp and raised cosines beyond), all
coefficients being the output of an MLP of :math:`O_{h}`-invariant cell features. Cells are then drawn octant after
octant, and species after species within a cell; each draw adds to the base logits an *odd* function of the residuals
:math:`N - \langle N \rangle_\mathrm{base}` of the counts already drawn in the neighbouring cells (and, for species
:math:`m \geq 1`, of the earlier species of the same cell), so that conditioning on mean-field neighbours leaves the
base distribution unchanged.
"""

import math
import itertools

import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax

from . import nn
from .fields import ncells
from .octants import parities, octant_cells


_softplus_inv1 = math.log(math.expm1(1.))


def count_basis(nmax, nfree=10, nspline=12, kmax=60, alpha=0.7):
    """Smooth count basis, ``(nmax + 1, nfree + nspline)``."""
    n = np.arange(nmax + 1)
    toret = np.zeros((nmax + 1, nfree + nspline), dtype='f4')
    toret[n[n < nfree], n[n < nfree]] = 1.
    tail = n >= nfree
    t = np.clip((n - nfree) / (kmax - nfree), 0., 1.)
    toret[tail, nfree] = 1.
    toret[tail, nfree + 1] = t[tail]
    nbumps = nspline - 2
    centers = np.linspace(0., 1., nbumps)
    width = 1.5 / (nbumps - 1)
    u = t**alpha
    for j, center in enumerate(centers):
        x = (u - center) / width
        toret[tail, nfree + 2 + j] = np.where(np.abs(x) < 1., 0.5 * (1. + np.cos(np.pi * x)), 0.)[tail]
    return toret


# ---------------------------------------------------------------------------------------------------------------- features

def _shells(values, side, std_eps):
    """Means (and standard deviations, for shells of more than one cell) over the cubic shells of a ``side^3`` stencil."""
    keys = {}
    for index in itertools.product(range(side), repeat=3):
        keys.setdefault(tuple(sorted(abs(2 * i - (side - 1)) for i in index)), []).append(index)
    toret = []
    for key in sorted(keys):
        v = jnp.stack([values[(slice(None),) + index] for index in keys[key]], axis=-1)
        mean = jnp.mean(v, axis=-1)
        toret.append(mean)
        if len(keys[key]) > 1:
            toret.append(jnp.sqrt(jnp.mean((v - mean[..., None])**2, axis=-1) + std_eps))
    return toret


def _tensor_invariants(t):
    """Invariants of the sub-cell mean of a symmetric tensor ``(B, 2, 2, 2, 6)``, and of its sub-cell variance."""
    t = t.reshape(t.shape[0], 8, 6)
    m, v = jnp.mean(t, axis=1), jnp.var(t, axis=1)
    xx, xy, xz, yy, yz, zz = (m[:, i] for i in range(6))
    return [xx + yy + zz, ((xx - yy)**2 + (yy - zz)**2 + (zz - xx)**2) / 3., xy**2 + xz**2 + yz**2,
            v[:, 0] + v[:, 3] + v[:, 5], v[:, 1] + v[:, 2] + v[:, 4]]


count_keys = ('dgmfeatures', 'finedgm', 'sij', 'kikjd', 'kid', 'biasfields1')


def _raw_count_fields(fields, dgm, cells):
    from .octants import unravel
    return {name: value for name, value in fields.cell_fields(unravel(cells), dgm=dgm).items() if name in count_keys}


def _mean_std(x):
    # anotherpipe reduces in float32 on a GPU, whose pairwise sums are accurate to a few ulps; on CPU, XLA's float32
    # sums over 10^7 - 10^8 values are not (1e-6 relative), hence float64, rounded to float32
    x = np.asarray(x, dtype='f8')
    return np.float32(x.mean()), np.float32(x.std())


def _full_tensor(t):
    """The 9 components ``(xx, xy, xz, yx, ..., zz)`` of a symmetric tensor stored as ``(xx, xy, xz, yy, yz, zz)``."""
    return t[..., [0, 1, 2, 1, 3, 4, 2, 4, 5]]


def count_meanstd(fields, dgm):
    """
    Scalar mean and standard deviation of each input field of the count features, over a whole box: float32 reductions,
    of ``dgm``, of the fine contrast, of all 9 components of the sub-cell tensors, and of all bias operators together.
    """
    toret = {'dgmfeatures': _mean_std(dgm), 'finedgm': _mean_std(fields.ldfine), 'kid': _mean_std(fields.kid),
             'sij': _mean_std(_full_tensor(fields.sij)), 'kikjd': _mean_std(_full_tensor(fields.kikjd)), 'biasfields1': _mean_std(fields.biasfields1)}
    return {name: (float(m), float(s)) for name, (m, s) in toret.items()}


def count_features(fields, dgm, meanstd, chunk=2**17):
    r"""
    :math:`O_{h}`-invariant features of all cells, ``(144^3, 7 M + 35)``: shell statistics of the 3^3 stencil of the
    predicted counts (per species) and of the 4^3 fine contrast, invariants of the sub-cell tidal tensor, Hessian and
    gradient, and the 15 bias operators.
    """
    toret = []
    for start in range(0, ncells**3, chunk):
        raw = _raw_count_fields(fields, dgm, jnp.arange(start, min(start + chunk, ncells**3)))
        raw = {name: (value - meanstd[name][0]) / max(meanstd[name][1], 1e-6) for name, value in raw.items()}
        features = []
        for m in range(raw['dgmfeatures'].shape[-1]):
            features += _shells(raw['dgmfeatures'][..., m], 3, 1e-8)
        features += _shells(raw['finedgm'], 4, 1e-8)
        features += _tensor_invariants(raw['sij']) + _tensor_invariants(raw['kikjd'])
        kid = raw['kid'].reshape(-1, 8, 3)
        features += [jnp.sum(jnp.mean(kid, axis=1)**2, axis=-1), jnp.sum(jnp.var(kid, axis=1), axis=-1)]
        toret.append(jnp.concatenate([jnp.stack(features, axis=-1), raw['biasfields1']], axis=-1))
    return jnp.concatenate(toret, axis=0)


# ------------------------------------------------------------------------------------------------------------------ models

class Residual(nnx.Module):
    r"""
    Odd correction to the logits of a species, from residual features ``x`` and their mirror ``x_mirror`` (residuals
    negated): with :math:`r = [\mathrm{MLP}(x) - \mathrm{MLP}(x_\mathrm{mirror})] / 2`, the logits become
    :math:`\ell(n) + \sum_{j} r_{j} B_{j}(n) + \tanh(r_{K}) n / 2 + \tanh(r_{K + 1}) \ln(n + 1)`.
    The output layer starts at zero. Operations are in the order of anotherpipe's ``OctantResidualMLP._logits_impl``.
    """

    def __init__(self, din, basis, *, hidden=32, nhidden=2, seed=0):
        self.basis = jnp.asarray(basis, dtype='f4')
        self.mlp = nn.MLP(din, basis.shape[1] + 2, hidden=hidden, nhidden=nhidden, activation=jax.nn.silu, stddev=0.02,
                          out_stddev=0., rngs=nnx.Rngs(seed))

    def __call__(self, base, x, x_mirror):
        raw = 0.5 * (self.mlp(x) - self.mlp(x_mirror))
        K = self.basis.shape[1]
        d_ln_mu = 0.5 * jnp.tanh(raw[..., K:K + 1])
        d_disp = jnp.tanh(raw[..., K + 1:K + 2])
        d_bins = jnp.matmul(raw[..., :K], self.basis.T)
        n = jnp.arange(base.shape[-1], dtype='f4')
        return base + (d_bins + d_ln_mu * n + d_disp * jnp.log(n + 1.))


@nnx.jit
def _residual_logits(head, base, x, x_mirror):
    return head(base, x, x_mirror)


class BaseCounts(nnx.Module):
    """
    Base count model of ``M`` species, sharing one MLP trunk, with for species ``m >= 1`` an odd correction from the
    residuals of the earlier species of the same cell (used in the first octant).

    Parameters
    ----------
    nfeatures : int
    bases : list of arrays
        Count basis of each species, see :func:`count_basis`.
    dgm_stats, ns_std : arrays
        Mean and standard deviation of the predicted counts, standard deviation of the counts, per species, on the training
        box: NumPy arrays, kept at their precision (anotherpipe passes them as float64 for one species, float32 for several).
    """

    def __init__(self, nfeatures, bases, dgm_stats, ns_std, *, hidden=64, nhidden=2, seed=42):
        self.bases = nnx.data([jnp.asarray(basis, dtype='f4') for basis in bases])
        self.nmax = [basis.shape[0] - 1 for basis in bases]
        # count tables, computed as anotherpipe does, so that the logits agree to the last bit
        tables = []
        for nmax in self.nmax:
            ns = jnp.arange(nmax + 1, dtype='int32')
            nsf = ns.astype('f4')
            tables.append(dict(ns=nsf, ln_fact=jnp.asarray(scipy_gammaln(np.arange(nmax + 1) + 1), dtype='f4'),
                               ln_np1=jnp.log(nsf + 1.), n_norm_sq=jnp.square(nsf / float(max(nmax, 1)))))
        self.tables = nnx.data(tables)
        nout = sum(basis.shape[1] for basis in bases) + 4 * len(bases)
        self.mlp = nn.MLP(nfeatures, nout, hidden=hidden, nhidden=nhidden, activation=jax.nn.silu, stddev=0.02, rngs=nnx.Rngs(seed))
        # Python floats (static, and exact for float64 or float32 inputs)
        self._stats = tuple(tuple(float(v) for v in np.reshape(a, -1)) for a in (dgm_stats[0], dgm_stats[1], ns_std))
        self._stats_float64 = np.asarray(ns_std).dtype == np.float64
        self.dgm_mean, self.dgm_std = jnp.asarray(dgm_stats[0], dtype='f4'), jnp.asarray(dgm_stats[1], dtype='f4')
        self.ns_std = jnp.asarray(ns_std, dtype='f4')
        M = len(bases)
        self.same_cell = nnx.List([Residual(M + 2 * m, bases[m], seed=1042 + m - 1) for m in range(1, M)])

    @property
    def nspecies(self):
        return len(self.bases)

    @property
    def stats(self):
        dtype = 'f8' if self._stats_float64 else 'f4'
        return {name: np.asarray(value, dtype=dtype) for name, value in zip(('dgm_mean', 'dgm_std', 'ns_std'), self._stats)}

    def base_logits(self, x, dgm):
        """Pure base logits of each species, list of ``(B, nmax_m + 1)`` (anotherpipe ``_logits_with_poisson_base``)."""
        out = self.mlp(x)
        offset = sum(basis.shape[1] for basis in self.bases)
        toret, start = [], 0
        for m, (basis, t) in enumerate(zip(self.bases, self.tables)):
            res = jnp.matmul(out[..., start:start + basis.shape[1]], basis.T)
            start += basis.shape[1]
            p = out[..., offset + 4 * m:offset + 4 * m + 4]
            ln_mu = jnp.log(jnp.maximum(dgm[:, m:m + 1].astype('f4'), 1e-3)) + p[..., 0:1]
            gamma = jax.nn.softplus(p[..., 1:2] + 0.54132485)
            base = (-gamma * t['ln_fact'][None, :] + t['ns'][None, :] * ln_mu - jnp.exp(jnp.clip(ln_mu, -10., 6.))
                    + p[..., 2:3] * t['ln_np1'][None, :] - jax.nn.softplus(p[..., 3:4]) * t['n_norm_sq'][None, :])
            toret.append(base + res)
        return toret

    def same_cell_logits(self, logits, x, dgm, ns, m):
        """
        Logits of species ``m >= 1`` given the counts ``ns`` of the earlier species of the cell (training of the base model;
        anotherpipe ``_same_cell_features_m``).
        """
        dgm_norm = (dgm[:, :self.nspecies] - self.dgm_mean[None, :]) / (self.dgm_std[None, :] + 1e-6)
        res, mirror = [], []
        for prev in range(m):
            mu = jnp.sum(jax.nn.softmax(logits[prev], axis=-1) * self.tables[prev]['ns'][None, :], axis=-1, keepdims=True)
            eps = ns[:, prev].astype('f4').reshape(-1, 1) - mu
            norm, resnorm = eps / jnp.sqrt(jnp.maximum(mu, 0.1) + 1.), eps / (self.ns_std[prev] + 1e-6)
            res += [norm, resnorm]
            mirror += [-norm, -resnorm]
        return self.same_cell[m - 1](logits[m], jnp.concatenate([dgm_norm] + res, axis=-1), jnp.concatenate([dgm_norm] + mirror, axis=-1))

    def loss(self, x, dgm, ns):
        """Sum over species of the cross-entropy, the same-cell corrections fed the true counts."""
        logits = self.base_logits(x, dgm)
        toret = 0.
        for m in range(self.nspecies):
            lg = logits[m] if m == 0 else self.same_cell_logits(logits, x, dgm, ns, m)
            toret = toret + jnp.mean(optax.softmax_cross_entropy_with_integer_labels(lg, ns[:, m]))
        return toret


def scipy_gammaln(n):
    from scipy.special import gammaln
    return gammaln(n)


@nnx.jit
def _base_logits(base, x, dgm):
    return base.base_logits(x, dgm)


def base_logits_boxes(base, x, dgm, chunk_size=62208):
    """Base logits of all cells, per species ``(144,) * 3 + (nmax_m + 1,)``, in chunks of anotherpipe's size."""
    x, dgm = np.asarray(x), np.asarray(dgm).reshape(len(x), -1)
    out = [[] for _ in range(base.nspecies)]
    for start in range(0, len(x), chunk_size):
        sl = slice(start, start + chunk_size)
        for m, lg in enumerate(_base_logits(base, jnp.asarray(x[sl], dtype='f4'), jnp.asarray(dgm[sl], dtype='f4'))):
            out[m].append(np.asarray(lg, dtype='f4'))
    return [np.concatenate(o).reshape((ncells,) * 3 + (o[0].shape[-1],)) for o in out]


def base_means(boxes, n_chunks=4):
    """Mean count of the base distribution of each cell, ``(144,) * 3 + (M,)`` (slabs of ``144 // n_chunks`` along x)."""
    mu = np.empty(boxes[0].shape[:3] + (len(boxes),), dtype='f4')
    step = max(1, ncells // n_chunks)
    for m, box in enumerate(boxes):
        ns = jnp.arange(box.shape[-1], dtype='f4')
        for x0 in range(0, ncells, step):
            mu[x0:x0 + step, ..., m] = np.asarray(jnp.sum(jax.nn.softmax(jnp.asarray(box[x0:x0 + step]), axis=-1) * ns, axis=-1), dtype='f4')
    return mu


def _residuals(ns, mu, ns_std):
    """``(N - mu) / sqrt(max(mu, 0.1) + 1)`` and ``(N - mu) / (std + 1e-6)``, float32 NumPy (anotherpipe ``_compute_normalized_count_residuals``)."""
    res = ns.astype('f4') - mu
    return res / np.sqrt(np.maximum(mu, 0.1) + 1.), res / (ns_std + 1e-6)


def _octant_features_1(ns, dgm, ioctant, ns_std, dgm_mean, dgm_std, mu, all_neighbours=False):
    p = parities[ioctant]
    sl = (slice(p[0], ncells, 2), slice(p[1], ncells, 2), slice(p[2], ncells, 2))
    # with all_neighbours, the 26 neighbours in the order of octant 7's (all earlier): its correction applies
    earlier = set(parities) if all_neighbours else set(parities[:ioctant])
    offsets = [o for o in itertools.product([-1, 0, 1], repeat=3) if o != (0, 0, 0) and tuple((pp + oo) % 2 for pp, oo in zip(p, o)) in earlier]
    feats = [(dgm[sl] - dgm_mean) / (dgm_std + 1e-6)]
    if offsets:
        norm, resnorm = _residuals(ns, mu, ns_std)
        groups = {key: [] for key in ('face_ns', 'edge_ns', 'corner_ns', 'face_res', 'edge_res', 'corner_res')}
        for dx, dy, dz in offsets:
            shn = np.roll(np.roll(np.roll(norm, -dx, axis=0), -dy, axis=1), -dz, axis=2)[sl]
            shr = np.roll(np.roll(np.roll(resnorm, -dx, axis=0), -dy, axis=1), -dz, axis=2)[sl]
            feats += [shn, shr]
            shell = {1: 'face', 2: 'edge', 3: 'corner'}[dx * dx + dy * dy + dz * dz]
            groups[shell + '_ns'].append(shn); groups[shell + '_res'].append(shr)
        for group in groups.values():
            if group:
                arr = np.stack(group, axis=-1)
                feats.append(np.mean(arr, axis=-1))
                if len(group) > 1:
                    feats.append(np.std(arr, axis=-1))
    return np.stack(feats, axis=-1)


def octant_features(ns, dgm, ioctant, stats, mu, same_cell=0, all_neighbours=False):
    """
    Features of the odd correction in octant ``ioctant``, ``(72,) * 3 + (F,)``, float32 NumPy, from the counts drawn so far
    ``ns`` and the base means ``mu`` (``(144,) * 3 + (M,)``): per species, the standardized predicted count of the cell, the
    residuals of the neighbouring cells of earlier octants and their shell means and standard deviations; then the residuals
    of the ``same_cell`` earlier species of the same cell. A transcription of anotherpipe's ``gather_octant_nsclose_features``.
    With ``all_neighbours``, the residuals of all 26 neighbours, as for octant 7 (refinement sweeps).
    """
    p = parities[ioctant]
    sl = (slice(p[0], ncells, 2), slice(p[1], ncells, 2), slice(p[2], ncells, 2))
    M = ns.shape[-1]
    single = M == 1 and same_cell == 0
    get = lambda name, m: float(np.reshape(stats[name], -1)[m]) if single else float(np.float32(np.reshape(stats[name], -1)[m]))
    blocks = []
    if ioctant > 0 or all_neighbours:
        for m in range(M):
            blocks.append(_octant_features_1(ns[..., m], dgm[..., m], ioctant, get('ns_std', m), get('dgm_mean', m), get('dgm_std', m), mu[..., m], all_neighbours=all_neighbours))
    else:
        blocks.append(np.stack([(dgm[..., m][sl] - get('dgm_mean', m)) / (get('dgm_std', m) + 1e-6) for m in range(M)], axis=-1))
    if same_cell:
        same = []
        for m in range(same_cell):
            norm, resnorm = _residuals(ns[..., m], mu[..., m], get('ns_std', m))
            same += [norm[sl], resnorm[sl]]
        blocks.append(np.stack(same, axis=-1))
    return np.concatenate(blocks, axis=-1)


class OctantCounts(object):
    """
    The base model and the odd corrections, ``heads[ioctant][m]``, of each octant and species (``None`` for no correction;
    ``heads[0][m]``, ``m >= 1``, are the same-cell corrections of the first octant).
    """

    def __init__(self, base, heads):
        self.base, self.heads = base, heads

    def sample(self, x, dgm, seed, maxtotal=None, n_chunks=4, sweeps=0):
        """
        Draw the counts of a box, ``(144,) * 3 + (M,)`` int32, from its features ``x`` (``(144^3, F)``) and predicted counts
        ``dgm`` (``(144^3, M)``), with the random stream of anotherpipe: ``jax.random.key(seed)`` (5000 + phase in production),
        each octant (and species) drawn in ``n_chunks`` chunks, chunk ``i`` with ``fold_in(key, (ioctant * M + m) * n_chunks + i)``.
        ``sweeps``: refinement sweeps after the octant-by-octant pass, each octant redrawn with the correction of octant 7
        (trained conditioned on all 26 neighbours), conditioned on all its drawn neighbours; keys offset by 100000 (sweep + 1).
        """
        M = self.base.nspecies
        boxes = base_logits_boxes(self.base, x, dgm)
        mu = base_means(boxes, n_chunks=n_chunks)
        dgm = np.asarray(dgm, dtype='f4').reshape((ncells,) * 3 + (M,))
        key = jax.random.key(seed)
        noct = (ncells // 2)**3
        size = max(1, noct // n_chunks)
        ns = np.zeros((ncells,) * 3 + (M,), dtype='i2')
        stats = self.base.stats
        passes = [(ioctant, 0) for ioctant in range(8)] + [(ioctant, isweep + 1) for isweep in range(sweeps) for ioctant in range(8)]
        for ioctant, isweep in passes:
            p = parities[ioctant]
            sl = (slice(p[0], ncells, 2), slice(p[1], ncells, 2), slice(p[2], ncells, 2))
            for m in range(M):
                base = boxes[m][sl].reshape(noct, -1)
                if isweep:
                    head = self.heads[7][m]
                else:
                    head = self.heads[ioctant][m] if ioctant > 0 or m > 0 else None
                if head is not None:
                    kw = dict(same_cell=m if M > 1 else 0, all_neighbours=bool(isweep))
                    xx = octant_features(ns, dgm, ioctant, stats, mu, **kw).reshape(noct, -1)
                    mirror = octant_features(2. * mu - ns.astype('f4'), dgm, ioctant, stats, mu, **kw).reshape(noct, -1)
                draws = []
                for i in range(n_chunks):
                    s = slice(i * size, min(noct, (i + 1) * size))
                    logits = jnp.asarray(base[s])
                    if head is not None:
                        logits = _residual_logits(head, logits, jnp.asarray(xx[s]), jnp.asarray(mirror[s]))
                    index = ((ioctant * M + m) * n_chunks + i if M > 1 else ioctant * n_chunks + i) + 100000 * isweep
                    draws.append(np.asarray(jax.random.categorical(jax.random.fold_in(key, index), logits), dtype='i2'))
                ns[sl + (m,)] = np.concatenate(draws).reshape((ncells // 2,) * 3)
        ns = ns.astype('i4')
        if maxtotal is not None:
            ns = enforce_total(ns, maxtotal)
        return ns


def enforce_total(ns, maxtotal):
    """Lower the most numerous species of cells holding more than ``maxtotal`` galaxies in total."""
    ns = ns.copy()
    flat = ns.reshape(-1, ns.shape[-1])
    for icell in np.flatnonzero(flat.sum(axis=-1) > maxtotal):
        while flat[icell].sum() > maxtotal:
            m = np.argmax(flat[icell])
            flat[icell, m] -= min(flat[icell].sum() - maxtotal, max(1, flat[icell, m] // 2))
    return ns


# ---------------------------------------------------------------------------------------------------------------- training

def _epoch_scan(loss):
    """One jitted epoch: an ``nnx.scan`` of optimizer steps over the leading axis of the batches."""

    @nnx.jit
    def epoch(model, optimizer, batches):
        def step(carry, batch):
            model, optimizer = carry
            value, grads = nnx.value_and_grad(lambda model: loss(model, *batch))(model)
            optimizer.update(model, grads)
            return (model, optimizer), value
        return jnp.mean(nnx.scan(step, in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))((model, optimizer), batches)[1])

    return epoch


def _copy_params(model):
    return jax.tree.map(lambda x: jnp.array(x, copy=True), nnx.state(model, nnx.Param))


def _base_loss(model, x, dgm, ns):
    return model.loss(x, dgm, ns)


@nnx.jit
def _eval_base_chunk(model, x, dgm, ns):
    return model.loss(x, dgm, ns)


def eval_base(model, data, chunk_size=62208):
    """Validation loss of the base model: the mean of the losses of the full chunks of ``chunk_size`` cells."""
    n = len(data['x']) // chunk_size
    total = 0.
    for i in range(n):
        s = slice(i * chunk_size, (i + 1) * chunk_size)
        total += float(_eval_base_chunk(model, jnp.asarray(data['x'][s], dtype='f4'), jnp.asarray(data['dgm'][s], dtype='f4'), jnp.asarray(data['ns'][s], dtype='i4')))
    return total / n


def _head_loss(model, base, x, mirror, ns):
    return jnp.mean(optax.softmax_cross_entropy_with_integer_labels(model(base, x, mirror), ns))


_eval_head = nnx.jit(_head_loss)


def train_counts(train, val, bases, nepochs=120, nepochs_heads=45, seed=100, logger=None):
    """
    Train the count model on the training box and select it on the validation box, as anotherpipe's Stage 1 drivers do.

    ``train`` and ``val`` are dicts with ``x`` (features, ``(144^3, F)``), ``dgm`` (predicted counts, ``(144^3, M)``)
    and ``ns`` (true counts, ``(144^3, M)``).

    - Base model: AdamW (weight decay 5e-4), warmup-cosine 1e-4 -> 2e-3 -> 2e-5 (5 epochs of warmup), 120 epochs of batches of
      8192 cells (a fresh permutation each epoch, ``default_rng(seed)``); the state of best validation loss among epochs 1, 10, 20, ...
    - Octant corrections, one per octant (1..7) and species, each trained alone against the frozen base logits: AdamW (1e-3),
      warmup-cosine 5e-5 -> 1.5e-3 -> 1e-5 (3 epochs), 45 epochs of batches of 4096 cells; kept at the state of best validation
      loss among epochs 9, 18, ..., the zero (initial) correction included.
    """
    log = logger.info if logger is not None else print
    M = train['ns'].shape[-1]
    dgm64 = np.asarray(train['dgm'], dtype='f8').reshape(-1, M)
    ns64 = np.asarray(train['ns'], dtype='f8').reshape(-1, M)
    # anotherpipe passes these as float64 Python floats for one species, as float32 arrays for several
    cast = (lambda a: a) if M == 1 else (lambda a: a.astype('f4'))
    base = BaseCounts(train['x'].shape[-1], bases, (cast(dgm64.mean(axis=0)), cast(dgm64.std(axis=0))), cast(ns64.std(axis=0)))
    x = np.asarray(train['x']); dgm = np.asarray(train['dgm'], dtype='f4').reshape(-1, M); ns = np.asarray(train['ns'], dtype='i4').reshape(-1, M)
    n, batch = len(x), 8192
    nbatches = n // batch
    schedule = optax.warmup_cosine_decay_schedule(init_value=1e-4, peak_value=2e-3, warmup_steps=min(5, nepochs) * nbatches // (1 if nepochs > 5 else 2),
                                                  decay_steps=nepochs * nbatches, end_value=2e-5)
    optimizer = nnx.Optimizer(base, optax.adamw(learning_rate=schedule, weight_decay=5e-4), wrt=nnx.Param)
    epoch = _epoch_scan(_base_loss)
    rng = np.random.default_rng(seed)
    best, best_state = float('inf'), None
    for iepoch in range(1, nepochs + 1):
        perm = rng.permutation(n)[:nbatches * batch].reshape(nbatches, batch)
        loss = float(epoch(base, optimizer, (jnp.asarray(x[perm], dtype='f4'), jnp.asarray(dgm[perm], dtype='f4'), jnp.asarray(ns[perm], dtype='i4'))))
        if iepoch % 10 == 0 or iepoch == 1 or iepoch == nepochs:
            value = eval_base(base, val)
            if value < best:
                best, best_state = value, _copy_params(base)
            log('Count base model, epoch {:d}: train loss {:.5f}, validation loss {:.5f}'.format(iepoch, loss, value))
    nnx.update(base, best_state)
    log('Count base model: validation loss {:.5f}'.format(best))

    def box_inputs(d):
        boxes = base_logits_boxes(base, d['x'], d['dgm'])
        # the drivers take the means in slabs of 18 along x
        mu = base_means(boxes, n_chunks=8)
        ns = np.asarray(d['ns']).reshape((ncells,) * 3 + (M,))
        return boxes, mu, ns, np.asarray(d['dgm'], dtype='f4').reshape((ncells,) * 3 + (M,))

    tr, va = box_inputs(train), box_inputs(val)
    heads = [[None] + [base.same_cell[m - 1] for m in range(1, M)]] + [[None] * M for _ in range(7)]
    noct, batch = (ncells // 2)**3, 4096
    nbatches = noct // batch
    epoch = _epoch_scan(_head_loss)
    for ioctant in range(1, 8):
        p = parities[ioctant]
        sl = (slice(p[0], ncells, 2), slice(p[1], ncells, 2), slice(p[2], ncells, 2))
        for m in range(M):
            inputs = []
            for boxes, mu, nsb, dgmb in (tr, va):
                same = m if M > 1 else 0
                xx = octant_features(nsb, dgmb, ioctant, base.stats, mu, same_cell=same).reshape(noct, -1)
                mirror = octant_features(2. * mu - nsb.astype('f4'), dgmb, ioctant, base.stats, mu, same_cell=same).reshape(noct, -1)
                inputs.append(tuple(jnp.asarray(a, dtype=t) for a, t in ((boxes[m][sl].reshape(noct, -1), 'f4'), (xx, 'f4'), (mirror, 'f4'), (nsb[sl + (m,)].reshape(noct), 'i4'))))
            head = Residual(inputs[0][1].shape[-1], bases[m], seed=42 + ioctant if M == 1 else 42 + 10 * ioctant + m)
            schedule = optax.warmup_cosine_decay_schedule(init_value=5e-5, peak_value=1.5e-3, warmup_steps=min(3, nepochs_heads) * nbatches // (1 if nepochs_heads > 3 else 2),
                                                          decay_steps=nepochs_heads * nbatches, end_value=1e-5)
            optimizer = nnx.Optimizer(head, optax.adamw(learning_rate=schedule, weight_decay=1e-3), wrt=nnx.Param)
            rng = np.random.default_rng(1000 + 10 * ioctant if M == 1 else 1000 + 10 * ioctant + m)
            initial = best = float(_eval_head(head, *inputs[1]))
            best_state = _copy_params(head)
            for iepoch in range(1, nepochs_heads + 1):
                perm = jnp.asarray(rng.permutation(noct)[:nbatches * batch].reshape(nbatches, batch), dtype='i4')
                epoch(head, optimizer, tuple(a[perm] for a in inputs[0]))
                if iepoch % 9 == 0 or iepoch == nepochs_heads:
                    value = float(_eval_head(head, *inputs[1]))
                    if value < best:
                        best, best_state = value, _copy_params(head)
            nnx.update(head, best_state)
            log('Count octant {:d}, species {:d}: validation loss {:.5f} -> {:.5f}'.format(ioctant, m, initial, best))
            heads[ioctant][m] = head
    return OctantCounts(base, heads)
