r"""
Stage 2: the sub-grid flow model of one octant (:class:`SubgridFlow`), its training and the generation of a box.

Training per octant runs in two stages on the training box, with the truth for the target cells and their surround:

1. the position spline and the velocity flow, by maximum likelihood (the CNF being the identity);
2. the CNF, by flow matching between the spline output --- paired to the galaxies of each cell (and species) by an
   exact assignment minimizing the squared distances --- and the galaxy positions, the other layers frozen.

As anotherpipe's production, the octants are trained in two independent chains, 7 -> 6 -> 5 -> 4 and 3 -> 2 -> 1 -> 0
(:data:`~jaxsim.tracer_pat.pipeline.flow_chains`), each from his initial weights, each octant continuing from the previous
one's weights and saved as that octant's model; the parameters of a model do not depend on the octant, octant 0 just
seeing no surround.
"""

import math
import time
import logging

import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax

from . import packing, flows
from .octants import octant_cells
from .catalogs import scatter_slots


logger = logging.getLogger('SubgridFlow')


class SubgridFlow(nnx.Module):
    """
    Position spline, CNF and velocity flow of one octant.

    Parameters
    ----------
    nfeatures : int
        Number of flat dark matter features.
    nobmax : int
        Number of slots per cell.
    nspecies : int, default=1
    seed : int, default=0
    """

    def __init__(self, nfeatures, nobmax, *, nspecies=1, seed=0, spline=None, cnf=None, velocity=None):
        rngs = nnx.Rngs(seed)
        self.nobmax, self.nspecies = nobmax, nspecies
        self.widths = packing.pat_bucket_dims(1, nobmax, nspecies)[0]
        self.spline = flows.PositionSpline(nfeatures, nspecies=nspecies, **(spline or {}), rngs=rngs)
        self.cnf = flows.PositionCNF(nfeatures, nspecies=nspecies, **(cnf or {}), rngs=rngs)
        self.velocity = flows.VelocityFlow(nfeatures, nspecies=nspecies, **(velocity or {}), rngs=rngs)

    def buckets(self, batch):
        return packing.Buckets(batch['index'], self.widths, batch['ns'], batch.get('species_ns', None) if self.nspecies > 1 else None)

    def nll(self, batch):
        r"""Minus twice the log-likelihood of the galaxies of a cell under the spline and velocity flow, averaged over cells."""
        buckets = self.buckets(batch)
        cells = batch['cells']
        y = batch['posvels']
        logdet = self.spline.inverse(y[..., :3], cells, buckets)[1]
        positions = buckets.gather(y[..., :3])
        dv = [v - vm for v, vm in zip(buckets.gather(y[..., 3:]), flows.mass_velocity(cells, buckets, positions))]
        base, logdets = self.velocity.inverse(dv, positions, cells, buckets)
        logp = [ld - 0.5 * jnp.sum(jnp.where(mask[..., None], u**2 + math.log(2. * math.pi), 0.), axis=(-2, -1))
                for ld, u, (idx, width, mask, species) in zip(logdets, base, buckets)]
        logp = logdet + flows.scatter_logdet(logp, buckets)
        return -2. * jnp.mean(logp)

    def spline_samples(self, batch, key):
        """Output of the position spline for base uniforms drawn with ``key``: the start of the CNF."""
        x = jax.random.uniform(key, batch['posvels'].shape[:2] + (3,), dtype='f4')
        return self.spline.forward(x, batch['cells'], self.buckets(batch))

    def fm_loss(self, batch, x0, key, ntsamples=2):
        """
        Flow matching loss of the CNF, from the paired spline samples ``x0``; times as anotherpipe (``CNFLayer.fm``):
        stratified, :math:`(u_{k} + k) / K` with one uniform per cell and sample, ``uniform(key, (B, K))``.
        """
        times = (jax.random.uniform(key, (batch['ns'].shape[0], ntsamples), dtype='f4') + jnp.arange(ntsamples, dtype='f4')) * (1. / ntsamples)
        return self.cnf.flow_matching_loss(batch['posvels'][..., :3], x0, batch['cells'], self.buckets(batch), times, nobmax=self.nobmax)

    def generate(self, batch, key, velocity_positions=None, noise=None):
        r"""
        Positions and velocities ``(B, nobmax, 6)`` of the galaxies of the cells of ``batch``.

        With ``velocity_positions='final'``, the velocity flow sees the final (CNF) positions, as in training, where it sees
        the true positions. ``'blend'`` is the rule of anotherpipe at commit 239e676: positions interpolated between the
        spline output and the CNF output, by :math:`\alpha = \mathrm{clip}((N_{c,s} - 8) / 14, 0, 0.65)`, :math:`N_{c,s}`
        being the number of galaxies of the same species in the cell, and pairs of galaxies of different species at the
        spline output. The spline output has almost no close pairs within a cell (as anotherpipe's), and the velocity
        flow, trained on the true positions, then draws velocities 10-15% too small in cells of 2 to 16 galaxies; the
        anotherpipe production catalogs of LRG z = 0.5 have the velocity dispersion of the final positions.
        ``noise``: the base uniforms and normals ``(B, nobmax, 3)`` (default :func:`generation_noise` of ``key``).
        ``'cross'``: the final positions, except for pairs of galaxies of different species, at the spline output (as in
        ``'blend'``), which keeps the close cross-species pairs the CNF creates from inflating the velocity dispersion;
        the same as ``'final'`` for one species. ``'pre'``: the spline output for all (the "SAVel@PreCNF" of anotherpipe's
        LRG z = 0.5 production catalogs).
        """
        buckets = self.buckets(batch)
        cells = batch['cells']
        shape = (batch['ns'].shape[0], self.nobmax, 3)
        if noise is None:
            noise = generation_noise(key, shape)
        pre = self.spline.forward(noise[0], cells, buckets)
        post = self.cnf.forward(pre, cells, buckets)
        pres, posts = buckets.gather(pre), buckets.gather(post)
        positions, pos_cross = posts, None
        if velocity_positions is None:
            from .conventions import fixed
            velocity_positions = 'cross' if fixed('velocity') else 'blend'
        if velocity_positions == 'blend':
            positions = []
            for p0, p1, ns, (idx, width, mask, species) in zip(pres, posts, buckets.ns, buckets):
                same = jnp.take_along_axis(ns, species, axis=-1)[..., None].astype('f4')
                alpha = jnp.clip((same - 8.) / 14., 0., 0.65)
                positions.append((1. - alpha) * p0 + alpha * p1)
            pos_cross = pres if self.nspecies > 1 else None
        elif velocity_positions == 'cross' and self.nspecies > 1:
            pos_cross = pres
        elif velocity_positions == 'pre':
            positions, pos_cross = pres, None
        u = buckets.gather(noise[1])
        dv = self.velocity.forward(u, positions, cells, buckets, pos_cross=pos_cross)
        v = [d + vm for d, vm in zip(dv, flows.mass_velocity(cells, buckets, posts))]
        out = jnp.concatenate([post, jnp.zeros(shape)], axis=-1)
        return buckets.scatter(out, [jnp.concatenate([p, vv], axis=-1) for p, vv in zip(posts, v)])


def generation_noise(key, shape):
    """
    Base uniforms (positions) and normals (velocities), as anotherpipe (``coordinatemodel2.flowgenbatch``): from
    ``split(key)``, drawn in double precision (his process runs with ``jax_enable_x64``, set on importing his package,
    and these draws have no explicit dtype), then rounded to single precision.
    """
    poskey, velkey = jax.random.split(key)
    with jax.enable_x64(True):
        x = jax.random.uniform(poskey, shape, dtype='f8').astype('f4')
        u = jax.random.normal(velkey, shape, dtype='f8').astype('f4')
    return x, u


stage_filters = {'nll': nnx.All(nnx.Param, nnx.Any(nnx.PathContains('spline'), nnx.PathContains('velocity'))),
                 'fm': nnx.All(nnx.Param, nnx.PathContains('cnf'))}


@nnx.jit(static_argnames=['stage'])
def train_step(model, optimizer, batch, x0=None, key=None, stage='nll'):
    wrt = stage_filters[stage]

    def loss(model):
        if stage == 'nll':
            return model.nll(batch)
        return model.fm_loss(batch, x0, key)

    value, grads = nnx.value_and_grad(loss, argnums=nnx.DiffState(0, wrt))(model)
    optimizer.update(model, grads)
    return value


@nnx.jit
def _spline_samples(model, batch, key):
    return model.spline_samples(batch, key)


@nnx.jit(static_argnames=['velocity_positions'])
def _generate(model, batch, noise, velocity_positions=None):
    return model.generate(batch, None, velocity_positions=velocity_positions, noise=noise)


def optimal_pairing(x0, y, ns, wall_clip=1e-3):
    r"""
    anotherpipe's within-cell optimal transport (``coordinatemodel2._within_cell_ot_batch``): the spline samples ``x0`` and
    the data ``y`` clipped to the CNF walls, then the samples of each cell (and species) permuted to minimize
    :math:`\sum_{i} |y_{i} - x_{0, \pi(i)}|^{2}` (float32 costs; for two galaxies, swapped only if strictly better).
    Returns the clipped, permuted samples. ``x0``, ``y`` are ``(B, nobmax, 3)`` NumPy arrays, ``ns`` ``(B, M)``.
    """
    from scipy.optimize import linear_sum_assignment
    x0 = np.clip(np.asarray(x0, dtype='f4'), np.float32(wall_clip), np.float32(1. - wall_clip))
    y = np.clip(np.asarray(y, dtype='f4'), np.float32(wall_clip), np.float32(1. - wall_clip))
    starts = np.concatenate([np.zeros_like(ns[:, :1]), np.cumsum(ns, axis=-1)], axis=-1)
    toret = x0.copy()
    for b, s0, s1 in [(b, s0, s1) for b in range(ns.shape[0]) for s0, s1 in zip(starts[b, :-1], starts[b, 1:]) if s1 - s0 > 1]:
        cost = np.sum((y[b, s0:s1, None, :] - x0[b, None, s0:s1, :])**2, axis=-1)
        if s1 - s0 == 2:
            if cost[0, 1] + cost[1, 0] < cost[0, 0] + cost[1, 1]:
                toret[b, [s0, s0 + 1]] = x0[b, [s0 + 1, s0]]
        else:
            col = linear_sum_assignment(cost)[1]
            toret[b, s0:s1] = x0[b, s0 + col]
    return toret


# one transformation for every optimizer: the learning rate is a state, set before each step, so that a new octant or stage
# (a new schedule) does not change the static part of the jitted step, which would recompile it
_radam = optax.inject_hyperparams(optax.radam)(learning_rate=0.)


class Optimizer(object):
    """RAdam on the parameters of ``stage``, with a warmup-cosine learning rate starting at 0, :meth:`step` before each update."""

    def __init__(self, model, stage, learning_rate, nsteps, warmup):
        self.schedule = optax.warmup_cosine_decay_schedule(init_value=0., peak_value=learning_rate, warmup_steps=warmup,
                                                           decay_steps=nsteps, end_value=0.)
        self.optimizer = nnx.Optimizer(model, _radam, wrt=stage_filters[stage])
        self.count = 0

    def step(self):
        self.optimizer.opt_state.hyperparams['learning_rate'][...] = self.schedule(self.count)
        self.count += 1
        return self.optimizer


def make_optimizer(model, stage, learning_rate, nsteps, warmup):
    return Optimizer(model, stage, learning_rate, nsteps, warmup)


class EpochStream(object):
    """
    Batches of training cells, as anotherpipe's ``_InMemoryBatchDataset.shuffle``: each call returns a quarter of a random
    permutation of the box (``default_rng(base_seed)`` at first), a new permutation, ``default_rng(base_seed + 1000 c + seed)``,
    being drawn at the start of each cycle ``c`` of four calls; the state is shared by the two phases of an octant.
    """

    def __init__(self, ncells, batch_size, nbatches, base_seed):
        self.ncells, self.batch_size, self.nbatches, self.base_seed = ncells, batch_size, nbatches, base_seed
        self.size = batch_size * nbatches
        self.master = np.random.default_rng(base_seed).permutation(ncells).astype(np.int32)
        self.calls, self.cycles = 0, 0

    def shuffle(self, seed=None):
        quarters = max(1, self.ncells // self.size)
        quarter = self.calls % quarters
        if self.calls > 0 and quarter == 0:
            self.cycles += 1
            self.master = np.random.default_rng(self.base_seed + 1000 * self.cycles + (int(seed) if seed is not None else 0)).permutation(self.ncells).astype(np.int32)
        self.calls += 1
        cells = self.master[quarter * self.size:(quarter + 1) * self.size]
        return [cells[i * self.batch_size:(i + 1) * self.batch_size] for i in range(self.nbatches)]


def _shuffle_seed(key):
    return int(jax.random.randint(key, (), 0, np.iinfo(np.int32).max, dtype=jnp.int32))


def train_octant(model, data, ioctant, epochs=2, learning_rate=4e-4, batch_size=1728, nbatches=432, warmup=0.2,
                 ntsamples=2, newx0step=2):
    """
    Train ``model`` for octant ``ioctant`` on ``data`` (an :class:`~jaxsim.tracer_pat.octants.OctantData` of the training box,
    with the truth catalog), as anotherpipe (nb/run_singletracer_cnf_dr2.py, ``jaxopt.stochfit``): ``epochs`` of maximum
    likelihood of the spline and velocity flow (batch statistics in the normalization layers; batches of epoch ``j`` from
    ``shuffle(seed=j)``), then ``epochs`` of flow matching of the CNF (running statistics), with the key
    ``key(202 + octant)``: spline samples and batches drawn first, then refreshed every ``newx0step`` epochs. Each phase has
    a fresh RAdam, warmup-cosine from 0 (``warmup`` epochs) to 0.
    """
    from .fields import ncells
    stream = EpochStream(ncells**3, batch_size, nbatches, base_seed=42 + ioctant)
    nsteps = epochs * nbatches
    warmup = int(round(warmup * nbatches))
    # phase 1: spline and velocity flow
    model.train()
    optimizer = make_optimizer(model, 'nll', learning_rate, nsteps, warmup)
    for iepoch in range(epochs):
        t0, losses = time.time(), []
        for cells in stream.shuffle(seed=iepoch):
            losses.append(train_step(model, optimizer.step(), data.batch(cells, ioctant, None, targets=True), stage='nll'))
        loss = float(np.mean(jax.device_get(losses)))
        logger.info('Octant {:d}, stage nll, epoch {:d}: loss {:.5f} ({:.1f} s)'.format(ioctant, iepoch, loss, time.time() - t0))
        if not np.isfinite(loss):
            raise FloatingPointError('non-finite loss in octant {:d}, stage nll, epoch {:d}'.format(ioctant, iepoch))
    # phase 2: CNF, the other layers frozen with their running statistics
    model.eval()
    optimizer = make_optimizer(model, 'fm', learning_rate, nsteps, warmup)
    key = jax.random.key(202 + ioctant)

    def pairs(batches, key):
        t0, toret = time.time(), []
        for cells in batches:
            key, subkey = jax.random.split(key)
            batch = data.batch(cells, ioctant, None, targets=True)
            x0 = _spline_samples(model, batch, jax.random.split(subkey)[0])
            toret.append(optimal_pairing(np.asarray(x0), np.asarray(batch['posvels'][..., :3]), np.asarray(data.ns.reshape(-1, data.nspecies))[cells]))
        logger.info('Octant {:d}: paired spline samples in {:.1f} s'.format(ioctant, time.time() - t0))
        return toret

    batches = stream.shuffle(seed=_shuffle_seed(jax.random.fold_in(jax.random.fold_in(key, 0), 1)))
    x0s = pairs(batches, jax.random.split(key, 3)[0])
    for iepoch in range(epochs):
        epoch_key = jax.random.fold_in(key, iepoch)
        if iepoch != 0 and iepoch % newx0step == 0:
            batches = stream.shuffle(seed=_shuffle_seed(jax.random.fold_in(epoch_key, 1)))
            x0s = pairs(batches, jax.random.fold_in(epoch_key, 0))
        t0, losses = time.time(), []
        for ibatch, (cells, x0) in enumerate(zip(batches, x0s)):
            losses.append(train_step(model, optimizer.step(), data.batch(cells, ioctant, None, targets=True), x0=jnp.asarray(x0),
                                     key=jax.random.fold_in(epoch_key, ibatch), stage='fm'))
        loss = float(np.mean(jax.device_get(losses)))
        logger.info('Octant {:d}, stage fm, epoch {:d}: loss {:.6f} ({:.1f} s)'.format(ioctant, iepoch, loss, time.time() - t0))
        if not np.isfinite(loss):
            raise FloatingPointError('non-finite loss in octant {:d}, stage fm, epoch {:d}'.format(ioctant, iepoch))
    model.eval()


def generate_box(states, model, data, seed, chunk_size=5832, velocity_positions=None):
    """
    Generate the galaxies of all cells of ``data`` (whose catalog is :meth:`~jaxsim.tracer_pat.catalogs.CellCatalog.empty`
    with the Stage 1 counts), octant after octant; ``states[i]`` are the weights of octant ``i``, as pure dicts
    (``nnx.state(model).to_pure_dict()`` copied to NumPy): ``nnx.state`` itself returns live references, which a later
    ``nnx.update`` overwrites, so that a list of them would hold the last octant's weights only.
    As anotherpipe (``octantgen.generate_octant``): the cells of an octant in C order, in chunks of ``chunk_size``, chunk
    ``i`` with the ``i``-th of ``split(PRNGKey(8 seed + octant), nchunks)``.
    """
    for ioctant in range(8):
        cells = octant_cells(ioctant)
        nchunks = len(cells) // chunk_size
        subkeys = jax.random.split(jax.random.PRNGKey(8 * seed + ioctant), nchunks)
        state = nnx.state(model)
        nnx.replace_by_pure_dict(state, states[ioctant])
        nnx.update(model, state)
        model.eval()
        t0 = time.time()
        for ichunk in range(nchunks):
            chunk = cells[ichunk * chunk_size:(ichunk + 1) * chunk_size]
            batch = data.batch(chunk, ioctant, None)
            noise = generation_noise(subkeys[ichunk], (len(chunk), model.nobmax, 3))
            out = _generate(model, batch, noise, velocity_positions=velocity_positions)
            data.update_catalog(scatter_slots(data.device, jnp.asarray(chunk), out, data.nobmax))
        logger.info('Generated octant {:d} in {:.1f} s'.format(ioctant, time.time() - t0))
    data.catalog.posvels = np.asarray(data.device['posvels'])
    return data.catalog
