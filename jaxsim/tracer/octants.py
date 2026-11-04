r"""
The octant decomposition, and the batches of cells the models are trained and evaluated on.

The cells are split into 8 sub-lattices by the parity of their indices, :math:`p = (c_{x} \bmod 2, c_{y} \bmod 2,
c_{z} \bmod 2)`, octant ``i`` having parity ``(i % 2, i // 2 % 2, i // 4)``. No two cells of a sub-lattice are
neighbours, so all cells of an octant are generated in parallel, conditioned on the galaxies of the neighbouring cells
of the earlier octants (the *surround*): octant 0 sees none, octant 7 all 26 neighbours.
"""

import itertools
import functools

import numpy as np
import jax
from jax import numpy as jnp

from . import packing
from .fields import ncells, neighbour_counts, cell_stencils
from .catalogs import gather_slots


parities = [(i % 2, (i // 2) % 2, (i // 4) % 2) for i in range(8)]
neighbour_offsets = [o for o in itertools.product([-1, 0, 1], repeat=3) if o != (0, 0, 0)]


def octant_offsets(ioctant):
    """Offsets :math:`o` of the neighbouring cells :math:`c - o` that belong to earlier octants."""
    earlier = set(parities[:ioctant])
    p = parities[ioctant]
    return [o for o in neighbour_offsets if tuple((pp + oo) % 2 for pp, oo in zip(p, o)) in earlier]


def octant_cells(ioctant):
    """Flat (C order) indices of the cells of octant ``ioctant``."""
    p = parities[ioctant]
    grid = np.arange(ncells**3).reshape((ncells,) * 3)
    return grid[p[0]::2, p[1]::2, p[2]::2].ravel()


def unravel(cells):
    return jnp.stack(jnp.unravel_index(cells, (ncells,) * 3), axis=-1).astype('i4')


def build_surround(device, cells, offsets, nobmax, capacity, maxdist=0.8):
    r"""
    Galaxies of the cells :math:`c - o` for ``o`` in ``offsets``, within ``maxdist`` (in cell units, along every axis) of
    the centre of each target cell :math:`c`, the first ``capacity`` in (offset, slot) order.

    Returns ``(B, capacity, 7)``: ``[flag, q, v]`` with ``flag`` 1 + species (0 for empty slots), ``q`` the position
    relative to the centre of the target cell, ``v`` the velocity; and the number of galaxies left out, per cell.
    """
    xyz = unravel(cells)
    parts, valids = [], []
    for o in offsets:
        neighbour = (xyz - jnp.asarray(o)) % ncells
        flat = jnp.ravel_multi_index(tuple(neighbour.T), (ncells,) * 3, mode='wrap')
        posvels, species, mask = gather_slots(device, flat, nobmax)
        q = posvels[..., :3] - jnp.asarray(o, dtype='f4') - 0.5
        valid = mask & jnp.all(jnp.abs(q) < maxdist, axis=-1)
        parts.append(jnp.concatenate([(1. + species)[..., None], q, posvels[..., 3:]], axis=-1))
        valids.append(valid)
    parts, valids = jnp.concatenate(parts, axis=1), jnp.concatenate(valids, axis=1)
    ncandidates = valids.shape[1]
    capacity = min(capacity, ncandidates)
    # keep the first valid candidates, in order
    score = jnp.where(valids, ncandidates - jnp.arange(ncandidates), -1)
    score, index = jax.lax.top_k(score, capacity)
    surround = jnp.where((score >= 0)[..., None], jnp.take_along_axis(parts, index[..., None], axis=1), 0.)
    return surround, jnp.sum(valids, axis=1) - jnp.sum(score >= 0, axis=1)


# Flat dark matter features of the Stage 2 model, in this order
flat_keys = ('dgmfeatures', 'finedgm', 'Nsclose', 'biasfields', 'sij', 'kikjd', 'kid', 'Ns', 'massvels', 'finemassvels')


def raw_cell_features(grids, dgm, ns, cells):
    """
    Unstandardized per-cell arrays of the cells ``cells``: the :data:`flat_keys`, with the matter velocities relative to
    that of the cell (Galilean invariance), and the uncentred ``massvels`` and ``finemassvels_pad`` the layers read.
    ``grids`` is :meth:`~jaxsim.tracer.fields.DarkMatterFields.grids`.
    """
    xyz = unravel(cells)
    raw = cell_stencils(grids, xyz, dgm=dgm)
    massvels, finemassvels = raw['massvels'], raw['finemassvels']
    center = massvels[:, 1, 1, 1, :]
    toret = {name: raw[name] for name in ('biasfields', 'sij', 'kikjd', 'kid', 'dgmfeatures', 'finedgm')}
    toret['Ns'] = ns[tuple(xyz.T)].astype('f4')
    toret['Nsclose'] = neighbour_counts(ns, xyz).astype('f4')
    toret['massvels'] = massvels - center[:, None, None, None, :]
    toret['finemassvels'] = finemassvels - center[:, None, None, None, :]
    layers = {'massvels': massvels, 'finemassvels_pad': raw['finemassvels_pad'], 'finedgm_pad': raw['finedgm_pad']}
    # padded sub-cell fields, interpolated at the galaxy positions by the CNF (option subcell): derivatives, and the
    # sub-cell matter velocities relative to the cell's; standardized in _make_batch
    layers.update({name + '_pad': raw[name + '_pad'] for name in ('kid', 'kikjd', 'sij')})
    layers['finemassvels_rel_pad'] = raw['finemassvels_pad'] - center[:, None, None, None, :]
    return toret, layers


def compute_meanstd(fields, dgm, ns):
    """
    Scalar mean and standard deviation of each flat feature, pooled over its components, on a whole box, from the grids:
    the matter velocities relative to the cell's (as the features), the sub-cell tensors over their 9 components (the
    Frobenius norm), ``Ns`` for ``Nsclose`` too.
    """
    from .counts import _mean_std, _full_tensor
    massvels = np.asarray(fields.massvels)
    cell = np.repeat(np.repeat(np.repeat(massvels, 2, axis=0), 2, axis=1), 2, axis=2)
    toret = {'dgmfeatures': _mean_std(dgm), 'finedgm': _mean_std(np.asarray(fields.ldfine)), 'Ns': _mean_std(ns),
             'biasfields': _mean_std(fields.biasfields), 'sij': _mean_std(_full_tensor(np.asarray(fields.sij))),
             'kikjd': _mean_std(_full_tensor(np.asarray(fields.kikjd))), 'kid': _mean_std(fields.kid),
             'massvels': _centred_mean_std(massvels), 'finemassvels': _mean_std(np.asarray(fields.subvels) - cell)}
    toret['Nsclose'] = toret['Ns']
    return {name: (float(m), float(s)) for name, (m, s) in toret.items()}


def _centred_mean_std(massvels):
    """Mean and standard deviation of the ``massvels`` features: the 3^3 stencil of the cell velocities minus the cell's."""
    s, s2, n = 0., 0., 0
    for o in itertools.product([-1, 0, 1], repeat=3):
        d = np.roll(massvels, o, axis=(0, 1, 2)).astype('f8') - massvels
        s, s2, n = s + d.sum(), s2 + (d**2).sum(), n + d.size
    mean = s / n
    return np.float32(mean), np.float32(np.sqrt(s2 / n - mean**2))


def standardize(raw, meanstd):
    """Concatenate the standardized :data:`flat_keys`, ``(B, F)``; ``meanstd[name]`` is a ``(mean, std)`` pair."""
    return jnp.concatenate([((raw[name] - meanstd[name][0]) / jnp.maximum(meanstd[name][1], 1e-6)).reshape(raw[name].shape[0], -1) for name in flat_keys], axis=-1)


@functools.partial(jax.jit, static_argnames=['offsets', 'nobmax', 'capacity', 'maxdist', 'targets'])
def _make_batch(arrays, cells, offsets=(), nobmax=None, capacity=None, maxdist=None, targets=False):
    raw, layers = raw_cell_features(arrays['grids'], arrays['dgm'], arrays['ns'], cells)
    meanstd = arrays['meanstd']
    sub = [(layers.pop(name + '_pad') - meanstd[name][0]) / jnp.maximum(meanstd[name][1], 1e-6) for name in ('kid', 'kikjd', 'sij')]
    sub.append((layers.pop('finemassvels_rel_pad') - meanstd['finemassvels'][0]) / jnp.maximum(meanstd['finemassvels'][1], 1e-6))
    layers['subcell_pad'] = jnp.concatenate(sub, axis=-1)  # (B, 4, 4, 4, 18)
    context = dict(features=standardize(raw, meanstd), **layers)
    if offsets:
        context['surround'] = build_surround(arrays['catalog'], cells, offsets, nobmax, capacity, maxdist=maxdist)[0]
    else:
        # the first octant has no neighbour galaxies: an empty surround makes every surround term exactly zero, and keeps
        # the shapes of the other octants (one compilation)
        context['surround'] = jnp.zeros((cells.shape[0], capacity, 7), dtype='f4')
    toret = dict(cells=context, ns=arrays['ns'].reshape(-1, arrays['ns'].shape[-1])[cells])
    if targets:
        toret['posvels'] = gather_slots(arrays['catalog'], cells, nobmax)[0]
    return toret


class OctantData(object):
    """
    Everything needed to build batches of cells for one box: dark matter fields, predicted mean counts ``dgm``, galaxy
    counts ``ns`` (truth for training, Stage 1 for generation), the catalog the surround is read from, standardization.

    Cells are packed in buckets by occupancy (:mod:`~jaxsim.tracer.packing`); the number of cells of each bucket is
    static for :func:`jax.jit`. :meth:`reserve` sizes it for all batches of an epoch (or of an octant's generation) at
    once, which bounds the recompilations to one per epoch at most; a batch needing more grows it anyway, so that no cell
    is ever left out.
    """

    def __init__(self, fields, dgm, ns, catalog, meanstd, nobmax, surround_capacity, maxdist=0.8):
        self.meanstd = meanstd
        self.ns = jnp.asarray(np.asarray(ns).reshape((ncells,) * 3 + (-1,)), dtype='i4')
        self.catalog = catalog
        self.device = catalog.to_device()
        # device arrays read by the jitted batch construction: passed as arguments, never captured as constants
        self.arrays = dict(grids=fields.grids(), dgm=jnp.asarray(dgm), ns=self.ns, catalog=self.device,
                           meanstd={name: jnp.asarray(value, dtype='f4') for name, value in meanstd.items()})
        self.nobmax, self.surround_capacity, self.maxdist = nobmax, surround_capacity, maxdist
        self.widths = packing.bucket_widths(nobmax)
        self._ntot = np.asarray(self.catalog.ntot)
        self.capacities = {}

    @property
    def nspecies(self):
        return self.ns.shape[-1]

    def update_catalog(self, posvels):
        """Replace the galaxies the surround is read from (generation, octant after octant)."""
        self.device['posvels'] = posvels
        self.arrays['catalog'] = self.device

    def _capacities(self, ntots):
        # by batch size; grown, with a margin of 1/8 (rounded to 8), when any of the batches ``ntots`` needs more
        size = ntots[0].size
        current = self.capacities.get(size, (0,) * len(self.widths))
        need = packing.plan_capacities(ntots, self.widths, multiple=1)
        if all(n <= c for n, c in zip(need, current)):
            return current
        grown = tuple(c if n <= c else int(-(-(n + n // 8) // 8) * 8) for n, c in zip(need, current))
        self.capacities[size] = grown
        return grown

    def reserve(self, batches):
        """Size the buckets for all ``batches`` (an iterable of flat cell index arrays, of one size)."""
        batches = list(batches)
        if batches:
            self._capacities([self._ntot[np.asarray(cells)] for cells in batches])

    def batch(self, cells, ioctant, targets=False, all_neighbours=False):
        """
        The batch of cells ``cells``: the cell context of the layers, the bucket index, and with ``targets`` the
        galaxies of the cells, ``posvels`` ``(B, nobmax, 6)``. The surround holds the galaxies of the neighbouring cells of
        earlier octants, or with ``all_neighbours`` of all 26 neighbours (as for octant 7).
        """
        cells = np.asarray(cells)
        offsets = tuple(neighbour_offsets) if all_neighbours else tuple(octant_offsets(ioctant))
        toret = _make_batch(self.arrays, jnp.asarray(cells, dtype='i4'), offsets=offsets, nobmax=self.nobmax,
                            capacity=self.surround_capacity, maxdist=self.maxdist, targets=targets)
        ntot = self._ntot[cells]
        toret['index'] = packing.make_index(ntot, self.widths, self._capacities([ntot]))
        return toret
