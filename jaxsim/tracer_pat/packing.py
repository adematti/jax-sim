r"""
Packing of the cells of a batch by occupancy.

The galaxies of a cell fill the first :math:`N_\mathrm{tot}` of its ``nobmax`` slots, and most cells hold a handful of
galaxies while ``nobmax`` is set by the richest clusters (104 slots for LRG at :math:`z = 0.5`, 248 for three tracers).
Every within-cell operation --- attention, pair sums --- is quadratic in the number of slots, so the cells are packed in
buckets of increasing width, each cell going to the narrowest bucket that holds it, and each bucket is evaluated densely.
This is exact: slots beyond a cell's last galaxy are masked in every operation.

The number of cells of each bucket has to be static for :func:`jax.jit`. The pipeline uses anotherpipe's 5-bucket scheme,
sized from the batch size alone (:func:`pat_bucket_dims`, :func:`pat_index`), which could leave cells out silently; the
batches raise instead if any cell does not fit (never seen in production). :func:`plan_capacities` plans them from the
counts of every batch a run will see, so that no cell is ever left out.
"""

import numpy as np
from jax import numpy as jnp


def bucket_widths(nobmax: int):
    """Slot widths of the buckets: 1, 4, 8, 16, ... below ``nobmax``, then ``nobmax``."""
    widths = [1, 4] + [2**i for i in range(3, 16)]
    return tuple([w for w in widths if w < nobmax] + [int(nobmax)])


def _assign(ntot, widths):
    ntot = np.asarray(ntot)
    if np.any(ntot > widths[-1]):
        raise ValueError('a cell holds {:d} galaxies, more than nobmax = {:d}'.format(ntot.max(), widths[-1]))
    bucket = np.searchsorted(np.asarray(widths), ntot, side='left')
    return np.where(ntot > 0, bucket, -1)


def plan_capacities(ntots, widths, multiple: int=8):
    """
    Number of cells of each bucket, the maximum over the batches whose total counts are ``ntots`` (an iterable of arrays),
    rounded up to ``multiple``.
    """
    capacities = np.zeros(len(widths), dtype='i8')
    for ntot in ntots:
        bucket = _assign(ntot, widths)
        capacities = np.maximum(capacities, np.bincount(bucket[bucket >= 0], minlength=len(widths)))
    return tuple(int(-(-c // multiple) * multiple) for c in capacities)


def make_index(ntot, widths, capacities):
    """
    Cell indices of each bucket, padded with ``len(ntot)`` (a dummy empty cell) up to its capacity.

    Returns a tuple of ``int32`` arrays, one per bucket.
    """
    ntot = np.asarray(ntot)
    bucket = _assign(ntot, widths)
    toret = []
    for ibucket, capacity in enumerate(capacities):
        index = np.flatnonzero(bucket == ibucket)
        if index.size > capacity:
            raise ValueError('bucket {:d} (width {:d}) has {:d} cells, more than its capacity {:d}: plan capacities on all batches'.format(ibucket, widths[ibucket], index.size, capacity))
        toret.append(np.concatenate([index, np.full(capacity - index.size, ntot.size)]).astype('i4'))
    return tuple(toret)


def pat_bucket_dims(batch_size: int, nobmax: int, nspecies: int=1):
    """
    anotherpipe's static 5-bucket packing (``CNFLayer._cnf_bucket_dims``): slot widths and numbers of cells of the buckets,
    fixed fractions of the batch size.
    """
    B, nobmax = int(batch_size), int(nobmax)
    c = lambda frac, low: max(low, int(np.ceil(frac * B)))
    if nobmax < 32:
        widths = (1, min(4, nobmax), min(8, nobmax), min(12, nobmax), nobmax)
        capacities = (c(0.32, 32), c(0.22, 32), c(0.04, 16), c(0.01, 16), c(0.005, 8))
    elif nobmax >= 120:
        widths = (1, 12, 24, 56, nobmax)
        if B >= 8192:
            capacities = (c(0.06, 32), c(0.58, 32), c(0.32, 32), c(0.18, 24), c(0.015, 16))
        else:
            capacities = (c(0.08, 32), c(0.62, 32), c(0.36, 32), c(0.22, 24), c(0.025, 16))
    else:
        widths = (1, min(8, nobmax), min(16, nobmax), min(32, nobmax), nobmax)
        if nspecies > 1 or nobmax != 104:
            if B >= 8192:
                capacities = (c(0.11, 32), c(0.56, 32), c(0.30, 32), c(0.125, 24), c(0.015, 16))
            else:
                capacities = (c(0.30, 32), c(0.64, 32), c(0.36, 32), c(0.16, 24), c(0.03, 16))
        else:
            capacities = (c(0.30, 32), c(0.52, 32), c(0.11, 16), c(0.025, 16), c(0.008, 8))
    return widths, capacities


def pat_index(ntot, widths, capacities):
    """
    anotherpipe's assignment of the cells of a batch to the buckets of :func:`pat_bucket_dims`
    (``ScalarAffineLayer._prepare_sa_buckets``): bucket by bucket, the first cells (in batch order) not yet packed that fit,
    up to its capacity; single-galaxy cells only in the first bucket at first. Cells that fit in no bucket are left out
    (*dropped*); see the layers for what they get. Returns the index tuple of :func:`make_index`.
    """
    ntot = np.asarray(ntot)
    packed = np.zeros(ntot.size, dtype=bool)
    toret = []
    for ibucket, (width, capacity) in enumerate(zip(widths, capacities)):
        fits = (ntot == 1) if ibucket == 0 else ((ntot >= 1) & (ntot <= width))
        index = np.flatnonzero(fits & ~packed)[:capacity]
        packed[index] = True
        toret.append(np.concatenate([index, np.full(capacity - index.size, ntot.size)]).astype('i4'))
    return tuple(toret)


def dropped(ntot, index):
    """Cells holding galaxies that are in no bucket."""
    ntot = np.asarray(ntot)
    packed = np.zeros(ntot.size + 1, dtype=bool)
    for idx in index:
        packed[idx] = True
    return np.flatnonzero((ntot > 0) & ~packed[:-1])


def gather(array, index, width=None):
    """Rows ``index`` of ``array`` (the dummy index giving zeros), truncated to ``width`` slots along axis 1 if given."""
    array = jnp.concatenate([array, jnp.zeros_like(array[:1])], axis=0)
    toret = array[index]
    return toret if width is None else toret[:, :width]


def scatter(array, parts, index, widths):
    """Write the bucket arrays ``parts`` back into ``array`` (shape ``(B, nobmax, ...)``); other cells keep ``array``."""
    array = jnp.concatenate([array, array[:1]], axis=0)
    for part, idx, width in zip(parts, index, widths):
        array = array.at[idx, :width].set(part.astype(array.dtype))
    return array[:-1]


def scatter_cells(array, parts, index):
    """Write per-cell bucket values ``parts`` (shape ``(capacity, ...)``) back into ``array`` (shape ``(B, ...)``)."""
    array = jnp.concatenate([array, array[:1]], axis=0)
    for part, idx in zip(parts, index):
        array = array.at[idx].set(part.astype(array.dtype))
    return array[:-1]


class Buckets(object):
    """
    The packing of one batch: for each bucket, cell indices, slot mask and species of the slots.

    Parameters
    ----------
    index : tuple of arrays
        Output of :func:`make_index`.
    widths : tuple of int
        Slot widths of the buckets.
    ns : jax.Array
        Counts per species, shape ``(B, nspecies)``.
    """

    def __init__(self, index, widths, ns, species_ns=None):
        # buckets with no cell in any batch of the plan are skipped altogether
        self.index = tuple(idx for idx in index if idx.shape[0])
        self.widths = tuple(w for idx, w in zip(index, widths) if idx.shape[0])
        self.size = ns.shape[0]
        ns = jnp.concatenate([ns, jnp.zeros_like(ns[:1])], axis=0)
        if species_ns is not None:
            species_ns = jnp.concatenate([species_ns, jnp.zeros_like(species_ns[:1])], axis=0)
        self.masks, self.species, self.ns = [], [], []
        for idx, width in zip(self.index, self.widths):
            mask, species = slot_mask(ns[idx], width)
            if species_ns is not None:
                # anotherpipe: slot masks from the slots, species from the counts (makeMultiNumberMask of Ns), which
                # differ where the two cell assignments of the truth do; slots past the counts are species 0
                species = jnp.where(mask, slot_mask(species_ns[idx], width)[1], 0)
            self.masks.append(mask)
            self.species.append(species)
            self.ns.append(ns[idx])

    def __iter__(self):
        return iter(zip(self.index, self.widths, self.masks, self.species))

    def gather(self, array, cells=False):
        """Bucket views of ``array`` of shape ``(B, nobmax, ...)`` (or ``(B, ...)`` if ``cells``)."""
        return [gather(array, idx, None if cells else width) for idx, width in zip(self.index, self.widths)]

    def scatter(self, array, parts):
        return scatter(array, parts, self.index, self.widths)

    def rows(self, parts):
        """Concatenate the slots of all buckets, ``(capacity, width, ...) -> (nrows, ...)``."""
        return jnp.concatenate([part.reshape((-1,) + part.shape[2:]) for part in parts], axis=0)

    def unrows(self, rows):
        """Inverse of :meth:`rows`."""
        toret, start = [], 0
        for idx, width in zip(self.index, self.widths):
            size = idx.shape[0] * width
            toret.append(rows[start:start + size].reshape((idx.shape[0], width) + rows.shape[1:]))
            start += size
        return toret


def slot_mask(ns, nslots):
    r"""
    Occupancy mask and species of the slots, galaxies being packed by species: slots :math:`[C_{m}, C_{m+1})`, with
    :math:`C_{m} = \sum_{m' < m} N_{m'}`, hold species :math:`m`. ``ns`` has shape ``(..., nspecies)``; returns ``(..., nslots)`` arrays.
    """
    cumulative = jnp.cumsum(ns, axis=-1)
    slots = jnp.arange(nslots)
    mask = slots < cumulative[..., -1:]
    species = jnp.sum(slots[..., None] >= cumulative[..., None, :-1], axis=-1).astype('i4') if ns.shape[-1] > 1 else jnp.zeros(mask.shape, dtype='i4')
    return mask, jnp.where(mask, species, 0)
