r"""
The layers of the sub-grid flow, which places the galaxies of a cell given its count and its dark matter environment.

Positions are in cell units, :math:`u \in [0, 1)^{3}` within their cell; velocities are redshift-space displacements in
cell units. The flow, from base noise to data, chains four layers:

1. :class:`PositionSpline`: an autoregressive rational-quadratic spline over the axes, from :math:`\mathcal{U}(0, 1)^{3}`;
   the first axis is drawn from a spline shared by the galaxies (of one species) of the cell, the next ones condition on
   the coordinate prefixes of all the galaxies of the cell, through a set encoder.
2. :class:`PositionCNF`: a continuous normalizing flow over the joint configuration of the cell, transporting the spline
   output to the galaxy positions, trained by flow matching.
3. :class:`VelocityFlow`: a per-galaxy bijector of the velocity relative to the local matter flow, conditioned on the
   positions of the galaxies of the cell, on the galaxies of the neighbouring cells already placed, and --- causally, in
   8 groups of slots --- on the velocities of the other galaxies of the cell.
4. :func:`mass_velocity`: the matter velocity, interpolated at the galaxy position, which is added to the latter.

Every layer takes the *cell context* ``cells``, a dict with

- ``features``: standardized flat dark matter features of the cell, ``(B, F)``;
- ``surround``: ``(B, S, 7)``, ``[flag, q, v]`` of the galaxies of the already placed neighbouring cells, with ``flag``
  0 for an empty slot, else 1 + species, ``q`` the position relative to the centre of the target cell; ``None`` at the
  first octant;
- ``massvels``: the coarse matter velocity on the 3x3x3 stencil of the cell, ``(B, 3, 3, 3, 3)``;
- ``finemassvels_pad``: the matter velocity on the 2x2x2 sub-cells, padded by one sub-cell, ``(B, 4, 4, 4, 3)``;

and the :class:`~jaxsim.tracer.packing.Buckets` of the batch.
"""

import math

import numpy as np

import jax
from jax import numpy as jnp
from flax import nnx

from . import nn, spline


# Soft-uniform map, from (0, 1) to the real line: close to the identity inside, logarithmic at the walls,
# which keeps the ODE of the CNF free of the infinitely stiff logit boundary layer.
softu_width = 0.05


def _logsinh(x):
    return jnp.abs(x) + jnp.log1p(-jnp.exp(-2. * jnp.abs(x))) - math.log(2.)


def _logcosh(x):
    return jnp.abs(x) + jnp.log1p(jnp.exp(-2. * jnp.abs(x))) - math.log(2.)


def softuniform(u, w=softu_width):
    """:math:`S(u) = 1/2 + w \ln[\sinh(u / 2w) / \sinh((1 - u) / 2w)]`, from (0, 1) to the real line."""
    return w * (_logsinh(0.5 * u / w) - _logsinh(0.5 * (1. - u) / w)) + 0.5


def inverse_softuniform(x, w=softu_width):
    """:math:`S^{-1}(x) = 1/2 + w \ln[\cosh(x / 2w) / \cosh((1 - x) / 2w)]`."""
    return w * (_logcosh(0.5 * x / w) - _logcosh(0.5 * (1. - x) / w)) + 0.5


def cic(grid, positions, subsize):
    r"""
    Trilinear interpolation of ``grid`` (``(..., G, G, G, 3)``, the values at the centres of ``subsize`` sub-cells per axis
    of the cell, padded to ``G`` per axis) at ``positions`` (``(..., n, 3)``, in cell units, the cell being :math:`[0, 1)`).
    """
    size = grid.shape[-2]
    g = subsize * positions + (size - subsize) / 2. - 0.5
    i0 = jnp.clip(jnp.floor(g), 0, size - 2).astype('i4')
    w1 = g - i0
    toret = 0.
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                weight = (w1[..., 0] if a else 1. - w1[..., 0]) * (w1[..., 1] if b else 1. - w1[..., 1]) * (w1[..., 2] if c else 1. - w1[..., 2])
                flat = grid.reshape(grid.shape[:-4] + (size**3, grid.shape[-1]))
                index = ((i0[..., 0] + a) * size + i0[..., 1] + b) * size + i0[..., 2] + c
                toret = toret + weight[..., None] * jnp.take_along_axis(flat, index[..., None], axis=-2)
    return toret


def mass_velocity(cells, buckets, positions):
    """Matter velocity of the 2x2x2 sub-cell grid, interpolated at the bucket ``positions``; list of ``(capacity, width, 3)``."""
    grids = buckets.gather(cells['finemassvels_pad'].astype('f4'), cells=True)
    return [cic(grid, pos, 2) for grid, pos in zip(grids, positions)]


def _onehot(species, mask, nspecies):
    return jax.nn.one_hot(species, nspecies, dtype='f4') * mask[..., None]


class _Layer(nnx.Module):
    """Common cell-level conditioning: the flat features, and a summary of the surrounding galaxies."""

    def _init_cell(self, nfeatures, nspecies, rngs):
        self.nspecies = nspecies
        self.surround_encoder = nn.SurroundEncoder(nspecies=nspecies, rngs=rngs)
        return nfeatures + self.surround_encoder.dout

    def cell_features(self, cells):
        features = cells['features'].astype('f4')
        summary = self.surround_encoder(cells.get('surround', None))
        if summary is None:
            summary = self.surround_encoder.zeros(features.shape[0])
        return jnp.concatenate([features, summary], axis=-1)

    @property
    def _nsp(self):
        return self.nspecies if self.nspecies > 1 else 0


def _broadcast_cells(cell, width):
    return jnp.broadcast_to(cell[:, None, :], (cell.shape[0], width, cell.shape[-1]))


class PositionSpline(_Layer):
    r"""
    Layer 0: autoregressive rational-quadratic spline over the three axes, on :math:`[0, 1]`.

    The first axis uses one spline per cell and species, from the cell features; axis :math:`d = 1, 2` uses one spline per
    galaxy, conditioned on the cell features, the galaxy's own coordinate prefix :math:`u_{<d} - 1/2`, its species, and a
    set encoding of the prefixes of all galaxies of the cell; with ``surround_pairs``, also on the galaxies of the
    neighbouring cells, through their separations in the prefix coordinates (:class:`PrefixSurroundEncoder`), so that a
    galaxy can be placed close to a given neighbour across a cell wall. The Jacobian is block triangular, so the
    log-determinant is the sum of the 1D ones.
    """

    def __init__(self, nfeatures, *, nspecies=1, nbins=12, hidden=256, nhidden=4, setencoder=None, surround_pairs=False,
                 surroundencoder=None, rngs):
        nc = self._init_cell(nfeatures, nspecies, rngs)
        setencoder = dict(dim=32, nheads=4, nblocks=2) | dict(setencoder or {})
        self.nparams = spline.nparams(nbins)
        mlp = dict(hidden=hidden, nhidden=nhidden, batchnorm=True, stddev=0.01, activation=jax.nn.relu)
        self.conditioner0 = nn.MLP(nc, self.nparams * nspecies, **mlp, rngs=rngs)
        self.set_encoders = nnx.List([nn.SetEncoder(d, nspecies=nspecies, **setencoder, rngs=rngs) for d in (1, 2)])
        self.surround_pairs = bool(surround_pairs)
        surroundencoder = dict(dim=32) | dict(surroundencoder or {})
        sdim = surroundencoder['dim'] if self.surround_pairs else 0
        self.conditioners = nnx.List([nn.MLP(nc + d + self._nsp + setencoder['dim'] + sdim, self.nparams, **mlp, rngs=rngs) for d in (1, 2)])
        if self.surround_pairs:
            self.prefix_surround = nnx.List([PrefixSurroundEncoder(d, nspecies=nspecies, **surroundencoder, rngs=rngs) for d in (1, 2)])

    def _params(self, axis, cell, cell0, prefixes, buckets, surrounds=None):
        """Spline parameters of axis ``axis`` for each bucket, given the coordinates ``prefixes`` (list of ``(capacity, width, >= axis)``)."""
        if axis == 0:
            toret = []
            for p0, (idx, width, mask, species) in zip(buckets.gather(cell0, cells=True), buckets):
                p0 = p0.reshape(p0.shape[0], self.nspecies, self.nparams)
                toret.append(jnp.take_along_axis(p0, species[..., None], axis=1))
            return toret
        rows, masks = [], []
        surrounds = surrounds or [None] * len(prefixes)
        for c, prefix, s, (idx, width, mask, species) in zip(buckets.gather(cell, cells=True), prefixes, surrounds, buckets):
            prefix = jnp.where(mask[..., None], prefix[..., :axis] - 0.5, 0.)
            encoded = self.set_encoders[axis - 1](prefix, mask, species)
            inputs = [_broadcast_cells(c, width), prefix]
            if self.nspecies > 1:
                inputs.append(_onehot(species, mask, self.nspecies))
            inputs.append(encoded)
            if self.surround_pairs:
                inputs.append(self.prefix_surround[axis - 1](prefix, mask, species, s))
            rows.append(jnp.concatenate(inputs, axis=-1))
            masks.append(mask)
        return buckets.unrows(self.conditioners[axis - 1](buckets.rows(rows), mask=buckets.rows(masks)))

    def _transform(self, x, cells, buckets, inverse=False):
        cell = self.cell_features(cells)
        cell0 = self.conditioner0(cell)  # normalized over all cells of the batch, empty ones included
        xs = buckets.gather(x)
        surround = cells.get('surround', None) if self.surround_pairs else None
        surrounds = buckets.gather(surround.astype('f4'), cells=True) if surround is not None else None
        func = spline.inverse if inverse else spline.forward
        # the conditioning prefix is the data side: the input when inverting, the output being built when generating
        outs = [[] for _ in xs]
        logdets = [0.] * len(xs)
        for axis in range(3):
            prefixes = xs if inverse else [jnp.stack(out, axis=-1) if out else x for out, x in zip(outs, xs)]
            params = self._params(axis, cell, cell0, prefixes, buckets, surrounds=surrounds)
            for ibucket, (xk, pk, (idx, width, mask, species)) in enumerate(zip(xs, params, buckets)):
                yk, ld = func(xk[..., axis], pk)
                outs[ibucket].append(jnp.where(mask, yk, xk[..., axis]))
                logdets[ibucket] = logdets[ibucket] + jnp.sum(jnp.where(mask, ld, 0.), axis=-1)
        outs = [jnp.stack(out, axis=-1) for out in outs]
        return buckets.scatter(x, outs), scatter_logdet(logdets, buckets)

    def forward(self, x, cells, buckets):
        """Generation, from base uniforms ``x`` ``(B, nobmax, 3)`` to positions."""
        return self._transform(x, cells, buckets, inverse=False)[0]

    def inverse(self, y, cells, buckets):
        """Likelihood: returns base ``x`` and :math:`\log |\det \partial x / \partial y|` per cell."""
        return self._transform(y, cells, buckets, inverse=True)


def scatter_logdet(logdets, buckets):
    from .packing import scatter_cells
    return scatter_cells(jnp.zeros(buckets.size, dtype='f4'), logdets, buckets.index)


def _legendre(u, order=3):
    toret = [jnp.ones_like(u), u, 0.5 * (3. * u**2 - 1.), 0.5 * u * (5. * u**2 - 3.)]
    return jnp.stack(toret[:order + 1], axis=-1)


def _pair_basis(pos, mask, species, nspecies, scales, width, softening, sources=None, source_mask=None, source_species=None):
    r"""
    Radial basis forces :math:`F_{i,(m,k)} = s_{k}^{-1} \sum_{j} \phi_{k}(r_{ij}) [s_{j} = m] (x_{i} - x_{j})` and counts
    :math:`\Phi_{i,(m,k)} = \sum_{j} \phi_{k}(r_{ij}) [s_{j} = m]`, over the other galaxies of the cell or the ``sources``.
    Returns arrays of shape ``(capacity, width, nspecies * nbasis, 3)`` and ``(capacity, width, nspecies * nbasis)``.
    """
    if sources is None:
        sources, source_mask, source_species = pos, mask, species
        pair_mask = mask[..., :, None] & mask[..., None, :] & ~jnp.eye(pos.shape[-2], dtype=bool)
    else:
        pair_mask = mask[..., :, None] & source_mask[..., None, :]
    diff = pos[..., :, None, :] - sources[..., None, :, :]  # (capacity, width, nsources, 3)
    phi = nn.log_rbf(jnp.sum(diff**2, axis=-1), scales, width, softening) * pair_mask[..., None]
    if nspecies > 1:
        onehot = jax.nn.one_hot(source_species, nspecies, dtype='f4') * source_mask[..., None]  # (capacity, nsources, nspecies)
        phi = phi[..., None, :] * onehot[..., None, :, :, None]  # (capacity, width, nsources, nspecies, nbasis)
        phi = phi.reshape(phi.shape[:3] + (-1,))
    forces = jnp.einsum('...jk,...jd->...kd', phi, diff) / jnp.tile(scales, nspecies)[:, None]
    return forces, jnp.sum(phi, axis=-2)


class PositionCNF(_Layer):
    r"""
    Layer 1: continuous normalizing flow over the positions of the galaxies of a cell.

    The state is in soft-uniform coordinates, :math:`x = S(u)`; the flow runs from the output of :class:`PositionSpline`
    at :math:`t = 0` to the galaxy positions at :math:`t = 1`. The velocity field of galaxy :math:`i` is a 3-layer SiLU
    network of the cell features and of permutation-equivariant features of the instantaneous configuration (coordinates,
    centre of mass, a set encoding, and radial basis forces from the galaxies of the cell and from those of the
    neighbouring cells), plus the forces themselves, weighted by time-dependent (shifted Legendre) and per-galaxy
    coefficients. Outside :math:`[S(c), S(1 - c)]` it is replaced by a linear restoring force.

    With ``density``, the field also sees the fine matter density at each galaxy's current position: :math:`\ln(2 + \delta)`
    of the fine (576^3) contrast and its gradient (in fine cells), trilinearly interpolated from the 6^3 fine cells of the
    cell and its margin (``finedgm_pad``), so that galaxies can follow the matter peaks within the cell and across its walls.
    With ``subcell``, it sees the standardized sub-cell fields --- gradient, Hessian and tidal tensor of the fine contrast,
    and the matter velocity relative to the cell's --- trilinearly interpolated at each galaxy's position from the 4^3
    sub-cells of the cell and its margin (``subcell_pad``, 18 channels).
    """

    def __init__(self, nfeatures, *, nspecies=1, hidden=256, nhidden=3, setencoder=None, nbasis=24, minscale=0.004,
                 surround_nbasis=16, surround_minscale=0.005, time_order=3, wall_clip=1e-3, out_stddev=1e-4, nsteps=5,
                 density=False, subcell=False, rngs):
        nc = self._init_cell(nfeatures, nspecies, rngs)
        self.density, self.subcell = bool(density), bool(subcell)
        setencoder = dict(dim=32, nheads=4, nblocks=2) | dict(setencoder or {})
        self.set_encoder = nn.SetEncoder(3, nspecies=nspecies, **setencoder, rngs=rngs)
        self.nbasis, self.surround_nbasis, self.time_order = nbasis, surround_nbasis, time_order
        self.basis = (minscale, math.sqrt(3.), nbasis)
        self.surround_basis = (surround_minscale, 2. * math.sqrt(3.), surround_nbasis)
        self.wall_clip, self.nsteps = wall_clip, nsteps
        nslot = 3 + 3 + 4 + 13 + self._nsp + setencoder['dim'] + 4 * nspecies * (nbasis + surround_nbasis) + (4 if self.density else 0) + (18 if self.subcell else 0)
        self.nslot = nslot
        self.mlp = nn.MLP(nc + nslot, 3 + nspecies * (nbasis + surround_nbasis), hidden=hidden, nhidden=nhidden,
                          activation=jax.nn.silu, out_stddev=out_stddev, rngs=rngs)
        self.pair_coeffs = nnx.Param(jnp.zeros((time_order + 1, nspecies, nspecies * nbasis), dtype='f4'))
        self.surround_coeffs = nnx.Param(jnp.zeros((time_order + 1, nspecies, nspecies * surround_nbasis), dtype='f4'))
        # in flow matching the interpolants never leave the box, so the spring constant is not trained in practice
        self.ln_wall_amp = nnx.Param(jnp.zeros((), dtype='f4'))

    @property
    def walls(self):
        # constants, the same in every evaluation: the clipped inputs (see to_softuniform) must sit exactly on them, where a
        # recomputation in another XLA context could round a few ulps apart
        def su(u):
            w = softu_width
            logsinh = lambda x: abs(x) + math.log1p(-math.exp(-2. * abs(x))) - math.log(2.)
            return w * (logsinh(0.5 * u / w) - logsinh(0.5 * (1. - u) / w)) + 0.5
        return np.float32(su(float(np.float32(self.wall_clip)))), np.float32(su(float(np.float32(1. - self.wall_clip))))

    def to_softuniform(self, u):
        """
        Soft-uniform coordinate of ``u`` clipped to ``[wall_clip, 1 - wall_clip]``. As in anotherpipe, clipped inputs sit
        exactly on the walls, inside the domain of the learned field: they are set to the wall values themselves (the field
        is the restoring force one rounding outside, zero on the wall; it also enters the pair forces of the cell).
        """
        xmin, xmax = self.walls
        lo, hi = self.wall_clip, 1. - self.wall_clip
        return jnp.where(u <= lo, xmin, jnp.where(u >= hi, xmax, softuniform(jnp.clip(u, lo, hi))))

    def _context(self, cells, buckets):
        """Time-independent part of the velocity field, per bucket."""
        cell = self.cell_features(cells)
        nc = cell.shape[-1]
        projected = cell @ self.mlp.layers[0].kernel[:nc] + self.mlp.layers[0].bias
        surround = cells.get('surround', None)
        has_surround = surround is not None and surround.shape[-2] > 0
        surrounds = buckets.gather(surround.astype('f4'), cells=True) if has_surround else [None] * len(buckets.index)
        densities = [None] * len(buckets.index)
        if self.density:
            dens = jnp.log(2. + jnp.maximum(cells['finedgm_pad'].astype('f4'), -1.))  # (B, 6, 6, 6)
            dens = jnp.stack([dens] + list(jnp.gradient(dens, axis=(1, 2, 3))), axis=-1)
            densities = buckets.gather(dens, cells=True)
        subcells = buckets.gather(cells['subcell_pad'].astype('f4'), cells=True) if self.subcell else [None] * len(buckets.index)
        context = []
        for proj, s, d, sc, (idx, width, mask, species) in zip(buckets.gather(projected, cells=True), surrounds, densities, subcells, buckets):
            ctx = dict(projected=proj, mask=mask, species=species)
            if d is not None:
                ctx['density'] = d
            if sc is not None:
                ctx['subcell'] = sc
            if s is not None:
                ctx.update(sources=s[..., 1:4], source_mask=s[..., 0] > 0.5,
                           source_species=jnp.clip(jnp.round(s[..., 0]).astype('i4') - 1, 0, self.nspecies - 1))
            context.append(ctx)
        return nc, context

    def _velocity(self, t, x, ctx, nc):
        """Velocity field of one bucket, ``x`` ``(capacity, width, 3)``, ``t`` scalar or ``(capacity,)``."""
        mask, species = ctx['mask'], ctx['species']
        xmin, xmax = self.walls
        xin = jnp.clip(x, xmin, xmax)
        m = mask[..., None]
        pos_su = jnp.where(m, xin - 0.5, 0.)
        pos = jnp.where(m, inverse_softuniform(xin) - 0.5, 0.)
        t = jnp.broadcast_to(jnp.asarray(t, dtype='f4'), x.shape[:1])[:, None]  # per cell
        tc = t - 0.5
        temb = jnp.stack([tc, tc**2 - 1. / 12., jnp.cos(jnp.pi * t), jnp.sin(jnp.pi * t)], axis=-1) * m
        # centre of mass, in both coordinates
        n = jnp.maximum(jnp.sum(mask, axis=-1), 1)[:, None, None]
        com_su = jnp.sum(pos_su, axis=-2, keepdims=True) / n
        com = jnp.sum(pos, axis=-2, keepdims=True) / n
        rel_su, rel = (pos_su - com_su) * m, (pos - com) * m
        rms = jnp.sqrt(jnp.sum(rel**2, axis=(-2, -1), keepdims=True)[..., 0] / n[..., 0] + 1e-6) - 1e-3
        comf = jnp.concatenate([com_su * m, rel_su, com * m, rel, rms[..., None] * m], axis=-1)
        inputs = [pos_su, pos, temb, comf]
        if self.nspecies > 1:
            inputs.append(_onehot(species, mask, self.nspecies))
        inputs.append(self.set_encoder(pos, mask, species))
        scales, width = nn.log_scales(*self.basis)
        forces, counts = _pair_basis(pos, mask, species, self.nspecies, scales, width, self.basis[0])
        sforces = scounts = None
        if 'sources' in ctx:
            sscales, swidth = nn.log_scales(*self.surround_basis)
            sforces, scounts = _pair_basis(pos, mask, species, self.nspecies, sscales, swidth, self.surround_basis[0],
                                           sources=ctx['sources'], source_mask=ctx['source_mask'], source_species=ctx['source_species'])
        else:
            nsb = self.nspecies * self.surround_nbasis
            sforces, scounts = jnp.zeros(x.shape[:2] + (nsb, 3), dtype='f4'), jnp.zeros(x.shape[:2] + (nsb,), dtype='f4')
        inputs += [forces.reshape(x.shape[:2] + (-1,)), counts, sforces.reshape(x.shape[:2] + (-1,)), scounts]
        if 'density' in ctx:
            inputs.append(cic(ctx['density'], pos + 0.5, 4) * m)
        if 'subcell' in ctx:
            inputs.append(cic(ctx['subcell'], pos + 0.5, 2) * m)
        slot = jnp.concatenate(inputs, axis=-1)
        # first layer: the cell part was projected once, outside the ODE
        h = self.mlp.activation(ctx['projected'][:, None, :] + slot @ self.mlp.layers[0].kernel[nc:])
        for layer in self.mlp.layers[1:]:
            h = self.mlp.activation(layer(h))
        c = self.mlp.output(h)
        npb, nsb = self.nspecies * self.nbasis, self.nspecies * self.surround_nbasis
        legendre = _legendre(2. * t - 1., self.time_order)  # (capacity, 1, P + 1)
        # coefficient of each force channel: global time polynomial of the galaxy's species, plus a per-galaxy offset
        coeffs = jnp.einsum('cp,pcwk->cwk', legendre[:, 0], self.pair_coeffs[...][:, species]) + c[..., 3:3 + npb]
        v = c[..., :3] + jnp.mean(coeffs[..., None] * forces, axis=-2)
        if 'sources' in ctx:
            scoeffs = jnp.einsum('cp,pcwk->cwk', legendre[:, 0], self.surround_coeffs[...][:, species]) + c[..., 3 + npb:]
            v = v + jnp.mean(scoeffs[..., None] * sforces, axis=-2)
        wall = jnp.exp(self.ln_wall_amp[...]) * (jnp.maximum(0., xmin - x) - jnp.maximum(0., x - xmax))
        v = jnp.where((x >= xmin) & (x <= xmax), v, wall)
        return jnp.where(m, v, 0.)

    def forward(self, u, cells, buckets):
        """Generation: transport the spline output ``u`` ``(B, nobmax, 3)`` from :math:`t = 0` to 1, with RK4."""
        nc, context = self._context(cells, buckets)
        us = buckets.gather(u)
        xs = [jnp.where(ctx['mask'][..., None], self.to_softuniform(uk), 0.5) for uk, ctx in zip(us, context)]

        def field(t, xs):
            return [self._velocity(t, x, ctx, nc) for x, ctx in zip(xs, context)]

        dt = 1. / self.nsteps

        def step(xs, t):
            k1 = field(t, xs)
            k2 = field(t + dt / 2., [x + dt / 2. * k for x, k in zip(xs, k1)])
            k3 = field(t + dt / 2., [x + dt / 2. * k for x, k in zip(xs, k2)])
            k4 = field(t + dt, [x + dt * k for x, k in zip(xs, k3)])
            return [x + dt / 6. * (a + 2. * b + 2. * c + d) for x, a, b, c, d in zip(xs, k1, k2, k3, k4)], None

        xs = jax.lax.scan(step, xs, dt * jnp.arange(self.nsteps, dtype='f4'))[0]
        ys = [jnp.where(ctx['mask'][..., None], inverse_softuniform(x), uk) for x, uk, ctx in zip(xs, us, context)]
        return buckets.scatter(u, ys)

    def flow_matching_loss(self, y, u0, cells, buckets, times, nobmax=None):
        r"""
        Flow matching loss, with the straight soft-uniform interpolant between the (OT-paired) spline outputs ``u0`` and
        the data ``y``, at the times ``times`` ``(B, K)`` of each cell (anotherpipe: :math:`(u_{k} + k) / K`, see
        :meth:`SubgridFlow.fm_loss`): :math:`\langle \sum_{i} |x_{1} - x_{0} - v(x_{t}, t)|^{2} / 2 \rangle / (3 N_\mathrm{obmax})`.
        """
        nobmax = nobmax or y.shape[1]
        nc, context = self._context(cells, buckets)
        total = 0.
        for yk, uk, tk, ctx in zip(buckets.gather(y), buckets.gather(u0), buckets.gather(times, cells=True), context):
            m = ctx['mask'][..., None]
            x1, x0 = jnp.where(m, self.to_softuniform(yk), 0.5), jnp.where(m, self.to_softuniform(uk), 0.5)
            for k in range(times.shape[-1]):
                t = tk[:, k]
                xt = x0 + t[:, None, None] * (x1 - x0)
                v = self._velocity(t, xt, ctx, nc)
                total = total + 0.5 * jnp.sum(jnp.where(m, (x1 - x0 - v)**2, 0.))
        return total / (3. * nobmax) / (buckets.size * times.shape[-1])


def _log_rbf_features(r, eps, rmax, nrbf):
    rsq = jnp.sum(r**2, axis=-1, keepdims=True) + eps**2
    d = jnp.sqrt(rsq)
    logd = 0.5 * jnp.log(rsq)
    centers = jnp.linspace(math.log(eps), math.log(rmax), nrbf, dtype='f4')
    width = (math.log(rmax) - math.log(eps)) / (nrbf - 1)
    rbf = jnp.exp(-0.5 * ((logd - centers) / width)**2)
    return d, logd, rbf, r / d


class _PairNetwork(nnx.Module):
    """Two-layer SiLU network on pair features, plus a directed species-pair one-hot when ``nspecies > 1``."""

    def __init__(self, din, *, dim=32, hidden=48, nspecies=1, rngs):
        self.nspecies = nspecies
        self.lin1 = nnx.Linear(din + (nspecies**2 if nspecies > 1 else 0), hidden, rngs=rngs)
        self.lin2 = nnx.Linear(hidden, dim, rngs=rngs)

    def __call__(self, features, species_target, species_source):
        if self.nspecies > 1:
            pair = species_target[..., :, None] * self.nspecies + species_source[..., None, :]
            features = jnp.concatenate([features, jax.nn.one_hot(pair, self.nspecies**2, dtype=features.dtype)], axis=-1)
        return self.lin2(jax.nn.silu(self.lin1(features)))


def _cross_geometry(pos, mask, species, pos_cross):
    """Pair separations :math:`x_{j} - x_{i}`, from ``pos_cross`` for pairs of different species when it is given."""
    r = pos[..., None, :, :] - pos[..., :, None, :]
    if pos_cross is not None:
        rcross = pos_cross[..., None, :, :] - pos_cross[..., :, None, :]
        same = (species[..., :, None] == species[..., None, :])[..., None]
        r = jnp.where(same, r, rcross)
    return r


class PairEncoder(nnx.Module):
    """Sum over the other galaxies of the cell of a network of their separation (log-RBF basis, unit vector)."""

    def __init__(self, *, dim=32, hidden=48, nrbf=16, eps=0.004, rmax=math.sqrt(3.), nspecies=1, rngs):
        self.eps, self.rmax, self.nrbf = eps, rmax, nrbf
        self.network = _PairNetwork(5 + nrbf + 6, dim=dim, hidden=hidden, nspecies=nspecies, rngs=rngs)

    def __call__(self, pos, mask, species, pos_cross=None):
        r = _cross_geometry(pos, mask, species, pos_cross)
        d, logd, rbf, u = _log_rbf_features(r, self.eps, self.rmax, self.nrbf)
        features = jnp.concatenate([r, d, logd, rbf, u, u**2], axis=-1)
        pair_mask = mask[..., :, None] & mask[..., None, :] & ~jnp.eye(pos.shape[-2], dtype=bool)
        return jnp.sum(jnp.where(pair_mask[..., None], self.network(features, species, species), 0.), axis=-2)


class VelocityPairEncoder(nnx.Module):
    """
    Causal encoder of the velocities of the other galaxies of the cell: slot :math:`i` sees slot :math:`j` when
    ``j % ngroups < i % ngroups``. Returns the sum (first half of the features) and the mean (second half) over partners.
    """

    def __init__(self, *, dim=32, hidden=48, nrbf=16, eps=0.004, rmax=math.sqrt(3.), ngroups=8, vclip=2.5, nspecies=1, rngs):
        self.eps, self.rmax, self.nrbf, self.ngroups, self.vclip, self.dim = eps, rmax, nrbf, ngroups, vclip, dim
        self.network = _PairNetwork(5 + nrbf + 3 + 6 + 3 + 1 + 3 + 1 + 1, dim=dim, hidden=hidden, nspecies=nspecies, rngs=rngs)

    def groups(self, width):
        return jnp.arange(width) % self.ngroups

    def __call__(self, pos, vel, mask, species, pos_cross=None):
        r = _cross_geometry(pos, mask, species, pos_cross)
        d, logd, rbf, u = _log_rbf_features(r, self.eps, self.rmax, self.nrbf)
        v = jnp.clip(vel, -self.vclip, self.vclip)[..., None, :, :]  # partner j
        v = jnp.broadcast_to(v, r.shape)
        vpar = jnp.sum(v * u, axis=-1, keepdims=True)
        speed = jnp.sqrt(jnp.sum(v**2, axis=-1, keepdims=True) + self.eps**2) - self.eps
        features = jnp.concatenate([r, d, logd, rbf, v, u, u**2, v**2, vpar, vpar * u, speed, vpar**2], axis=-1)
        group = self.groups(pos.shape[-2])
        pair_mask = mask[..., :, None] & mask[..., None, :] & (group[None, :] < group[:, None])
        h = jnp.sum(jnp.where(pair_mask[..., None], self.network(features, species, species), 0.), axis=-2)
        n = jnp.maximum(jnp.sum(pair_mask, axis=-1), 1)[..., None]
        half = self.dim // 2
        return jnp.concatenate([h[..., :half], h[..., half:] / n], axis=-1)


class PrefixSurroundEncoder(nnx.Module):
    r"""
    Sum over the galaxies of the neighbouring cells of a network of their separation from a galaxy in its first ``ndim``
    coordinates (the prefix the spline of the next axis is conditioned on), positions relative to the cell centre in
    cell units: log-RBF basis, distance, unit vector, directed species pair. Zero without any neighbour galaxy.
    """

    def __init__(self, ndim, *, dim=32, hidden=48, nrbf=16, eps=0.004, rmax=2. * math.sqrt(3.), nspecies=1, rngs):
        self.ndim, self.dim, self.eps, self.rmax, self.nrbf, self.nspecies = ndim, dim, eps, rmax, nrbf, nspecies
        self.network = _PairNetwork(2 * ndim + 2 + nrbf, dim=dim, hidden=hidden, nspecies=nspecies, rngs=rngs)

    def __call__(self, prefix, mask, species, surround):
        if surround is None:
            return jnp.zeros(prefix.shape[:-1] + (self.dim,), dtype='f4')
        occupied = surround[..., 0] > 0.5  # (capacity, S)
        q = surround[..., 1:1 + self.ndim]
        source_species = jnp.clip(jnp.round(surround[..., 0]).astype('i4') - 1, 0, self.nspecies - 1)
        r = q[..., None, :, :] - prefix[..., :, None, :]  # (capacity, width, S, ndim)
        d, logd, rbf, u = _log_rbf_features(r, self.eps, self.rmax, self.nrbf)
        features = jnp.concatenate([r, d, logd, rbf, u], axis=-1)
        pair_mask = mask[..., :, None] & occupied[..., None, :]
        h = self.network(features, species, source_species)
        return jnp.sum(jnp.where(pair_mask[..., None], h, 0.), axis=-2)


class SurroundPairEncoder(nnx.Module):
    """
    Sum over the galaxies of the neighbouring cells of a network of their separation and their velocity relative to the
    coarse matter flow at their position, and of the difference of the latter with the matter flow at the target galaxy.
    """

    def __init__(self, *, dim=32, hidden=48, nrbf=16, eps=0.004, rmax=2. * math.sqrt(3.), vclip=2.5, nspecies=1, rngs):
        self.eps, self.rmax, self.nrbf, self.vclip, self.nspecies = eps, rmax, nrbf, vclip, nspecies
        self.network = _PairNetwork(5 + nrbf + 6 + 6 + 1 + 3 + 1 + 3 + 1, dim=dim, hidden=hidden, nspecies=nspecies, rngs=rngs)

    def __call__(self, pos, mask, species, surround, massvels):
        surround = surround.astype('f4')
        occupied = surround[..., 0] > 0.5
        q, vraw = surround[..., 1:4], surround[..., 4:7]
        source_species = jnp.clip(jnp.round(surround[..., 0]).astype('i4') - 1, 0, self.nspecies - 1)
        vref = cic(massvels, jnp.clip(q, -1., 1.) + 0.5, 1)  # (capacity, S, 3)
        vref_pos = cic(massvels, pos + 0.5, 1)  # (capacity, width, 3)
        v = jnp.clip(jnp.where(occupied[..., None], vraw - vref, 0.), -self.vclip, self.vclip)
        r = q[..., None, :, :] - pos[..., :, None, :]  # (capacity, width, S, 3)
        d, logd, rbf, u = _log_rbf_features(r, self.eps, self.rmax, self.nrbf)
        vb = jnp.broadcast_to(v[..., None, :, :], r.shape)
        vpar = jnp.sum(vb * u, axis=-1, keepdims=True)
        speed = jnp.sqrt(jnp.sum(vb**2, axis=-1, keepdims=True) + self.eps**2) - self.eps
        vref_occ = (vref * occupied[..., None])[..., None, :, :]
        dvref = vref_occ - vref_pos[..., :, None, :]
        dvref_par = occupied[..., None, :, None] * (jnp.sum(vref[..., None, :, :] * u, axis=-1, keepdims=True) - jnp.sum(vref_pos[..., :, None, :] * u, axis=-1, keepdims=True))
        features = jnp.concatenate([r, d, logd, rbf, u, u**2, vb, vb**2, vpar, vpar * u, speed, dvref, dvref_par], axis=-1)
        h = self.network(features, species, source_species)
        return jnp.sum(jnp.where(occupied[..., None, :, None], h, 0.), axis=-2)


class VelocityFlow(_Layer):
    r"""
    Layer 2: per-galaxy flow of the velocity relative to the fine matter flow, :math:`\Delta v = v - v_\mathrm{m}(u)`,
    each component through ``affine o spline o sinh-arcsinh`` of a standard normal, the three components independent given
    the conditioning. The conditioning network sees the cell features, the galaxy position, its species, a set encoding
    of the positions of the cell, and the pair, surround pair and causal velocity pair encodings.
    """

    def __init__(self, nfeatures, *, nspecies=1, hidden=256, nhidden=3, nbins=12, log_scale0=math.log(0.2), spline_range=5.,
                 maxlogdelta=1., setencoder=None, pairencoder=None, surroundpairencoder=None, velpairencoder=None, vclip=3.5, rngs):
        nc = self._init_cell(nfeatures, nspecies, rngs)
        setencoder = dict(dim=32, nheads=4, nblocks=2) | dict(setencoder or {})
        self.set_encoder = nn.SetEncoder(3, nspecies=nspecies, **setencoder, rngs=rngs)
        self.pair_encoder = PairEncoder(nspecies=nspecies, **(pairencoder or {}), rngs=rngs)
        self.surround_pair_encoder = SurroundPairEncoder(nspecies=nspecies, **(surroundpairencoder or {}), rngs=rngs)
        self.velocity_pair_encoder = VelocityPairEncoder(nspecies=nspecies, **(velpairencoder or {}), rngs=rngs)
        self.nparams = spline.nparams(nbins)
        self.log_scale0, self.spline_range, self.maxlogdelta, self.vclip = log_scale0, spline_range, maxlogdelta, vclip
        nin = nc + 3 + self._nsp + setencoder['dim'] + 3 * 32
        self.conditioner = nn.MLP(nin, 3 * (self.nparams + 3), hidden=hidden, nhidden=nhidden, batchnorm=True, stddev=0.01,
                                  activation=jax.nn.relu, rngs=rngs)

    def _static_inputs(self, cells, buckets, positions, pos_cross=None):
        """Per bucket: the inputs that do not depend on the velocities of the cell."""
        cell = self.cell_features(cells)
        surround = cells.get('surround', None)
        has_surround = surround is not None and surround.shape[-2] > 0
        gathered_surround = buckets.gather(surround, cells=True) if has_surround else [None] * len(positions)
        toret = []
        for c, s, mv, pos, (idx, width, mask, species), ipc in zip(buckets.gather(cell, cells=True), gathered_surround,
                                                                  buckets.gather(cells['massvels'].astype('f4'), cells=True), positions, buckets,
                                                                  pos_cross if pos_cross is not None else [None] * len(positions)):
            pos = jnp.where(mask[..., None], pos - 0.5, 0.)
            ipc = None if ipc is None else jnp.where(mask[..., None], ipc - 0.5, 0.)
            inputs = [_broadcast_cells(c, width), pos]
            if self.nspecies > 1:
                inputs.append(_onehot(species, mask, self.nspecies))
            inputs.append(self.set_encoder(pos, mask, species))
            inputs.append(self.pair_encoder(pos, mask, species, pos_cross=ipc))
            if s is not None:
                inputs.append(self.surround_pair_encoder(pos, mask, species, s, mv))
            else:
                inputs.append(jnp.zeros(pos.shape[:2] + (32,), dtype='f4'))
            toret.append((jnp.concatenate(inputs, axis=-1), pos, ipc))
        return toret

    def _bijector_params(self, h):
        h = h.reshape(h.shape[:-1] + (3, self.nparams + 3))
        log_scale = h[..., 0] + self.log_scale0
        shift = h[..., 1]
        params = h[..., 2:2 + self.nparams]
        log_delta = self.maxlogdelta * jnp.tanh(h[..., -1] / self.maxlogdelta)
        return log_scale, shift, params, log_delta

    def inverse(self, dv, positions, cells, buckets):
        """Likelihood of the velocity residuals ``dv`` (list per bucket) at the data ``positions``; returns base and log-det per cell."""
        static = self._static_inputs(cells, buckets, positions)
        rows, masks = [], []
        for (inputs, pos, _), v, (idx, width, mask, species) in zip(static, dv, buckets):
            encoded = self.velocity_pair_encoder(pos, v, mask, species)
            rows.append(jnp.concatenate([inputs, encoded], axis=-1))
            masks.append(mask)
        hs = buckets.unrows(self.conditioner(buckets.rows(rows), mask=buckets.rows(masks)))
        base, logdets = [], []
        lo, hi = -self.spline_range, self.spline_range
        for h, v, (idx, width, mask, species) in zip(hs, dv, buckets):
            log_scale, shift, params, log_delta = self._bijector_params(h)
            a = (v - shift) * jnp.exp(-log_scale)
            s, ld = spline.inverse(a, params, lo, hi)
            t = jnp.arcsinh(s) * jnp.exp(log_delta)
            u = jnp.sinh(t)
            ld = ld - log_scale + _logcosh(t) + log_delta - 0.5 * jnp.log1p(s**2)
            base.append(jnp.where(mask[..., None], u, 0.))
            logdets.append(jnp.sum(jnp.where(mask[..., None], ld, 0.), axis=(-2, -1)))
        return base, logdets

    def forward(self, u, positions, cells, buckets, pos_cross=None):
        """Generation of the velocity residuals from standard normals ``u`` (list per bucket), group of slots after group."""
        static = self._static_inputs(cells, buckets, positions, pos_cross=pos_cross)
        lo, hi = -self.spline_range, self.spline_range
        outs = [jnp.zeros_like(uk) for uk in u]
        ngroups = self.velocity_pair_encoder.ngroups
        for group in range(min(ngroups, max(buckets.widths))):
            rows, masks = [], []
            for (inputs, pos, ipc), v, (idx, width, mask, species) in zip(static, outs, buckets):
                encoded = self.velocity_pair_encoder(pos, v, mask, species, pos_cross=ipc)
                rows.append(jnp.concatenate([inputs, encoded], axis=-1))
                masks.append(mask)
            hs = buckets.unrows(self.conditioner(buckets.rows(rows), mask=buckets.rows(masks)))
            for ibucket, (h, uk, (idx, width, mask, species)) in enumerate(zip(hs, u, buckets)):
                log_scale, shift, params, log_delta = self._bijector_params(h)
                s = jnp.sinh(jnp.clip(jnp.arcsinh(uk) * jnp.exp(-log_delta), -5.5, 5.5))
                a = spline.forward(s, params, lo, hi)[0]
                v = jnp.clip(jnp.exp(log_scale) * a + shift, -self.vclip, self.vclip)
                ingroup = (mask & (self.velocity_pair_encoder.groups(width) == group))[..., None]
                outs[ibucket] = jnp.where(ingroup, v, outs[ibucket])
        return outs
