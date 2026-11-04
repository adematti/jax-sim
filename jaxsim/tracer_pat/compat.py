r"""
anotherpipe's Stage 2 parameter layout: its initialization, drawn as his constructors draw it (``CoordinateModel`` with
``rngs=0``: one key per layer, then per submodule as in ``flowlayers.RQSLayer``, ``CNFLayer``, ``ScalarAffineLayer``,
``set_transformer``), so that :class:`~jaxsim.tracer_pat.model.SubgridFlow` starts from his initial weights; and the mapping
of a tree in his layout (his checkpoints ``sp*/layer_*``, or this initialization) into a :class:`SubgridFlow`.

His layout differs from ours by naming, and by the two boundary knot slopes of each rational-quadratic spline, which his
networks output and distrax discards with identity boundaries (``3 K + 1`` parameters per spline, ours ``3 K - 1``).
"""

import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx


layer_names = ('layer_0_RQS', 'layer_1_CNF', 'layer_2_SAVel', 'layer_3_MassVelShift')


def _v(array):
    return {'value': np.asarray(array)}


def _linear(din, dout, rngs, stddev=None, use_bias=True):
    kwargs = {} if stddev is None else dict(kernel_init=nnx.initializers.normal(stddev), bias_init=nnx.initializers.normal(stddev))
    layer = nnx.Linear(din, dout, use_bias=use_bias, rngs=rngs, **kwargs)
    toret = {'kernel': _v(layer.kernel[...])}
    if use_bias:
        toret['bias'] = _v(layer.bias[...])
    return toret


def _mlp(din, dout, rngs, hidden, nhidden, stddev=None, batchnorm=False):
    """``utils.nnx.MLP``: blocks of (Linear, BatchNorm) drawing from one stream, then the output Linear."""
    blocks = {}
    for i in range(nhidden + 1):
        nin, nout = (hidden if i > 0 else din), (hidden if i < nhidden else dout)
        bn = batchnorm and i < nhidden
        block = {'linear': _linear(nin, nout, rngs, stddev=stddev, use_bias=not bn)}
        if bn:
            norm = nnx.BatchNorm(nout, rngs=rngs, use_fast_variance=False, momentum=0.97, use_scale=True,
                                 scale_init=nnx.initializers.constant(stddev))
            block['bn'] = {name: _v(getattr(norm, name)[...]) for name in ('scale', 'bias', 'mean', 'var')}
        blocks[str(i)] = block
    return {'blocks': blocks}


def _layer_norm(dim, rngs, eps=1e-3):
    norm = nnx.LayerNorm(dim, epsilon=eps, rngs=rngs)
    return {'scale': _v(norm.scale[...]), 'bias': _v(norm.bias[...])}


def _set_encoder(din, rngs, dim=32, num_heads=4, num_blocks=2, ffmult=2):
    keys = jax.random.split(rngs.params(), 2 + num_blocks)
    toret = {'embed': _linear(din, dim, nnx.Rngs(keys[0])), 'blocks': {}}
    for b, key in enumerate(keys[2:]):
        r = nnx.Rngs(key)
        block = {'ln1': _layer_norm(dim, r)}
        attn = nnx.MultiHeadAttention(num_heads, in_features=dim, decode=False, rngs=r)
        block['attn'] = {name: {p: _v(getattr(getattr(attn, name), p)[...]) for p in ('kernel', 'bias')} for name in ('query', 'key', 'value', 'out')}
        block['ln2'] = _layer_norm(dim, r)
        block['ff1'] = _linear(dim, ffmult * dim, r)
        block['ff2'] = _linear(ffmult * dim, dim, r)
        toret['blocks'][str(b)] = block
    toret['ln_out'] = _layer_norm(dim, nnx.Rngs(keys[1]))
    return toret


def _two_linear(din, hidden, dout, rngs):
    """``SurroundEncoder``, ``PairEncoder``, ``MassPairEncoder``, ``VelPairEncoder``: two Linear layers of split keys."""
    key1, key2 = jax.random.split(rngs.params(), 2)
    return {'lin1': _linear(din, hidden, nnx.Rngs(key1)), 'lin2': _linear(hidden, dout, nnx.Rngs(key2))}


def _conditioner(rngs, din, dout, hidden, nhidden, stddev, batchnorm, surround_din=16):
    """``setupNNconditioner``: the surround encoder from ``fold_in(key, 99)``, the MLP from the second half of ``split(key)``."""
    master = rngs.params()
    key_cond = jax.random.split(master, 2)[1]
    surround = _two_linear(surround_din, 32, 16, nnx.Rngs(jax.random.fold_in(master, 99)))
    return _mlp(din, dout, nnx.Rngs(key_cond), hidden, nhidden, stddev=stddev, batchnorm=batchnorm), surround


def init_trees(dims, seed=0):
    """
    anotherpipe's initial Stage 2 weights, in his layout. ``dims`` gives the input and output widths of the networks
    (:func:`network_dims`), and the spline bins ``nbins``.
    """
    d = dims
    keys = jax.random.split(jax.random.key(seed), 4)
    # RQSLayer
    r = nnx.Rngs(keys[0])
    cond, surround = _conditioner(r, d['rqs'], d['rqs_out'], 256, 4, 0.01, True, surround_din=d['surround'])
    base = r.params()
    rqs = {'conditioner': cond, 'surround_encoder': surround,
           'setencoder_d1': _set_encoder(d['set1'], nnx.Rngs(jax.random.fold_in(base, 203))),
           'setencoder_d2': _set_encoder(d['set2'], nnx.Rngs(jax.random.fold_in(base, 204))),
           'cond_d1': _mlp(d['rqs_d1'], d['rqs_d_out'], nnx.Rngs(jax.random.fold_in(base, 201)), 256, 4, 0.01, True),
           'cond_d2': _mlp(d['rqs_d2'], d['rqs_d_out'], nnx.Rngs(jax.random.fold_in(base, 202)), 256, 4, 0.01, True)}
    # CNFLayer
    master = nnx.Rngs(keys[1]).params()
    key_cond, key_set, key_pair, key_mpair, key_spair, key_out = jax.random.split(master, 6)
    setenc = _set_encoder(d['set3'], nnx.Rngs(key_set))
    cond, surround = _conditioner(nnx.Rngs(key_cond), d['cnf'], d['cnf_out'], 256, 3, None, False, surround_din=d['surround'])
    last = cond['blocks'][str(3)]['linear']
    last['kernel'] = _v(jax.random.normal(key_out, last['kernel']['value'].shape, dtype='f4') * 1e-4)
    last['bias'] = _v(np.zeros_like(last['bias']['value']))
    cnf = {'conditioner': cond, 'surround_encoder': surround, 'setencoder': setenc, 'ln_wall_amp': _v(np.float32(0.)),
           'pairforce_coeffs': _v(np.zeros(d['pair_coeffs'], dtype='f4')), 'surround_pairforce_coeffs': _v(np.zeros(d['surround_coeffs'], dtype='f4'))}
    # ScalarAffineLayer: each encoder gets nnx.Rngs of the next key of the layer's stream (and draws its own master key from it)
    r = nnx.Rngs(keys[2])
    vel = {'setencoder': _set_encoder(d['set3'], nnx.Rngs(r.params())), 'pairencoder': _two_linear(d['pair'], 48, 32, nnx.Rngs(r.params())),
           'surroundpairencoder': _two_linear(d['surround_pair'], 48, 32, nnx.Rngs(r.params())),
           'velpairencoder': _two_linear(d['vel_pair'], 48, 32, nnx.Rngs(r.params()))}
    vel['conditioner'], vel['surround_encoder'] = _conditioner(r, d['vel'], d['vel_out'], 256, 3, 0.01, True, surround_din=d['surround'])
    return {'layer_0_RQS': rqs, 'layer_1_CNF': cnf, 'layer_2_SAVel': vel, 'layer_3_MassVelShift': {}}


def network_dims(model, nbins=12):
    """Input and output widths of the networks of a :class:`SubgridFlow`, in anotherpipe's layout (``3 K + 1`` per spline)."""
    pure = nnx.state(model).to_pure_dict()
    shape = lambda *path: np.shape(_get(pure, path))
    first = lambda *path: shape(*path, 'layers', 0, 'kernel')[0]
    out = lambda *path: shape(*path, 'output', 'kernel')[1]
    per, rqspar = 3 * nbins - 1, 3 * nbins + 1
    pat_out = lambda n, nper, extra=0: n // (nper + extra) * (rqspar + extra)
    return dict(nbins=nbins, rqs=first('spline', 'conditioner0'), rqs_out=pat_out(out('spline', 'conditioner0'), per),
                rqs_d1=first('spline', 'conditioners', 0), rqs_d2=first('spline', 'conditioners', 1),
                rqs_d_out=pat_out(out('spline', 'conditioners', 0), per), cnf=first('cnf', 'mlp'), cnf_out=out('cnf', 'mlp'),
                pair_coeffs=(shape('cnf', 'pair_coeffs')[0], int(np.prod(shape('cnf', 'pair_coeffs')[1:]))) if model.nspecies == 1 else shape('cnf', 'pair_coeffs'),
                surround_coeffs=(shape('cnf', 'surround_coeffs')[0], int(np.prod(shape('cnf', 'surround_coeffs')[1:]))) if model.nspecies == 1 else shape('cnf', 'surround_coeffs'),
                vel=first('velocity', 'conditioner'), vel_out=pat_out(out('velocity', 'conditioner'), per, extra=3),
                surround=shape('spline', 'surround_encoder', 'lin1', 'kernel')[0],
                set1=shape('spline', 'set_encoders', 0, 'embed', 'kernel')[0], set2=shape('spline', 'set_encoders', 1, 'embed', 'kernel')[0],
                set3=shape('cnf', 'set_encoder', 'embed', 'kernel')[0],
                pair=shape('velocity', 'pair_encoder', 'network', 'lin1', 'kernel')[0],
                surround_pair=shape('velocity', 'surround_pair_encoder', 'network', 'lin1', 'kernel')[0],
                vel_pair=shape('velocity', 'velocity_pair_encoder', 'network', 'lin1', 'kernel')[0])


def _get(tree, path):
    for key in path:
        tree = tree[key]
    return tree


def read_checkpoints(sp_dir):
    """His per-layer Orbax checkpoints of one octant, as NumPy trees."""
    import orbax.checkpoint as ocp
    from pathlib import Path
    checkpointer = ocp.PyTreeCheckpointer()
    toret = {}
    for name in layer_names:
        path = str(Path(sp_dir) / name)
        metadata = checkpointer.metadata(path)
        metadata = getattr(metadata, 'item_metadata', metadata)
        metadata = getattr(metadata, 'tree', metadata)
        toret[name] = checkpointer.restore(path, restore_args=jax.tree_util.tree_map(lambda _: ocp.RestoreArgs(restore_type=np.ndarray), metadata))
    return toret


def _set(pure, path, value):
    node = pure
    for key in path[:-1]:
        node = node[key]
    old = node[path[-1]]
    value = np.asarray(value, dtype=np.asarray(old).dtype)
    if value.size == np.size(old):
        value = value.reshape(np.shape(old))
    assert np.shape(value) == np.shape(old), (path, np.shape(value), np.shape(old))
    node[path[-1]] = jnp.asarray(value)


def _drop_slopes(a, nper, nbins, offset=0):
    a = np.asarray(a)
    drop = [g * nper + offset + i for g in range(a.shape[-1] // nper) for i in (2 * nbins, 3 * nbins)]
    return np.delete(a, drop, axis=-1)


def _load_mlp(pure, path, tree, nhidden, drop=None):
    for i in range(nhidden):
        block = tree['blocks'][str(i)]
        _set(pure, path + ('layers', i, 'kernel'), block['linear']['kernel']['value'])
        if 'bias' in block['linear']:
            _set(pure, path + ('layers', i, 'bias'), block['linear']['bias']['value'])
        if 'bn' in block:
            for name in ('bias', 'scale', 'mean', 'var'):
                _set(pure, path + ('norms', i, name), block['bn'][name]['value'])
    block = tree['blocks'][str(nhidden)]['linear']
    kernel, bias = np.asarray(block['kernel']['value']), np.asarray(block['bias']['value'])
    if drop is not None:
        kernel, bias = drop(kernel), drop(bias)
    _set(pure, path + ('output', 'kernel'), kernel)
    _set(pure, path + ('output', 'bias'), bias)


def _load_set_encoder(pure, path, tree):
    for b in range(len(tree['blocks'])):
        block = tree['blocks'][str(b)]
        for name in ('key', 'query', 'value', 'out'):
            for p in ('kernel', 'bias'):
                _set(pure, path + ('attention', b, name, p), block['attn'][name][p]['value'])
        for name in ('ff1', 'ff2'):
            for p in ('kernel', 'bias'):
                _set(pure, path + (name, b, p), block[name][p]['value'])
        for name in ('ln1', 'ln2'):
            for p in ('scale', 'bias'):
                _set(pure, path + (name, b, p), block[name][p]['value'])
    for p in ('kernel', 'bias'):
        _set(pure, path + ('embed', p), tree['embed'][p]['value'])
    for p in ('scale', 'bias'):
        _set(pure, path + ('ln', p), tree['ln_out'][p]['value'])


def _load_two_linear(pure, path, tree):
    for name in ('lin1', 'lin2'):
        for p in ('kernel', 'bias'):
            _set(pure, path + (name, p), tree[name][p]['value'])


def load_trees(model, trees, nbins=12):
    """
    Trees in anotherpipe's layout (``{layer name: tree}``, :func:`read_checkpoints` or :func:`init_trees`) into ``model``,
    a :class:`SubgridFlow`; returns his meanstd (stored in his checkpoints) as a dict, or ``None``.
    """
    state = nnx.state(model)
    pure = state.to_pure_dict()
    rqs, cnf, vel = trees['layer_0_RQS'], trees['layer_1_CNF'], trees['layer_2_SAVel']
    drop = lambda a: _drop_slopes(a, 3 * nbins + 1, nbins)
    _load_mlp(pure, ('spline', 'conditioner0'), rqs['conditioner'], 4, drop=drop)
    for i, name in enumerate(('cond_d1', 'cond_d2')):
        _load_mlp(pure, ('spline', 'conditioners', i), rqs[name], 4, drop=drop)
        _load_set_encoder(pure, ('spline', 'set_encoders', i), rqs['setencoder_d{:d}'.format(i + 1)])
    _load_two_linear(pure, ('spline', 'surround_encoder'), rqs['surround_encoder'])
    _load_mlp(pure, ('cnf', 'mlp'), cnf['conditioner'], 3)
    _set(pure, ('cnf', 'ln_wall_amp'), cnf['ln_wall_amp']['value'])
    _set(pure, ('cnf', 'pair_coeffs'), cnf['pairforce_coeffs']['value'])
    _set(pure, ('cnf', 'surround_coeffs'), cnf['surround_pairforce_coeffs']['value'])
    _load_set_encoder(pure, ('cnf', 'set_encoder'), cnf['setencoder'])
    _load_two_linear(pure, ('cnf', 'surround_encoder'), cnf['surround_encoder'])
    _load_mlp(pure, ('velocity', 'conditioner'), vel['conditioner'], 3, drop=lambda a: _drop_slopes(a, 3 * nbins + 1 + 3, nbins, offset=2))
    _load_set_encoder(pure, ('velocity', 'set_encoder'), vel['setencoder'])
    _load_two_linear(pure, ('velocity', 'surround_encoder'), vel['surround_encoder'])
    for mine, theirs in (('pair_encoder', 'pairencoder'), ('surround_pair_encoder', 'surroundpairencoder'), ('velocity_pair_encoder', 'velpairencoder')):
        _load_two_linear(pure, ('velocity', mine, 'network'), vel[theirs])
    nnx.replace_by_pure_dict(state, pure)
    nnx.update(model, state)
    if 'meanstd' not in rqs:
        return None
    ms = rqs['meanstd']['value']
    return {name: (float(np.asarray(m)), float(np.asarray(s))) for name, (m, s) in ((name, (v['0'] if isinstance(v, dict) else v[0], v['1'] if isinstance(v, dict) else v[1])) for name, v in ms.items())}
