# jaxsim.tracer: sub-grid galaxy mocks on a particle-mesh run

`jaxsim.tracer` paints DESI-like galaxies (LRG, ELG, QSO, BGS) onto a cheap particle-mesh (PM) simulation. It
learns from one AbacusSummit high-fidelity (HF) box how many galaxies each cell holds and where they sit, given the
cell's dark matter. It then generates galaxy catalogues for any other PM box.

It is a port of P. McDonald's *anotherpipe* (DR2 v2.0 production path, single- and multi-tracer), in about 3000
lines of JAX/flax.nnx instead of about 20 000, with the bugs found in his code fixed (see
[Differences from anotherpipe](#differences-from-anotherpipe)). The exact replication of his code, his bugs included,
verified stage by stage against it, is kept as `jaxsim.tracer_pat`.

```
 AbacusSummit ICs ──► Stage 0: PM run + dark matter fields ──► bias model N̄ (per cell, per species)
                                         │
                                         ▼
                      Stage 1: N per cell and species   (count model, octant by octant)
                                         │
                                         ▼
                      Stage 2: positions + velocities of the N galaxies of each cell
                               spline ─► CNF ─► velocity flow ─► + matter velocity   (octant by octant)
                                         │
                                         ▼
                           galaxy catalogue (x, redshift-space displacement), per tracer
```

## Geometry

- **Box.** L = 2000 Mpc/h, AbacusSummit `c000` cosmology. Phase 0 is the training box, phase 1 the validation box;
  phases 1-4 are generated for tests.
- **Three nested grids:**
  - fine grid, 576³: the PM mesh; its nodes sit at -L/2 + j L/576;
  - sub-cells, 288³: 2³ fine cells each;
  - **cells, 144³** (13.9 Mpc/h): 4³ fine cells each. The galaxies are placed in these cells. Cell edges are shifted
    by half a fine cell from the box edges.
- **Coordinates.** A galaxy is stored by its cell and its within-cell position u ∈ [0, 1)³. Velocities are
  redshift-space displacements, v / (aH) in Mpc/h, stored in cell units (`catalogs.CellCatalog`). Galaxies are
  sorted by cell, then species, so the i-th galaxy of a cell sits in *slot* i. A cell has `nobmax` slots, set by the
  richest clusters.
- **Octants.** The cells split into 8 sub-lattices by the parity of their indices: octant i has parity
  (i % 2, i//2 % 2, i//4). No two cells of an octant are neighbours, so all cells of an octant are generated in
  parallel. Each is conditioned on what the earlier octants already produced in its 26 neighbours: octant 0 sees no
  neighbours, octant 7 sees all 26 (`octants.py`). Stages 1 and 2 are both autoregressive over the octants.

## Stage 0: dark matter (`fields.py`)

1. **PM run.** 20-step BullFrog run, 576³ particles, from the AbacusSummit initial conditions (modes above 2/3 of
   the Nyquist frequency removed along any axis), to the snapshot redshift. The particles are painted (NGP) on the
   576³ grid as counts and velocity sums. `pipeline.dark_matter_counts(source='nbody')` runs it and caches the grids;
   `source='anotherpipe'` reads anotherpipe's cached grids instead.
2. **Fields** (`DarkMatterFields`), all derived from these two grids:
   - `ldfine`: fine log-contrast.
   - `biasfields`: the 8 bias operators of the cell density δ: δ, δ², ∇²δ, s², δ³, ∇⁴δ, s²δ, s³ (with the usual
     1/2, 1/6, 1/8 factors).
   - `biasfields1`: the same 8 plus 7 more (lattice and TSC-window Laplacians, s²∇², edge and corner neighbour
     means), 15 in all.
   - `sij`, `kikjd`, `kid`: sub-cell tidal tensor, Hessian and gradient of the density.
   - `subvels`: sub-cell matter velocities.
   - `massvels`: cell matter velocities.

   The models take per-cell stencils: the 3³ neighbouring cells, the 4³ fine cells, or the 2³ sub-cells (4³ when
   padded). These are gathered for the cells of a batch only (`cell_stencils`).
3. **Bias models.** Least squares of N_g/N̄ − 1 on the operators, per species, giving the predicted count `dgm` of
   each cell (`fit_bias_model`, `DarkMatterFields.bias_model`). Stage 1 uses the 15-operator model, Stage 2 the
   8-operator one.

## Stage 1: counts (`counts.py`)

The count of each species in each cell is drawn from a learnt categorical distribution over n = 0…N_max.

- **Features**, 7M + 35 per cell:
  - shell means and standard deviations of the 3³ stencil of `dgm`, per species;
  - the same for the 4³ fine contrast;
  - rotation invariants of the sub-cell tensors and gradient;
  - the 15 bias operators.

  Each input field is standardized by its box mean and standard deviation (`count_meanstd`, `count_features`).
- **Base model** (`BaseCounts`): an MLP gives, per species, the coefficients of a generalized Poisson
  log-likelihood anchored at ln N̄ (dispersion γ, ln(n+1) and (n/N_max)² terms), plus a smooth count basis
  (`count_basis`: deltas at low n, then raised cosines).
- **Octant corrections** (`Residual`, `OctantCounts`): in octant i, the base logits receive an *odd* function of
  the residuals N − ⟨N⟩_base of the counts already drawn in the neighbours from earlier octants. Odd means that
  mean-field neighbours leave the base distribution unchanged. For species m ≥ 1, the correction also uses the
  earlier species of the same cell.
- **Training** (`train_counts`):
  - Base model: AdamW, 120 epochs, kept at its best validation loss.
  - Then one correction per octant and species, each trained alone against the frozen base: 45 epochs.
- **Sampling** (`OctantCounts.sample`): octant by octant, species by species, with key `jax.random.key(5000 +
  phase)`. Cells over `nobmax` galaxies in total are trimmed (`enforce_total`).

## Stage 2: galaxies within cells (`octants.py`, `flows.py`, `model.py`)

Given a cell's count, a normalizing flow maps base noise to the joint positions and velocities of its galaxies.

**Cell context** of a batch (`octants.OctantData.batch`):
- `features`, standardized flat features (`octants.flat_keys`):
  - `dgm` (3³ stencil per species), `finedgm` (4³);
  - `Nsclose`, the counts of the neighbouring cells;
  - the 8 bias operators;
  - the sub-cell tensors and gradient;
  - the cell's own counts `Ns`;
  - the 3³ cell and 2³ sub-cell matter velocities relative to the cell's (Galilean invariance).

  This makes 351 features for one species.
- `surround`: the galaxies already placed in neighbouring cells of earlier octants, `(B, S, 7)` = [1 + species,
  position relative to the cell centre, velocity]. Only galaxies within 0.8 cell of the centre along every axis are
  kept, up to `surround` slots.
- `massvels`, `finemassvels_pad`: uncentred matter velocities, for the interpolated matter flow.

**Packing** (`packing.py`): in-cell operations are quadratic in the number of slots, and most cells hold a few
galaxies. Cells therefore go to the narrowest bucket of slot widths 1, 4, 8, 16, ... up to `nobmax`, and each bucket
is evaluated densely, with empty slots masked everywhere (also in the batch normalizations, so the packing is exact).
The number of cells per bucket is static for `jit` and grows whenever a batch needs more: no cell is ever left out.

**Layers** (`SubgridFlow`), from noise to data:
1. `PositionSpline`: an autoregressive rational-quadratic spline over the 3 axes, from U(0,1)³.
   - Axis x: one spline per cell and species.
   - Axes y and z: one spline per galaxy, conditioned on its coordinate prefix and on a set-transformer encoding of
     the prefixes of all galaxies of the cell.
2. `PositionCNF`: a continuous normalizing flow over the joint configuration of the cell, in soft-uniform
   coordinates.
   - Velocity field: an MLP of the cell features, the instantaneous configuration (centre of mass, set encoding) and
     radial-basis pair forces from the galaxies of the cell and of the surround.
   - Integration: fixed-step RK4.
   - This is where close pairs and within-cell clustering come from.
3. `VelocityFlow`: per galaxy, the velocity relative to the local matter flow, Δv = v − v_m(u), through an
   affine ∘ RQ spline ∘ sinh-arcsinh bijector of a standard normal.
   - Conditioned on the cell features, the galaxy's position and species, a set encoding of the cell's positions,
     and pair encodings of the cell's galaxies and of the surround.
   - Causally, in 8 slot groups, also conditioned on the velocities of the cell's other galaxies.
4. `mass_velocity`: the sub-cell matter velocity, CIC-interpolated at the galaxy position, is added back.

**Training** (`model.train_octant`, `pipeline.train_flows`): one chain, 7 → 6 → 5 → 4 → 3 → 2 → 1 → 0 → 7, from
fresh initial weights (drawn as anotherpipe's, `compat.py`); each octant continues from the previous one and is saved
as that octant's model, and octant 7 is trained again last, warm, because its weights also generate the refinement
sweeps. (anotherpipe's production trains two independent chains, 7 → 6 → 5 → 4 and 3 → 2 → 1 → 0, available with
`--octants`.)
- Batches: 1728 cells, 432 per epoch, so an epoch covers a quarter of the box.
- Schedule: 4 epochs at peak learning rate 8e-4 for the chain start (octant 7), 2 epochs at 4e-4 otherwise (also for
  octant 7 retrained at the end).
- Phase 1: maximum likelihood of the spline and velocity flow on the true galaxies, with the CNF as the identity.
- Phase 2: flow matching of the CNF, other layers frozen, from spline samples to the true positions. The two are
  paired within each cell and species by an exact optimal assignment (`optimal_pairing`).
- Optimizer: RAdam, warmup-cosine learning rate, fresh for each phase.

**Generation** (`model.generate_box`): an empty catalogue with the Stage 1 counts is filled octant by octant, in
chunks of 5832 cells, with keys `split(PRNGKey(8 · phase + octant))`. Each chunk's surround is read from the
galaxies already written. Then one **refinement sweep** (`--sweeps`, default 1): each octant in turn is regenerated
with the octant-7 weights, conditioned on all 26 (generated) neighbours. The models are trained on true neighbours;
conditioned on generated ones in a single pass, they miss close pairs across cell walls and over-produce 2-4 Mpc/h
ones, which raised the real-space P(k) by 2-3% at k = 0.2-0.35 (LRG z = 0.5); one sweep removes it, a second adds
nothing. The velocity flow, trained on the true positions, is evaluated at the positions given by
`velocity_positions`:
- `cross` (the default): the final CNF positions, except that pairs of galaxies of different species are taken at the
  spline positions: the CNF draws the species independently, and their close cross-species pairs would otherwise
  inflate the velocity dispersion. The same as `final` for one species.
- `final`: the final CNF positions for all pairs.

`CellCatalog.export` returns, per tracer, an `(N, 6)` array: positions in [-L/2, L/2) and redshift-space
displacements, in Mpc/h.

## Configurations (`pipeline.configs`)

| config | tracers | z | `nobmax` | surround |
|---|---|---|---|---|
| `BGS_z0p300` | BGS | 0.3 | 136 | 200 |
| `LRG_z0p500`, `LRG_z0p725` | LRG | 0.5, 0.725 | 104 | 168 |
| `ELG_z1p175` | ELG | 1.175 | 64 | 128 |
| `ELG_QSO_z1p475` | ELG, QSO | 1.475 | 240 | 340 |
| `LRG_ELG_QSO_z0p950` | LRG, ELG, QSO | 0.95 | 248 | 384 |

Truth catalogues: `/dvs_ro/cfs/cdirs/desi/mocks/cai/abacus_HF/DR2_v2.0` (QSO: Lorentzian velocity errors).

## Running

Interactive GPU allocation, environment sourced on the node, local checkouts first on `PYTHONPATH`:

```bash
salloc -N 1 -C "gpu&hbm80g" -q interactive -t 01:00:00 -A cosmo_g --gpus-per-node 4 --job-name=claude_tracer
OUT=/pscratch/sd/a/adematti/claude/jaxsim_tracer/runs/LRG_z0p500
run() { srun -n 1 -c 32 --gpus-per-node=4 --gpu-bind=map_gpu:$1 --overlap bash -lc "source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main; \
    export PYTHONPATH=/global/u2/a/adematti/cosmodesi/jax-sim:/global/u2/a/adematti/cosmodesi/jax-power:\$PYTHONPATH; \
    python -m jaxsim.tracer.pipeline ${*:2} --config LRG_z0p500 --outdir $OUT --source anotherpipe"; }
run 0 train-counts                       # bias fits + Stage 1             -> counts.pkl
run 0 train-flows                        # Stage 2, octants 7 -> 0         -> flows_meanstd.pkl, flows_octant{0..7}.pkl
for s in 1 2 3 4; do run $((s - 1)) generate --seeds $s & done; wait   # -> gencatalog_model_seed00{s}.npz
```

- `--source anotherpipe` reads anotherpipe's cached PM grids (Stage 0 at equal inputs, for comparisons with his
  runs); `nbody` (the default) runs jaxsim's own PM.
- `--counts truth` generates with the true counts instead of Stage 1's.
- `--velocity-positions` selects the velocity rule (`cross`, the default, or `final`).

Timings on one A100, LRG z = 0.5: Stage 1 ~4 min, Stage 2 ~18 min, generation ~4 min per phase. ELG+QSO: Stage 2
~40 min.

## Differences from anotherpipe

Bugs found while reproducing his code stage by stage (numbered as the findings in
`cosmodesi/claude_jaxsim_tracer/README.md`); `jaxsim.tracer_pat` keeps his behaviour, `--fixes` switching each fix on.

| finding | anotherpipe | here |
|---|---|---|
| 1, velocity rule | velocities drawn at the spline positions for cells of up to 8 galaxies of a species (the flow was trained on the true positions): velocities 3% too small in rms, P0 and P2 3-4% high at k = 0.35 | `cross` / `final` (above) |
| 2, cell assignment | Stage 1 counts by jaxpower NGP (round, reciprocal multiply), Stage 2 slots by `floor`: they disagree in 5e-5 of the cells, where masks follow the slots and species labels the counts | one assignment (`catalogs.to_cells`) for counts, bias fits, slots, masks, species labels, features |
| 3, bias fit | fitted on the training and validation boxes | the training box only (the 15-operator design is kept) |
| 4, `Nsclose` | drops the (-1, -1, -1) neighbour and keeps the cell's own count | the 26 neighbours |
| 5, standardization | centred matter velocities divided by the std of the uncentred ones | by their own std (sub-cell tensors still over their 9 components, the Frobenius norm) |
| 6, float16 | slots, surround arithmetic, stencils, Stage 1 inputs in float16; generated velocities could overflow | float32 throughout |
| 7, truth order | an unseeded shuffle frozen in his caches | AbacusSummit file order, then a seeded per-species shuffle |
| 8, packing | static bucket capacities, fractions of the batch size: cells that fit no bucket would be dropped | capacities grown on demand, no cell left out |
| 10, process settings | `jax_enable_x64` set on importing his package (generation noise in float64) | noise in float32; the CLI sets `jax_default_matmul_precision='high'` explicitly |
| 12, truth velocities | positions sorted by a cell index computed on the device, velocities by one computed on the host, paired row by row: on GPUs 11.5% of the ELG+QSO galaxies carry another galaxy's velocity | velocities on their own galaxies |

Not changed: his training procedure and schedule (two chains, quarter-box epochs, RAdam warmup-cosine, his seeds), his
architectures and initialization distributions, the CNF wall clipping (9) and the parameters with zero gradient (11).

## Findings (2026-11-02 to 11-04)

### Reproducing anotherpipe

`jaxsim.tracer_pat` reproduces anotherpipe (commit 239e676) stage by stage, to float16 / device precision: Stage 0 grids,
bias operators and fits, Stage 1 sampler and training, Stage 2 inputs, surround, layers, initialization, the first
training steps and generation (positions identical to his catalogs given his weights). It reaches his production P(k)
only once it also reproduces a GPU-only bug (finding 12 above): his truth slots pair positions sorted by a cell index
computed on the device with velocities sorted by one computed on the host; the two disagree for 3e-6 of the galaxies,
which shifts the pairing so that, on GPUs (where his production was trained), 11.5% of the ELG+QSO galaxies carry the
velocity of another galaxy. On CPUs the slots are right, which is why it escaped stage-by-stage checks run on CPU.
Lesson: verify against the reference code on the device its production ran on.

Fixing the bugs (this package) does not by itself improve P(k): the bug-fixed pipeline has P0 1.61% RMS (LRG z = 0.5,
k in (0.02, 0.35), phases 1-4) against 1.10% for his production, because of the problem below.

### The cell-scale P(k) excess, and its cause

Real-space P(k) (LRG z = 0.5) separates the stages: with the generated galaxies moved to the cell centres (Stage 1
alone) P/P_truth - 1 is 0.4% RMS, with a -1% deficit at k = 0.02; with the true counts (Stage 2 alone) the low-k deficit
disappears but a +2-3% excess at k = 0.2-0.35, peaking at the cell scale, remains. Pair counts locate it: pairs within
a cell are right at all separations, pairs across cell walls are 37-44% / 67% of the truth below 0.5 / 1 Mpc/h and
10% in excess at 2-4 Mpc/h.

- The same excess is found on the training box itself (phase 0): not a generalization problem.
- Generated with the TRUE neighbour galaxies as surround (`generate --true-surround`, a diagnostic), the generated
  galaxies pair with those neighbours almost as the truth does (0.62, 0.93, 1.03, 1.02, 1.01 of the truth at r = 0-0.5,
  0.5-1, 1-2, 2-3, 3-4 Mpc/h), against 0.37, 0.67, 0.99, 1.10, 1.11 conditioned on generated neighbours.

So the per-cell model is about right; the error is the octant-by-octant generation: each octant's model is trained on
true neighbours and applied to generated ones (exposure bias).

### Fix (the defaults)

1. **One refinement sweep** after the octant-by-octant pass (`generate --sweeps 1`): each octant regenerated with the
   octant-7 weights, conditioned on all 26 generated neighbours. One sweep removes the 2-4 Mpc/h excess (0.95-0.99 of
   the truth); a second changes nothing.
2. **One training chain 7 6 5 4 3 2 1 0 7** (`pipeline.flow_chains`): the sweep uses the octant-7 model everywhere,
   and octant 7, the chain start trained from scratch, under-dispersed velocities by ~1% (P2 +2% at k = 0.3-0.4);
   retrained last, warm, its flow-matching loss falls from 0.000532 to 0.000498 and the P2 excess goes.

| LRG z = 0.5, phases 1-4, RMS of P / P_Abacus - 1 over k in (0.02, 0.35) | P0 | P2 | P4 | real space (phases 1, 2) |
|---|---|---|---|---|
| anotherpipe production | 1.10% | 1.38% | 1.13% | |
| bugs fixed, two chains, no sweep | 1.61% | 0.36% | 1.22% | 1.91% |
| bugs fixed, two chains, 1 sweep | 0.63% | 0.80% | 1.22% | 0.77% |
| two chains each ending with their start octant (7..4 7, 3..0 3), 1 sweep | 0.69% | 0.56% | 1.03% | 0.67% |
| **defaults: one chain 7 .. 0 7, 1 sweep** | **0.59%** | **0.52%** | **0.87%** | **0.51%** |

(P2, P4 residuals normalized by P0.) ELG+QSO z = 1.475 with two chains and one sweep, phases 1-4: ELG P0 / P2 / P4
1.19 / 0.90 / 2.07% (anotherpipe 1.23 / 0.76 / 2.14%, no sweep 1.98 / 1.05 / 2.26%), QSO 0.60 / 1.10 / 1.05%
(anotherpipe 2.37 / 1.05 / 1.16%, no sweep 1.25 / 1.37 / 1.00%); not yet rerun with the default chain.

### What did not help (LRG z = 0.5, before the sweep)

- More CNF integration steps (20 instead of 5: identical), more flow-matching epochs, twice the data per epoch.
- Giving the CNF the fine (576^3) matter density at each galaxy's position (`--cnf-density`), or the sub-cell fields
  (gradient, Hessian, tidal tensor, matter velocity, `--cnf-subcell`): more close cross-wall pairs but a larger 1-4
  Mpc/h excess (P0 RMS 2.8% and 2.5%).
- Conditioning the spline's second and third axes on the neighbour galaxies pair by pair (`spline.surround_pairs`): no
  change (the first axis is drawn per cell, not per galaxy).
- Dropping the fine-density stencil (`--drop-features finedgm`): neutral; dropping the sub-cell tensors and velocities:
  much worse (they carry most of the within-cell placement).
- Surround overflow: ruled out (at most 66 neighbour galaxies within reach, capacity 168).

These options are kept, off by default.

### Open

- Stage 1: P(k) of the counts ~1% low at k < 0.03 (also in anotherpipe's production): over 40 Stage 1 draws the
  count auto-power is -1.1 +- 0.2% at k = 0.025, while the count noise (sub-Poisson, including the covariance between
  neighbouring cells) is reproduced to 1% and a Stage 1 refinement sweep (`OctantCounts.sample(sweeps=...)`) changes
  nothing: the 15-operator linear bias model, fitted cell by cell, has a large-scale bias ~1% low.
- P0 1-2% low at k > 0.3 with the defaults (within the scatter of one Abacus box).
- Close cross-wall pairs still short (43% of the truth below 0.5 Mpc/h after the sweep).
- The sweep is a heuristic (Gibbs-like resampling with a model trained on true neighbours), not an exact sampler.
- ELG+QSO and the other configurations not yet rerun with the defaults; within-cell coordinates show a 3-5% ripple at
  the fine-grid period (negligible for k < 0.4), origin unknown.

## Module map

| module | content |
|---|---|
| `pipeline.py` | configurations, `prepare_box`, `train_counts`, `train_flows`, `generate`, CLI |
| `fields.py` | Stage 0: PM run, NGP painting, `DarkMatterFields`, bias operators and fits, stencils |
| `catalogs.py` | truth readers, cell assignment, `CellCatalog`, slot gather/scatter, export |
| `counts.py` | Stage 1: features, `BaseCounts`, `Residual` corrections, training, sampling |
| `octants.py` | octant lattice, surround, Stage 2 features and standardization, `OctantData` batches |
| `flows.py` | Stage 2 layers: `PositionSpline`, `PositionCNF`, `VelocityFlow`, pair encoders, matter velocity |
| `model.py` | `SubgridFlow`, optimal pairing, per-octant training, box generation |
| `nn.py`, `spline.py`, `packing.py` | MLPs, set transformer, surround encoder; rational-quadratic splines; bucket packing |
| `compat.py` | anotherpipe's parameter layout: initialization drawn as his, checkpoint loading |

Verification against anotherpipe, step by step, and P(k) against AbacusSummit:
`cosmodesi/claude_jaxsim_tracer/README.md` (scripts in `verify/`, tests in `tests/`).
