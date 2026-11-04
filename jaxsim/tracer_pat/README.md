# jaxsim.tracer_pat: sub-grid galaxy mocks on a particle-mesh run

> Frozen replication of anotherpipe (commit 239e676), his conventions and bugs included, kept as the reference;
> `--fixes` switches individual fixes on. The maintained pipeline is `jaxsim.tracer` (see its README, "Findings").

`jaxsim.tracer_pat` paints DESI-like galaxies (LRG, ELG, QSO, BGS) onto a cheap particle-mesh (PM) simulation. It
learns from one AbacusSummit high-fidelity (HF) box how many galaxies each cell holds and where they sit, given the
cell's dark matter. It then generates galaxy catalogues for any other PM box.

It is a port of P. McDonald's *anotherpipe* (DR2 v2.0 production path, single- and multi-tracer), in about 3000
lines of JAX/flax.nnx instead of about 20 000. By default it reproduces his code exactly, his bugs included. A
switch turns on the fixes (see [Conventions](#conventions-anotherpipe-exact-or-fixed)).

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
   `source='pat'` reads anotherpipe's cached grids instead.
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
galaxies. Cells therefore go to the narrowest of 5 buckets of slot widths, and each bucket is evaluated densely,
with empty slots masked everywhere.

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

**Training** (`model.train_octant`, `pipeline.train_flows`): two independent chains, 7 → 6 → 5 → 4 and
3 → 2 → 1 → 0, as in anotherpipe's production. Each chain starts from his initial weights; each octant continues from
the previous one of its chain and is saved as that octant's model. The chains run as two processes in parallel
(`--octants 7 6 5 4`, `--octants 3 2 1 0`).
- Batches: 1728 cells, 432 per epoch, so an epoch covers a quarter of the box.
- Schedule: 4 epochs at peak learning rate 8e-4 for the chain starts (octants 7 and 3), 2 epochs at 4e-4 otherwise.
- Phase 1: maximum likelihood of the spline and velocity flow on the true galaxies, with the CNF as the identity.
- Phase 2: flow matching of the CNF, other layers frozen, from spline samples to the true positions. The two are
  paired within each cell and species by an exact optimal assignment (`optimal_pairing`).
- Optimizer: RAdam, warmup-cosine learning rate, fresh for each phase.

**Generation** (`model.generate_box`): an empty catalogue with the Stage 1 counts is filled octant by octant, in
chunks of 5832 cells, with keys `split(PRNGKey(8 · phase + octant))`. Each chunk's surround is read from the
galaxies already written. The velocity flow is evaluated at positions given by `velocity_positions`:
- `blend` (anotherpipe's rule, the default): spline positions for cells of up to 8 galaxies of a species, moving
  towards the CNF positions above;
- `cross`/`final`: the final CNF positions (see Conventions below).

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
    python -m jaxsim.tracer_pat.pipeline ${*:2} --config LRG_z0p500 --outdir $OUT --source pat"; }
run 0 train-counts                       # bias fits + Stage 1             -> counts.pkl
run 0 train-flows                        # Stage 2, octants 7 -> 0         -> flows_meanstd.pkl, flows_octant{0..7}.pkl
for s in 1 2 3 4; do run $((s - 1)) generate --seeds $s & done; wait   # -> gencatalog_model_seed00{s}.npz
```

- `--source pat` reads anotherpipe's cached PM grids; `nbody` (the default) runs jaxsim's own PM.
- `--counts truth` generates with the true counts instead of Stage 1's.
- `--velocity-positions` overrides the velocity rule.
- `--fixes` selects the conventions (below). Pass the same `--fixes` to every step.

Timings on one A100, LRG z = 0.5: Stage 1 ~4 min, Stage 2 ~18 min, generation ~4 min per phase. ELG+QSO: Stage 2
~40 min.

## Conventions: anotherpipe-exact, or fixed

`conventions.py` selects them once per process. The pipeline CLI sets them with `--fixes`:

- **`--fixes none`** (the default): anotherpipe exactly, verified step by step against his own code. This includes
  his float16 storage, his two cell assignments of the truth, his bias fits on training plus validation boxes, his
  random-number streams and initial weights (`compat.py`), and his process-wide settings
  (`jax_default_matmul_precision='high'`, generation noise drawn in float64).
- **`--fixes all`**, or a subset:

| fix | what it changes |
|---|---|
| `velocity` | Velocities at the final (CNF) positions, which the flow was trained on (true positions); for several species, cross-species pairs at the spline positions (rule `cross`). |
| `assignment` | One assignment of the truth to cells (`floor`) for counts, bias fits, slots, masks and species labels. |
| `bias` | Bias models fitted on the training box only. |
| `nsclose` | Neighbour counts of the 26 neighbours. His drop (-1, -1, -1) and include the cell itself. |
| `massvels` | Centred matter-velocity features standardized by their own standard deviation. |
| `float32` | Slots, surround, stencils and Stage 1 inputs in float32. |
| `order` | Truth in file order, then a seeded shuffle. His follows an unseeded shuffle frozen in his caches. |
| `alignment` | Truth velocities on their own galaxies. His slots pair, row by row, positions sorted by a cell index computed on the GPU with velocities sorted by one computed on the host; they disagree for 3e-6 of the galaxies, which shifts the pairing so that on GPUs, where he trained, 11.5% of the galaxies carry another galaxy's velocity. |

Conventions are read when functions are traced. To switch within a process, call `jax.clear_caches()` after
`conventions.set_fixes`.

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
| `compat.py` | anotherpipe's parameter layout: his initialization, checkpoint loading |
| `conventions.py` | anotherpipe-exact vs fixed conventions |

Verification against anotherpipe, step by step, and P(k) against AbacusSummit:
`cosmodesi/claude_jaxsim_tracer/README.md` (scripts in `verify/`, tests in `tests/`).
