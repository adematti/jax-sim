# jaxsim

JAX-powered particle-mesh cosmological simulations, built on the mesh and particle primitives of
[jax-power](https://github.com/adematti/jax-power).

Everything is a pytree: simulations are `jax.jit`-able and differentiable, with respect to the
initial conditions *and* the cosmological parameters, and run on CPU, on one GPU, or sharded over
many.

## What's in there

| Module | Role |
|---|---|
| `jaxsim.background` | `Background`, a [cosmoprimo](https://github.com/cosmodesi/cosmoprimo) `DefaultBackground` extended with the growth factors of second and third order, integrated on its very grid with its very solver |
| `jaxsim.lpt` | Lagrangian perturbation theory to first (Zel'dovich), second and third order, and the mesh force |
| `jaxsim.nbody` | particle-mesh solvers stepped in growth time: `bullfrog` and `fastpm`, optionally P3M |
| `jaxsim.pp` | short-range particle-particle force of a P3M split, summed on the GPU (CUDA), with ghost particles from the neighbouring devices on a sharded mesh |
| `jaxsim.resample` | painting and reading on the GPU with jaxpower's CUDA kernels (cell-sorted runs, several meshes at once, read and kick in place), the particle-mesh force of `backend='cuda'`, on one device or sharded |
| `jaxsim.pyramid` | two-mesh force split: long range on a coarser mesh, short range solved on each device, so that the fine mesh is never transformed globally |
| `jaxsim.ic` | Gaussian initial conditions, drawn directly in Fourier space |
| `jaxsim.lensing` | full-sky convergence maps, accumulated shell by shell as a simulation steps |
| `jaxsim.kernels` | Fourier-space kernels (gradient, Hessian, Laplace, inverse Laplace, smoothing), spectral or finite-difference (order 2 or 4), e.g. `mesh.apply(kernels.gradient(mesh.attrs, axis=0))` |
| `jaxsim.utils` | particle grids, painting and reading, redshift-space distortions, peculiar velocities |

`unravel_grid(mattrs, positions)` takes a per-particle array back to the Lagrangian grid its
particles came from ---
`(nparticles, 3) -> (nx, ny, nz, 3)` --- so a displacement field can be indexed by the node a
particle started at. It is not a plain `reshape`: sharded, each device holds the mesh block it owns
rather than a contiguous range of the flat index, and a naive reshape puts 75% of the nodes in the
wrong place on a 2x2 decomposition. The reshape happens inside each device instead.

Conventions: the input mesh is the linear density contrast **linearly extrapolated to a = 1**,
the displacement is `x = q + D1(a) Psi1 + D2(a) Psi2 + ...` with `D2 ~ -3/7 D1^2`, and velocities are
stored in growth units, `v = dx / dD1` --- the natural time variable of the solvers, in which
the redshift-space displacement is simply `D1 f1 (v . n) n`. Solvers return `(positions, velocities)`,
with `velocities` `None` when they were not asked for.

## Example

```python
from jax import config
config.update('jax_enable_x64', True)

from cosmoprimo.fiducial import DESI
from jaxpower import MeshAttrs, BinMesh2SpectrumPoles, compute_mesh2_spectrum
from jaxsim import Background, SimAttrs, generate_gaussian_mesh, lpt, nbody, paint

# Linear power spectrum at a = 1
fiducial = DESI()
pk = fiducial.get_fourier().pk_interpolator().to_1d(z=0.)

mattrs = MeshAttrs(meshsize=256, boxsize=500.)
mesh = generate_gaussian_mesh(mattrs, lambda kvec: pk(sum(kk**2 for kk in kvec)**0.5), seed=42)
# growth for cold dark matter and baryons only, massive neutrinos staying smooth
background = Background(fiducial, mass='cb')

# 2LPT at z = 1
positions, velocities = lpt(mesh, background=background, a=0.5, order=2)
# 5-step BullFrog simulation down to z = 1, from Zel'dovich initial conditions at a = 0
positions, velocities = nbody(mesh, background=background, a=0.5, nsteps=5, solver='bullfrog')
# Several snapshots, sharing 9 steps
snapshots = nbody(mesh, background=background, a=[0.4, 0.7, 1.], nsteps=9)

# Painting and measuring is jaxpower's job
painted = paint(positions, mattrs, resampler='tsc', interlacing=3, compensate=True)
painted = painted / painted.mean() - 1.
bin = BinMesh2SpectrumPoles(mattrs, edges={'step': 0.005}, ells=0)
spectrum = compute_mesh2_spectrum(painted, bin=bin, los='z')
```

## Settings

Painting, the potential solve and the force reading share a handful of settings, which travel as one
`SimAttrs` --- as the mesh travels as one `MeshAttrs`. Every solver takes one, and keyword arguments
update it, so a caller writes out only what it cares about:

```python
from jaxsim import SimAttrs

simattrs = SimAttrs(resampler='pcs', compensate=True, halo_add=16)
positions, _ = nbody(mesh, background=background, a=0.5, nsteps=20, simattrs=simattrs)
positions, _ = lpt(mesh, background=background, a=0.5, order=3, resampler='pcs')  # same thing, inline
```

A scheme passed in is the scheme that runs. `nbody` wants `tsc` and compensation where a bare
`SimAttrs` wants `cic` and none (see *Accuracy* below), so it fills those in when given no scheme at
all --- and does not impose them on one it is given.

The fields are `mattrs` (the mesh to paint to --- for `nbody`, the one the forces are solved on,
which defaults to the grid the particles came from), `resampler`, `compensate`, `interlacing`,
`halo_add`, `gradient_order`, `laplace_order`, `smoothing`, and `pyramid` (see below). A misspelled
setting raises instead of being silently ignored.

`nbody` names none of them a second time in its own signature: they reach it as keyword arguments,
which update the scheme, so `resampler=`, `compensate=` and `mattrs=` are written inline exactly as
they are written in a `SimAttrs`. A setting named twice is a setting one of the two silently loses.

## Solvers

Both solvers step uniformly in the growth factor `D1`, with a drift-kick-drift sequence whose kick reads
`v -> alpha v + (1 - alpha) F / (D1 + dD1 / 2)`:

- **BullFrog** ([Rampf, List & Hahn 2024](https://arxiv.org/abs/2409.19049)): `alpha` is chosen such that
  the kick is exact for 2LPT. A single step from `D1 = 0` reproduces 2LPT, so the simulation can be started
  at `a_init = 0`, where the initial conditions are trivial.
- **FastPM** ([Feng et al. 2016](https://arxiv.org/abs/1603.00476)): the kick is exact for the Zel'dovich
  approximation only, so it must be started at a non-zero `a_init`.

Both reduce to the same continuum equation of motion, `x'' + (3 / 2D) x' = (3 / 2D^2) F`, and both
reproduce its second order solution `(1 - alpha) / dD1 -> 3 / 2D1` to 6e-5 in an exactly
Einstein-de Sitter universe (`tests/test_nbody.py::test_alpha`).

`make_step` hands the drift-kick-drift step out on its own, for a loop `nbody` does not cover ---
a schedule of its own, a diagnostic between steps. Compile the *whole* step, and donate the state:
XLA then sees every mesh-sized temporary at once and places the buffers itself, which at 512³
particles on an A100 peaks exactly where separately compiled stages do (19.3 GB), a few per cent
faster.

```python
import jax
from jaxsim import make_step

growths = background.growth_factor(1. / jnp.array([0.1, 0.2, 0.4, 0.7, 1.]) - 1.)
step = jax.jit(make_step(background, dgrowth, simattrs, solver='bullfrog'), donate_argnums=(0,))
for growth in growths:
    state = step(state, growth)[0]  # state = (positions, velocities), from `lpt`
```

From a linear field, `nbody` builds 2LPT initial conditions read with `cic` --- `cic` because the
particles are still on the mesh grid, where it reads a mesh *exactly* and anything wider would only
smooth them, and second order because that is what both solvers are exact at. Those are not
settings. For anything else, displace the particles yourself and hand `nbody` the state
`(positions, velocities)` instead of a mesh: the initial conditions become entirely yours, at the
order and with the scheme you choose. The mesh the forces are solved on then has to come from the
scheme, being the one thing the particles do not carry:

```python
state = lpt(mesh, background=background, a=0.05, order=3, simattrs=SimAttrs(resampler='pcs', compensate=True))
positions, _ = nbody(state, background=background, a=1., a_init=0.05, nsteps=20,
                     simattrs=SimAttrs(mattrs=mesh.attrs, resampler='pcs', compensate=True))
```

`fastpm` must be started at `a_init > 0`, where the growth factors are those of the initial
conditions; `bullfrog` starts at `a_init = 0`, where they vanish. Below `a = 1 / 501` (`z = 500`),
where the growth ODE is integrated from, as cosmoprimo's, every order is continued as its matter domination power
law `D_n ~ a^n` --- so an early start is fine, and no longer silently `nan`.

## Lagrangian perturbation theory

`lpt(..., order=n)` displaces particles with

`Psi = D1 Psi1 + D2 Psi2 + D3a Psi3a + D3b Psi3b + D3c Psi3c`,

the third order carrying two longitudinal terms --- the determinant of the first order Hessian, and
the mixed invariant of the first and second order ones --- and one **transverse** term, the curl of
the inverse Laplacian of the antisymmetric part of their product, as in
[monofonIC](https://github.com/cosmo-sims/monofonIC) and
[DISCO-DJ](https://github.com/cosmo-sims/DISCO-DJ). Deep in matter domination the coefficients tend
to `-3/7`, `-1/3`, `10/21`, `-1/7`; `Background` solves them for the actual expansion history.

## Initial conditions

`generate_gaussian_mesh` draws the modes *directly in Fourier space*, which costs no transform and
hands the field back in the form the LPT sources want. The modes of a real field are not free of each
other, and rather than drawing twice as many numbers as there are degrees of freedom and projecting,
a mesh of `N` real Gaussians is *permuted* onto the `N` modes, one number per degree of freedom ---
following `rg2cgh` of [montecosmo](https://github.com/hsimonfroy/montecosmo), written here for a mesh
of any dimension and any (odd included) size.

## Two-mesh force

`pyramid=2` in the settings of `nbody` (`backend='cuda'`) splits the potential with a Gaussian, as P3M does: the long range,
`exp(-k^2 r_s^2) phi`, on a mesh four times coarser, the short range, `(1 - exp(-k^2 r_s^2)) phi`, on the force mesh.
Sharded, the short range is solved *locally* on each device, on its block and a halo as deep as the reach of the force
(`rcut` split scales) plus the drift of its particles: the fine mesh is never transformed globally.
`r_s` is `PyramidAttrs.rsplit` cells of the coarse mesh (`tests/test_sharded_nbody.py`).

## Lensing

`compute_convergence` returns the full-sky HEALPix map of one shell of the light cone. The map up to the source plane is the
sum of those of the shells that the steps of `nbody` sweep, given by its `step_callback`:

```python
from jaxsim import compute_convergence, nbody

shells = []

def step_callback(positions, *zrange):
    shells.append(compute_convergence(positions, zrange, zsource=0.35, background=background, boxsize=2000., nside=1024))

nbody(mesh, background=background, a=1., nsteps=20, scan=False, step_callback=step_callback)
convergence = sum(shells)
```

Each step contributes the particles whose comoving distance falls in the shell it swept, under the
Born approximation.

## Large runs

Particle arrays, not meshes, set the memory footprint: 1152³ particles are 18 GB of positions in
single precision, and the gather buffers of a painting are as large again. The knobs:

- **sharding**: run under `srun -n 4`, with `jax.distributed.initialize()` and jaxpower's
  `create_sharding_mesh()`. Meshes and particles are split along the first two axes; each device owns
  a block and the particles that started in it. `halo_add` must cover the distance particles have
  moved out of their block.
- `scan=False` in `nbody`: the steps run in a Python loop of jitted calls with the state donated,
  so the particle arrays are held once rather than twice; forward-only, and required by `step_callback`.
- `with_velocity=False` in `lpt`: skips three FFTs and one particle-sized array.
- `mattrs` in the scheme: solve the force on a coarser (or finer) mesh than the particle grid,
  `SimAttrs(mattrs=mesh.attrs.clone(meshsize=...))`.

Positions are updated one component at a time. The particle-mesh step donates its state, so the
particle array is never duplicated there; the LPT displacement is deliberately *not* jitted on its
own, which costs one particle array on a single device (61.6 GB against 58.0 for 2LPT at 768³) and
saves more than that sharded, where memory actually binds (23.1 GB a device against 26.7 at 768³
over four). On one 80 GB A100 this runs 2LPT with 1152³ particles and BullFrog with
864³ --- measured before that change, and due a re-check. Third order is the greedy one --- it holds a dozen mesh-sized arrays at once, since its
sources need both Hessians together --- and at 864³ it needs several devices: four of them run it
in 12 s.

## Accuracy

The force is computed by painting the particles to the mesh and reading the gradient of the potential
back at their positions. Both operations convolve the field with the resampler window, and this matters:

| Resampler | `compensate` | `P / P_lin` at `k < 0.05`, 5 / 20 steps |
|---|---|---|
| `cic` | `False` | 0.958 / 0.934 |
| `cic` | `True` | 0.950 / 0.844 |
| `tsc` | `True` | 0.993 / 0.991 |
| `pcs` | `True` | 0.997 / 0.998 |

(128³ particles in a 1 Gpc/h box; the large-scale power must stay linear, whatever the number of steps.)
Hence the defaults of `nbody`: `resampler='tsc'`, `compensate=True`.


## GPU kernels and P3M

Painting and reading are jaxpower's CUDA kernels on the GPU (`jaxpower.resamplers`, `backend='auto'`, when
jaxpower is built with its extension), with either backend. `SimAttrs(backend='cuda')` drives them through
`jaxsim.resample` (one device, forward only, spectral or finite-difference gradient): the same force as
jaxpower's to round-off, and with `scan=False` `nbody` keeps the particles sorted by cell, re-sorted every
`sort_every` steps, so that painting sums runs of particles in registers before its atomic adds and the
force is read and kicked into the velocities in place. 576³ particles, 40 steps on one A100: 19.4 s with
jaxpower's JAX paint / read (`backend='jax'` of `jaxpower.resamplers`), 4.9 s here. `low_memory=True` solves one force component at a time (54 bytes a
particle over a run: 1024³ fits one 80 GB A100).

`SimAttrs(pp=True)` (or `pp=PPAttrs(...)`) turns the run into a P3M one: the mesh keeps the force
filtered by `exp(-k² r_s²)`, `jaxsim.pp` sums the rest over pairs closer than `4.5 r_s` on a chaining
mesh. The pair sum is turned on at `a_start = 0.2` only (from `a = 0` it loses 6-8% of the power at
k = 0.3); it then converges with steps (k = 2: 98% of AbacusSummit at 90 steps, against 70% for PM).
The default split `r_s = 0.75` cells is half the cost of Gadget's 1.25 for the same clustering.

```python
from jaxsim import SimAttrs, PPAttrs, nbody

simattrs = SimAttrs(mattrs=mesh.attrs, resampler='tsc', compensate=True, backend='cuda', pp=PPAttrs(a_start=0.4))
# 10 PM steps to a = 0.4, then 30 P3M steps to z = 0.5
positions, velocities = nbody(mesh, background=background, a=[0.4, 0.667], nsteps=[10, 30], scan=False, simattrs=simattrs)[-1]
```

The pair-force kernel in `csrc/` forms the compiled extension `jaxsim._cuda`, which registers it with JAX
on import (the painting and reading kernels are jaxpower's, in `jaxpower._cuda`). `pip install .` builds it
(scikit-build-core, pybind11) when a CUDA compiler is found, and installs jaxsim without it otherwise. For a working copy on `PYTHONPATH`, build it in place,
on a GPU node:

```bash
module load cudatoolkit/13.0
cmake -S . -B build -DCMAKE_CXX_COMPILER=g++ -DPython_EXECUTABLE=$(which python) && cmake --build build
```

Called under a sharding mesh, `nbody` runs over `P_x x P_y` GPUs, one process per GPU. Every function it calls takes sharded
inputs, as jaxpower's `paint` and `read` do: particles never leave the device they were born on (a halo of `halo_add` cells absorbs
their drift, checked every step), and the density is a sharded jaxpower mesh, with jaxpower's pencil transform and halo
exchange. The scheme is the same `SimAttrs` as on one device, the particles come back in the same flat arrays
(`unravel_grid` puts them on the Lagrangian grid), and `jaxpower.save` writes them in parallel. Any mesh size and box size, cells
need not be cubic:

```python
from jaxpower import MeshAttrs, RealMeshField, create_sharding_mesh, save
from jaxpower.mesh import scatter_array
from jaxsim import nbody, unravel_grid

mattrs = MeshAttrs(meshsize=density.shape, boxsize=1000., dtype='f4')  # density: numpy array, memory-mapped
sharding_mesh = create_sharding_mesh((1, 4))  # slabs, the fastest on one node; e.g. (4, 4) on four
with sharding_mesh:
    # each process reads the blocks of its own devices
    mesh = RealMeshField(scatter_array(density, mpiroot=None), attrs=mattrs)
    positions, velocities = nbody(mesh, background=background, a=0.5, nsteps=20)
    save('positions.h5', {'positions': unravel_grid(mattrs, positions)}, attrs=mattrs.__getstate__())
```

`pyramid=2` solves the long range on a 4x coarser mesh and the short range
locally (22% off a step across nodes; slower within one node), `pp=True` adds the pair sum
with ghost particles from the neighbouring devices. 1152³ particles on 4 A100 (1 node): 0.36 s a step in slabs, 0.43 s on
2 x 2 devices, 52 bytes a particle; writing positions and velocities (37 GB) takes 28 s. 2304³ particles on 16 A100 (4 nodes): 1.09 s a
step with `pyramid=2`, 1.24 s without (measured in November 2026, before the transforms moved to jaxpower). Across nodes NCCL must go through the Slingshot libfabric
plugin, and XLA's latency hiding scheduler must be on
(`XLA_FLAGS=--xla_gpu_enable_latency_hiding_scheduler=true`): over TCP sockets a step is 14x slower.
`scripts/run_distributed.py` runs such a simulation from AbacusSummit initial conditions (its
docstring gives the Perlmutter commands) and writes one `.h5` file per output, the particles on the Lagrangian grid.

What was measured and dropped is kept in the `jax-sim-dev` working copy: shared-memory tiled paints,
tiled / float4 / Newton's-third-law pair kernels, chunked or bfloat16 transposes, single-level mesh
refinement, a CUDA tree for the short range, particle splitting (zoom), and the galaxy models.

## Validation against AbacusSummit

`scripts/compare_abacus.py` runs 1LPT, 2LPT, 3LPT and BullFrog from the very AbacusSummit initial
conditions of the base box (2 Gpc/h) and compares them, at z = 0.8, to the field painted from its
particle subsample:

```bash
srun -n 1 python scripts/compare_abacus.py --todo reference
srun -n 4 python scripts/compare_abacus.py --todo sims measure plot
```

At the settings the accuracy study settled on --- 576³ initial field zero-padded to an 864³ particle
grid, `pcs` with compensation, 20 BullFrog steps:

| | `T = sqrt(P / P_ref)` at k = 0.2 / 0.5 / 0.8 | `r` at k = 0.2 / 0.5 / 0.8 | 864³ on 4 A100 |
|---|---|---|---|
| 1LPT | 0.932 / 0.796 / 0.677 | 0.9913 / 0.9535 / 0.8862 | 7.5 s |
| 2LPT | 0.951 / 0.831 / 0.696 | 0.9993 / 0.9846 / 0.9277 | 9.3 s |
| 3LPT | 0.978 / 0.846 / 0.686 | 0.9995 / 0.9798 / 0.8986 | 11.8 s |
| BullFrog, 20 steps | **0.998 / 0.991 / 0.974** | **1.0000 / 0.9992 / 0.9865** | 26.7 s |

The comparison runs to the mesh Nyquist frequency, `k = 0.905`, not to the `k = 0.2` this table used
to stop at. Two things only show up out there. BullFrog holds the matter field to **1% in amplitude
to k = 0.5** and 2.6% at k = 0.8, with `r > 0.986` throughout --- so at these settings the
displacement is not what limits anything built on top of it. And **3LPT decorrelates faster than
2LPT beyond k ≈ 0.3**: it wins on amplitude (0.846 against 0.831 at k = 0.5) and loses on phase
(0.9798 against 0.9846). Third order buys the envelope at the cost of the modes, which is worth
knowing before reaching for it as a cheap substitute for the particle mesh.

The reference is the 3% particle subsample (10^10 particles, 68 files) painted on a 576³ mesh; that
step is single-process, its particles being in no particular order. Outputs go to
`$SCRATCH/jax-sim/scripts/`.

## Validation against FastPM

`scripts/reproduce_fastpm.py` runs [fastpm-python](https://github.com/rainwoodman/fastpm-python) and
`jaxsim` side by side from *the same* linear field, on the same particle grid, and compares them
particle by particle. Everything around the solver is matched exactly, which is what makes the
comparison a statement about the scheme:

- FastPM's growth is matter + Λ with no radiation (`MatterDominated` takes a single `Om0`), so the
  cosmology is built with `T_cmb = 0` --- the two `D1` then agree to **3e-8**, asserted by the script.
- FastPM's force is a spectral inverse Laplacian and the fourth order finite-difference gradient
  `(8 sin w - sin 2w) / 6`, painted and read with cic and compensated nowhere: hence
  `gradient_order=4`, `laplace_order=None`, `resampler='cic'`, `compensate=False`.
- FastPM steps in `a`, `jaxsim` in `D1`. Passing FastPM's stages as `a=[...]` with one step each
  makes both visit the same times.

The 2LPT initial conditions come out **identical** (3e-4 Mpc/h rms at 256³, i.e. 1e-4 of a cell).
What is left is the scheme: FastPM is kick-drift-kick with the force at the end of the drift,
`jaxsim` drift-kick-drift with the force at mid-step. Both are second order accurate, so their
difference is a truncation error, and it goes away as the steps are refined --- 256³ in 1 Gpc/h,
from a = 0.1:

| steps | rms Δx / rms displacement | `sqrt(P / P_fastpm) - 1`, k < 0.1 | `1 - r`, k < 0.1 |
|---|---|---|---|
| 1 | 5.4% | +6.0e-3 | 3.5e-4 |
| 2 | 3.1% | +2.6e-3 | 1.1e-4 |
| 5 | 1.2% | +1.1e-3 | 1.5e-5 |
| 10 | 0.44% | +4.4e-4 | 2.3e-6 |
| 20 | 0.13% | +1.5e-4 | 2.1e-7 |

The particle-by-particle difference reaches its asymptotic `nsteps^-2` only past ten steps: at one
or two, a single step spans a = 0.1 to 1 and nothing is asymptotic. At twenty steps the two codes
agree to a thousandth of a displacement, and their fields to 1.5e-4 in amplitude.

```bash
srun -n 1 --gpus-per-node=1 python scripts/reproduce_fastpm.py --meshsize 256 --boxsize 1000 --nsteps 1 2 5 10 20
```

`fastpm-python` is pure python over `pmesh`, `pfft` and `mpsort`, all of which the cosmodesi stack
ships. It imports `nbodykit` for one `isinstance` check and reads exactly one attribute off the
cosmology, `Om0`; the script stands in for that rather than pulling in a package that no longer
builds. Clone it next to this one:

```bash
git clone https://github.com/rainwoodman/fastpm-python.git
```

## Tests

```bash
python tests/test_background.py   # growth factors, on top of cosmoprimo's background
python tests/test_lpt.py          # Zel'dovich and second order, RSD
python tests/test_lpt3.py         # third order, against a converged particle mesh
python tests/test_nbody.py        # the solvers, and that one BullFrog step is 2LPT
python tests/test_ic.py           # initial conditions drawn directly in Fourier space
python -m pytest tests/test_resample.py tests/test_pp.py   # CUDA kernels, P3M (one GPU)
python scripts/compare_spectra.py --meshsize 256 --boxsize 500 --output spectra.png
```

Two of them need several processes:

```bash
srun -n 4 python tests/test_sharded_basics.py
srun -n 4 python tests/test_sharded_nbody.py    # forces (PM, two-mesh, P3M) and nbody against one device
```

At NERSC, run them inside an interactive allocation, with the cosmodesi stack sourced and the local
`jax-power` and `jaxsim` checkouts first on `PYTHONPATH` --- the stack ships its own copies, which
would otherwise shadow them:

```bash
source /global/common/software/desi/users/adematti/cosmodesi_environment.sh main

salloc -N 1 -C "gpu&hbm80g" -t 02:00:00 --gpus-per-node 4 --qos interactive --account desi
srun -n 1 python tests/test_nbody.py
```

At 864³ and beyond, run in single precision --- which is also what keeps the particle gather indices
32-bit: `JAX_ENABLE_X64=0 ... --dtype f4`.
