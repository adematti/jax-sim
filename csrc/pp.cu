// Short-range (particle-particle) force of a P3M / TreePM split, as an XLA FFI custom call.
//
// The total force is split as in Gadget's TreePM (Springel 2005, Eqs. 4-6): the particle mesh
// solves the long-range part, the potential filtered by exp(-k^2 r_s^2), and this kernel sums the
// complementary short-range part over pairs closer than r_cut,
//
//     a_i = sum_j (x_j - x_i) S(r) f(r),
//     S(r) = erfc(r / 2 r_s) + r / (r_s sqrt(pi)) exp(-r^2 / 4 r_s^2),
//
// with f(r) = 1 / r^3, softened by Gadget's spline kernel below h = 2.8 epsilon (Plummer-equivalent
// softening epsilon). The normalization (mass, G, 4 pi) is left to the caller.
//
// The neighbour search is a chaining mesh of nchain^3 cells of r_cut / subdiv, built *by the caller*
// (jaxsim.pp): particles wrapped into the box and sorted by cell, with the first particle and the
// number of particles of each cell. One thread per (sorted) particle walks the (2 subdiv + 1)^3 cells
// around its own, skipping those farther than r_cut. Since particles of a cell are contiguous, the
// threads of a warp mostly read the same neighbours, served from cache. Positions being wrapped, the
// periodic image of a neighbouring cell is a shift by one box size, set once per cell rather than
// found pair by pair.
//
// The kernel is bound by warp divergence (Nsight Compute: 15.7 of 32 threads active, issue slots 76%),
// not by loads: shared-memory tiles, float4 loads and Newton's third law were tried and measured no
// faster (0.6-1.04x, clustered 576^3 on an A100); they stay in jax-sim-dev.

#include <cmath>
#include <cstdint>
#include <string>
#include <type_traits>

#include <cuda_runtime.h>

#include "xla/ffi/api/ffi.h"

namespace ffi = xla::ffi;


template <typename T> __device__ __forceinline__ T dev_sqrt(T x);
template <> __device__ __forceinline__ float dev_sqrt(float x) { return sqrtf(x); }
template <> __device__ __forceinline__ double dev_sqrt(double x) { return sqrt(x); }
template <typename T> __device__ __forceinline__ T dev_erfc(T x);
template <> __device__ __forceinline__ float dev_erfc(float x) { return erfcf(x); }
template <> __device__ __forceinline__ double dev_erfc(double x) { return erfc(x); }
template <typename T> __device__ __forceinline__ T dev_exp(T x);
template <> __device__ __forceinline__ float dev_exp(float x) { return expf(x); }
template <> __device__ __forceinline__ double dev_exp(double x) { return exp(x); }


template <typename T>
struct PairParams {
    T boxsize[3];
    T inv2rsplit;  // 1 / (2 r_s)
    T rcut2;       // r_cut^2
    T h, hinv, hinv3;  // spline softening length h = 2.8 epsilon; h = 0 for none
};


// 1 / r^3, softened by Gadget-2's spline below h (forcetree.c).
template <typename T>
__device__ __forceinline__ T softened_newton(T r, T r2, T rinv3, const PairParams<T> &p) {
    if (r >= p.h) return rinv3;
    const T q = r * p.hinv;
    if (q < (T)0.5) return p.hinv3 * ((T)10.666666666667 + q * q * ((T)32. * q - (T)38.4));
    return p.hinv3 * ((T)21.333333333333 - (T)48. * q + (T)38.4 * q * q - (T)10.666666666667 * q * q * q - (T)0.066666666667 / (q * q * q));
}


// Factor K(r) of the pair term (x_j - x_i) K(r).
template <typename T>
__device__ __forceinline__ T pair_factor(T r2, const PairParams<T> &p) {
    const T r = dev_sqrt(r2);
    const T u = r * p.inv2rsplit;
    // 2 / sqrt(pi)
    const T shortrange = dev_erfc(u) + (T)1.1283791670955126 * u * dev_exp(-u * u);
    return shortrange * softened_newton(r, r2, (T)1. / (r2 * r), p);
}


// Single precision: one exponential for both terms, erfc(u) = t P(t) exp(-u^2) with
// t = 1 / (1 + 0.3275911 u), Abramowitz & Stegun 7.1.26, absolute error below 1.5e-7.
template <>
__device__ __forceinline__ float pair_factor(float r2, const PairParams<float> &p) {
    const float rinv = rsqrtf(r2);
    const float r = r2 * rinv;
    const float u = r * p.inv2rsplit;
    const float gauss = __expf(-u * u);
    const float t = __fdividef(1.f, 1.f + 0.3275911f * u);
    const float poly = t * (0.254829592f + t * (-0.284496736f + t * (1.421413741f + t * (-1.453152027f + t * 1.061405429f))));
    const float shortrange = gauss * (poly + 1.1283791670955126f * u);
    return shortrange * softened_newton(r, r2, rinv * rinv * rinv, p);
}


// One thread per (sorted) particle. The chaining cells are r_cut / M wide (M = subdiv): the particle visits the
// (2M + 1)^3 cells around its own, skipping those whose box is farther than r_cut from it (exact distance from the
// particle to the box, axis by axis, before any of their particles is loaded). With M = 1 that is the 27-cell walk,
// a volume 6.4x the r_cut sphere; M = 2 / 3 brings the volume tested close to the sphere.
// Tabulated pair factor: g(r) = K(r) r^3 = S(r) x (softening correction), smooth and bounded, on ntable + 1 points
// uniform in r over [0, r_cut] (built by jaxsim.pp); K(r) = g(r) / r^3, linearly interpolated. Replaces the exponential,
// the erfc approximation, the division and the softening branch by a cached load and a multiply-add.
__device__ __forceinline__ float table_factor(float r2, const float *__restrict__ table, const int ntable, const float scale) {
    const float rinv = rsqrtf(r2);
    const float x = r2 * rinv * scale;  // r ntable / r_cut, in [0, ntable)
    const int i = min((int)x, ntable - 1);
    const float t = x - (float)i;
    const float g0 = __ldg(&table[i]), g1 = __ldg(&table[i + 1]);
    return (g0 + t * (g1 - g0)) * rinv * rinv * rinv;
}

template <typename T>
__device__ __forceinline__ T pair_or_table(T r2, const PairParams<T> &p, const float *__restrict__ table, const int ntable, const float scale) {
    return pair_factor(r2, p);
}

template <>
__device__ __forceinline__ float pair_or_table(float r2, const PairParams<float> &p, const float *__restrict__ table, const int ntable, const float scale) {
    return ntable > 0 ? table_factor(r2, table, ntable, scale) : pair_factor(r2, p);
}


template <typename T, int M>
__global__ void pp_force_kernel(const T *__restrict__ positions, const int32_t *__restrict__ cells,
                                const int32_t *__restrict__ cell_start, const int32_t *__restrict__ cell_count,
                                const int64_t size, const int n0, const int n1, const int n2,
                                const PairParams<T> p, const int skip_cell, const float *__restrict__ table, const int ntable,
                                const float table_scale, T *__restrict__ acc) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= size) return;
    const int cell = cells[i];
    if (cell == skip_cell) {  // parked (unused buffer slots, e.g. ghost particles): no force, and never a source
        acc[3 * i] = acc[3 * i + 1] = acc[3 * i + 2] = (T)0;
        return;
    }
    const T xi = positions[3 * i], yi = positions[3 * i + 1], zi = positions[3 * i + 2];
    const int c2 = cell % n2, c1 = (cell / n2) % n1, c0 = cell / (n1 * n2);
    const T cs0 = p.boxsize[0] / n0, cs1 = p.boxsize[1] / n1, cs2 = p.boxsize[2] / n2;
    T ax = 0, ay = 0, az = 0;
    for (int d0 = -M; d0 <= M; d0++) {
        // distance along x from the particle to the neighbouring cell's slab (unwrapped coordinates)
        const T g0 = (d0 > 0) ? (c0 + d0) * cs0 - xi : ((d0 < 0) ? xi - (c0 + d0 + 1) * cs0 : (T)0);
        const T r0 = g0 > (T)0 ? g0 * g0 : (T)0;
        if (r0 >= p.rcut2) continue;
        int b0 = c0 + d0;
        // the neighbour across the box edge is its periodic image, one box size away
        const T s0 = (b0 < 0) ? -p.boxsize[0] : ((b0 >= n0) ? p.boxsize[0] : (T)0);
        b0 += (b0 < 0) ? n0 : 0;
        b0 -= (b0 >= n0) ? n0 : 0;
        for (int d1 = -M; d1 <= M; d1++) {
            const T g1 = (d1 > 0) ? (c1 + d1) * cs1 - yi : ((d1 < 0) ? yi - (c1 + d1 + 1) * cs1 : (T)0);
            const T r01 = r0 + (g1 > (T)0 ? g1 * g1 : (T)0);
            if (r01 >= p.rcut2) continue;
            int b1 = c1 + d1;
            const T s1 = (b1 < 0) ? -p.boxsize[1] : ((b1 >= n1) ? p.boxsize[1] : (T)0);
            b1 += (b1 < 0) ? n1 : 0;
            b1 -= (b1 >= n1) ? n1 : 0;
            for (int d2 = -M; d2 <= M; d2++) {
                const T g2 = (d2 > 0) ? (c2 + d2) * cs2 - zi : ((d2 < 0) ? zi - (c2 + d2 + 1) * cs2 : (T)0);
                if (r01 + (g2 > (T)0 ? g2 * g2 : (T)0) >= p.rcut2) continue;
                int b2 = c2 + d2;
                const T s2 = (b2 < 0) ? -p.boxsize[2] : ((b2 >= n2) ? p.boxsize[2] : (T)0);
                b2 += (b2 < 0) ? n2 : 0;
                b2 -= (b2 >= n2) ? n2 : 0;
                // particle i, moved to the image of the box the neighbouring cell is in: dx = x_j - x_i + s
                const T xs = xi - s0, ys = yi - s1, zs = zi - s2;
                const int neighbour = (b0 * n1 + b1) * n2 + b2;
                const int64_t start = cell_start[neighbour], stop = start + cell_count[neighbour];
                for (int64_t j = start; j < stop; j++) {
                    const T dx = positions[3 * j] - xs, dy = positions[3 * j + 1] - ys, dz = positions[3 * j + 2] - zs;
                    const T r2 = dx * dx + dy * dy + dz * dz;
                    // r2 == 0: the particle itself (or one on top of it, which pulls nowhere)
                    if (r2 >= p.rcut2 || r2 == (T)0) continue;
                    const T factor = pair_or_table(r2, p, table, ntable, table_scale);
                    ax += dx * factor;
                    ay += dy * factor;
                    az += dz * factor;
                }
            }
        }
    }
    acc[3 * i] = ax;
    acc[3 * i + 1] = ay;
    acc[3 * i + 2] = az;
}


template <ffi::DataType dtype>
ffi::Error pp_force_impl(cudaStream_t stream, ffi::Buffer<dtype> positions, ffi::Buffer<ffi::S32> cells,
                         ffi::Buffer<ffi::S32> cell_start, ffi::Buffer<ffi::S32> cell_count, ffi::Buffer<ffi::F32> table,
                         int64_t nchain0, int64_t nchain1, int64_t nchain2,
                         double boxsize0, double boxsize1, double boxsize2,
                         double rsplit, double rcut, double softening, int64_t subdiv, int64_t skip_cell,
                         ffi::ResultBuffer<dtype> acc) {
    using T = ffi::NativeType<dtype>;
    const auto dims = positions.dimensions();
    if (dims.size() != 2 || dims[1] != 3) return ffi::Error::InvalidArgument("pp_force: positions must be of shape (N, 3)");
    const int64_t size = dims[0];
    if ((int64_t)cells.element_count() != size) return ffi::Error::InvalidArgument("pp_force: one cell index per particle expected");
    const int64_t ncells = nchain0 * nchain1 * nchain2;
    if ((int64_t)cell_start.element_count() != ncells || (int64_t)cell_count.element_count() != ncells)
        return ffi::Error::InvalidArgument("pp_force: cell_start and cell_count must have nchain0 * nchain1 * nchain2 entries");
    if (subdiv < 1 || subdiv > 4) return ffi::Error::InvalidArgument("pp_force: subdiv must be 1, 2, 3 or 4");
    // no cell visited twice through the periodic wrap
    if (nchain0 < 2 * subdiv + 1 || nchain1 < 2 * subdiv + 1 || nchain2 < 2 * subdiv + 1)
        return ffi::Error::InvalidArgument("pp_force: the chaining mesh must be at least 2 subdiv + 1 cells wide along each axis");
    if (size == 0) return ffi::Error::Success();

    PairParams<T> p;
    const double boxsize[3] = {boxsize0, boxsize1, boxsize2};
    for (int axis = 0; axis < 3; axis++) {
        p.boxsize[axis] = (T)boxsize[axis];
    }
    p.inv2rsplit = (T)(0.5 / rsplit);
    p.rcut2 = (T)(rcut * rcut);
    const double h = 2.8 * softening;
    p.h = (T)h;
    p.hinv = (T)(h > 0. ? 1. / h : 0.);
    p.hinv3 = p.hinv * p.hinv * p.hinv;

    const int nthreads = 256;
    const int64_t nblocks = (size + nthreads - 1) / nthreads;
    // table of ntable + 1 entries over [0, r_cut] (float32 only; fewer than 2 entries: the exact formula)
    const int ntable = (std::is_same<T, float>::value && table.element_count() > 1) ? (int)table.element_count() - 1 : 0;
    const float table_scale = (float)(ntable / rcut);
#define PP_LAUNCH(M) pp_force_kernel<T, M><<<(unsigned int)nblocks, nthreads, 0, stream>>>( \
        positions.typed_data(), cells.typed_data(), cell_start.typed_data(), cell_count.typed_data(), \
        size, (int)nchain0, (int)nchain1, (int)nchain2, p, (int)skip_cell, table.typed_data(), ntable, table_scale, acc->typed_data())
    if (subdiv == 1) PP_LAUNCH(1);
    else if (subdiv == 2) PP_LAUNCH(2);
    else if (subdiv == 3) PP_LAUNCH(3);
    else PP_LAUNCH(4);
#undef PP_LAUNCH
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) return ffi::Error::Internal(std::string("pp_force: ") + cudaGetErrorString(error));
    return ffi::Error::Success();
}


#define PP_FORCE_BINDING(DTYPE) \
    ffi::Ffi::Bind() \
        .Ctx<ffi::PlatformStream<cudaStream_t>>() \
        .Arg<ffi::Buffer<DTYPE>>() \
        .Arg<ffi::Buffer<ffi::S32>>() \
        .Arg<ffi::Buffer<ffi::S32>>() \
        .Arg<ffi::Buffer<ffi::S32>>() \
        .Arg<ffi::Buffer<ffi::F32>>() \
        .Attr<int64_t>("nchain0") \
        .Attr<int64_t>("nchain1") \
        .Attr<int64_t>("nchain2") \
        .Attr<double>("boxsize0") \
        .Attr<double>("boxsize1") \
        .Attr<double>("boxsize2") \
        .Attr<double>("rsplit") \
        .Attr<double>("rcut") \
        .Attr<double>("softening") \
        .Attr<int64_t>("subdiv") \
        .Attr<int64_t>("skip_cell") \
        .Ret<ffi::Buffer<DTYPE>>()

XLA_FFI_DEFINE_HANDLER_SYMBOL(PPForceF32, pp_force_impl<ffi::F32>, PP_FORCE_BINDING(ffi::F32));
XLA_FFI_DEFINE_HANDLER_SYMBOL(PPForceF64, pp_force_impl<ffi::F64>, PP_FORCE_BINDING(ffi::F64));
