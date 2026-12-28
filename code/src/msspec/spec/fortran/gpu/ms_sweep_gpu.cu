// Mixed-precision CUDA implementation of the matrix-free distinct-bond-cached
// block-SOR sweep (MS_SWEEP_MF):
//   - FP32 (cuFloatComplex) cached Wigner-D, axial shell tables, and inner
//     rotate-translate-backrotate contractions (halves VRAM & bandwidth, uses
//     full-rate FP32 throughput on Ampere sm_86 RTX A500).
//   - ZERO atomicAdd: tiled reduction across ntiles blocks per (k, irhs) for
//     atom-by-atom SOR, and disjoint per-atom buffers for shell-batched SOR.
//   - FP64 (cuDoubleComplex) outer state X, RHS B, updates, and residual norms.
//   - Constant-memory (l, m) lookup tables (eliminates per-thread sqrtf),
//     register-hoisted target metadata & accumulator, 3-barrier inner loop.
//   - CUDA Graph capture of each full sweep pass + explicit h_sweep_order and
//     optional shell-grouped CSR batching (ngrp > 0).
//   - Zero host-device vector transfers inside the sweep loop; preserves STOP 96.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include <cuComplex.h>
#include <cuda_runtime.h>

namespace {

constexpr int kMaxConstQ = 1536; // l_max <= 38; matches 49152 B shared-mem cap

__constant__ int c_q_to_l[kMaxConstQ];
__constant__ int c_q_to_m[kMaxConstQ];

inline void check_cuda(cudaError_t err, const char* msg, bool& ok) {
    if (err != cudaSuccess) {
        std::printf("MSSPEC_SWEEP_GPU_MP CUDA error at %s: %s\n",
                    msg, cudaGetErrorString(err));
        ok = false;
    }
}

inline int read_env_int(const char* name, int def_val) {
    const char* s = std::getenv(name);
    if (!s || !*s) return def_val;
    char* endp = nullptr;
    long v = std::strtol(s, &endp, 10);
    if (endp == s) return def_val;
    return (int)v;
}

// Compute tiled off-diagonal contribution of source atoms j = tile..nat-1 (step ntiles)
// to target atom k in FP32 with ZERO atomics. Uses constant-memory (l, m) tables and
// only 3 __syncthreads() barriers per source atom j (sh_x is disjoint from sh_yr,
// and B1 prevents overwriting sh_x before all warps finish reading it).
__global__ void kernel_target_atom_tiled_fp32(
    int k, int nat, int ntiles, int lmaxmax, int qmax, int ldb,
    int npack, int mspan,
    const int* __restrict__ pack_off,
    const int* __restrict__ pair_bond,
    const int* __restrict__ bond_shell,
    const int* __restrict__ atom_type,
    const int* __restrict__ atom_base,
    const int* __restrict__ atom_q,
    const int* __restrict__ atom_lmax,
    const cuFloatComplex* __restrict__ dl,
    const cuFloatComplex* __restrict__ ax,
    const cuFloatComplex* __restrict__ tl_pack,
    const cuFloatComplex* __restrict__ d_xf,
    cuFloatComplex* __restrict__ d_ypart)
{
    extern __shared__ cuFloatComplex sh[];
    cuFloatComplex* sh_x  = sh;
    cuFloatComplex* sh_xr = sh + qmax;
    cuFloatComplex* sh_yr = sh + 2 * qmax;

    const int tile = blockIdx.x;
    const int irhs = blockIdx.y;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int qk = atom_q[k];
    const int ktyp = atom_type[k] - 1;
    const int lm1 = lmaxmax + 1;
    const int lm1_sq = lm1 * lm1;

    const cuFloatComplex* xf_col = d_xf + (size_t)irhs * ldb;
    const cuFloatComplex* tl_k = tl_pack + (size_t)ktyp * lm1;
    const int* pb_row = pair_bond + (size_t)k * nat;

    if (qk <= bdim) {
        // Fast path: 1 target element per thread, all target metadata & accumulators in registers.
        const bool active_k = (tid < qk);
        int lt = 0, mt = 0, koff = 0, nw_k = 0, bof_k = 0, abs_mt = 0;
        int ax_off_m = 0;
        cuFloatComplex tlk = make_cuFloatComplex(0.0f, 0.0f);
        if (active_k) {
            lt = c_q_to_l[tid];
            mt = c_q_to_m[tid];
            koff = lt * lt;
            nw_k = 2 * lt + 1;
            bof_k = pack_off[lt] + (mt + lt);
            abs_mt = (mt < 0) ? -mt : mt;
            ax_off_m = (mt + lmaxmax) * lm1_sq + lt * lm1;
            tlk = tl_k[lt];
        }
        float yt_r = 0.0f, yt_i = 0.0f;

        for (int j = tile; j < nat; j += ntiles) {
            if (j == k) continue;
            const int u1 = pb_row[j];
            if (u1 <= 0) continue;
            const int u = u1 - 1;
            const int s = bond_shell[u] - 1;
            const int jbase = atom_base[j];
            const int qj = atom_q[j];
            const int lms = atom_lmax[j];

            const cuFloatComplex* dl_b = dl + (size_t)u * npack;
            const cuFloatComplex* ax_s = ax + (size_t)s * mspan * lm1_sq;

            if (tid < qj) {
                sh_x[tid] = xf_col[jbase + tid];
            }
            __syncthreads(); // B0: sh_x ready

            // 1. Source rotation
            if (tid < qj) {
                const int ls = c_q_to_l[tid];
                const int ms = c_q_to_m[tid];
                const int joff = ls * ls;
                const int nw = 2 * ls + 1;
                const int base_idx = pack_off[ls] + (ms + ls) * nw;
                float sr = 0.0f, si = 0.0f;
                for (int i = 0; i < nw; ++i) {
                    const cuFloatComplex d = dl_b[base_idx + i];
                    const cuFloatComplex x = sh_x[joff + i];
                    sr = fmaf(d.x, x.x, fmaf(-d.y, x.y, sr));
                    si = fmaf(d.x, x.y, fmaf( d.y, x.x, si));
                }
                sh_xr[tid] = make_cuFloatComplex(sr, si);
            }
            __syncthreads(); // B1: sh_x consumed, sh_xr ready

            // 2. Axial translation (diagonal in m)
            if (active_k) {
                float sr = 0.0f, si = 0.0f;
                const cuFloatComplex* ax_m = ax_s + ax_off_m;
                for (int ls = abs_mt; ls <= lms; ++ls) {
                    const cuFloatComplex a = ax_m[ls];
                    const cuFloatComplex x = sh_xr[ls * ls + ls + mt];
                    sr = fmaf(a.x, x.x, fmaf(-a.y, x.y, sr));
                    si = fmaf(a.x, x.y, fmaf( a.y, x.x, si));
                }
                sh_yr[tid] = make_cuFloatComplex(
                    fmaf(tlk.x, sr, -tlk.y * si),
                    fmaf(tlk.x, si,  tlk.y * sr));
            }
            __syncthreads(); // B2: sh_yr ready

            // 3. Target back-rotation into register accumulator
            if (active_k) {
                float sr = 0.0f, si = 0.0f;
                for (int i = 0; i < nw_k; ++i) {
                    const cuFloatComplex d = dl_b[bof_k + i * nw_k];
                    const cuFloatComplex y = sh_yr[koff + i];
                    sr = fmaf(d.x, y.x, fmaf( d.y, y.y, sr));
                    si = fmaf(d.x, y.y, fmaf(-d.y, y.x, si));
                }
                yt_r += sr;
                yt_i += si;
            }
        }

        if (active_k) {
            cuFloatComplex* yp = d_ypart + ((size_t)irhs * ntiles + tile) * qmax;
            yp[tid] = make_cuFloatComplex(yt_r, yt_i);
        }
        return;
    }

    // General path for qk > bdim (e.g. high energy Cu 800 eV, qmax = 484).
    cuFloatComplex* sh_yt = sh + 3 * qmax;
    for (int q = tid; q < qk; q += bdim) {
        sh_yt[q] = make_cuFloatComplex(0.0f, 0.0f);
    }
    __syncthreads();

    for (int j = tile; j < nat; j += ntiles) {
        if (j == k) continue;
        const int u1 = pb_row[j];
        if (u1 <= 0) continue;
        const int u = u1 - 1;
        const int s = bond_shell[u] - 1;
        const int jbase = atom_base[j];
        const int qj = atom_q[j];
        const int lms = atom_lmax[j];

        const cuFloatComplex* dl_b = dl + (size_t)u * npack;
        const cuFloatComplex* ax_s = ax + (size_t)s * mspan * lm1_sq;

        for (int q = tid; q < qj; q += bdim) {
            sh_x[q] = xf_col[jbase + q];
        }
        __syncthreads();

        for (int q = tid; q < qj; q += bdim) {
            const int ls = c_q_to_l[q];
            const int ms = c_q_to_m[q];
            const int joff = ls * ls;
            const int nw = 2 * ls + 1;
            const int base_idx = pack_off[ls] + (ms + ls) * nw;
            float sr = 0.0f, si = 0.0f;
            for (int i = 0; i < nw; ++i) {
                const cuFloatComplex d = dl_b[base_idx + i];
                const cuFloatComplex x = sh_x[joff + i];
                sr = fmaf(d.x, x.x, fmaf(-d.y, x.y, sr));
                si = fmaf(d.x, x.y, fmaf( d.y, x.x, si));
            }
            sh_xr[q] = make_cuFloatComplex(sr, si);
        }
        __syncthreads();

        for (int q = tid; q < qk; q += bdim) {
            const int lt = c_q_to_l[q];
            const int mt = c_q_to_m[q];
            const cuFloatComplex tlk = tl_k[lt];
            const int abs_mt = (mt < 0) ? -mt : mt;
            float sr = 0.0f, si = 0.0f;
            const cuFloatComplex* ax_m =
                ax_s + (size_t)(mt + lmaxmax) * lm1_sq + (size_t)lt * lm1;
            for (int ls = abs_mt; ls <= lms; ++ls) {
                const cuFloatComplex a = ax_m[ls];
                const cuFloatComplex x = sh_xr[ls * ls + ls + mt];
                sr = fmaf(a.x, x.x, fmaf(-a.y, x.y, sr));
                si = fmaf(a.x, x.y, fmaf( a.y, x.x, si));
            }
            sh_yr[q] = make_cuFloatComplex(
                fmaf(tlk.x, sr, -tlk.y * si),
                fmaf(tlk.x, si,  tlk.y * sr));
        }
        __syncthreads();

        for (int q = tid; q < qk; q += bdim) {
            const int lt = c_q_to_l[q];
            const int mt = c_q_to_m[q];
            const int koff = lt * lt;
            const int nw = 2 * lt + 1;
            const int bof = pack_off[lt] + (mt + lt);
            float sr = 0.0f, si = 0.0f;
            for (int i = 0; i < nw; ++i) {
                const cuFloatComplex d = dl_b[bof + i * nw];
                const cuFloatComplex y = sh_yr[koff + i];
                sr = fmaf(d.x, y.x, fmaf( d.y, y.y, sr));
                si = fmaf(d.x, y.y, fmaf(-d.y, y.x, si));
            }
            sh_yt[q].x += sr;
            sh_yt[q].y += si;
        }
    }

    cuFloatComplex* yp = d_ypart + ((size_t)irhs * ntiles + tile) * qmax;
    for (int q = tid; q < qk; q += bdim) {
        yp[q] = sh_yt[q];
    }
}

// Sum ntiles partial FP32 results in FP64, add FP64 self term d_x[k], update
// d_x in FP64, store updated FP32 shadow d_xf[k], and record exact FP64 block
// residual ||B_k - Y_k||^2 in d_gs_rn (ZERO atomics).
__global__ void kernel_reduce_update_mp(
    int k, int kbase, int qk, int nat, int ldb, int qmax, int ntiles, double omega,
    const cuFloatComplex* __restrict__ d_ypart,
    const cuDoubleComplex* __restrict__ d_b,
    cuDoubleComplex* __restrict__ d_x,
    cuFloatComplex* __restrict__ d_xf,
    double* __restrict__ d_gs_rn)
{
    __shared__ double s_rsq[256];
    const int irhs = blockIdx.x;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const cuDoubleComplex* bcol = d_b + (size_t)irhs * ldb + kbase;
    cuDoubleComplex* xcol = d_x + (size_t)irhs * ldb + kbase;
    cuFloatComplex* xfcol = d_xf + (size_t)irhs * ldb + kbase;
    const cuFloatComplex* yp0 = d_ypart + (size_t)irhs * ntiles * qmax;

    double rsq = 0.0;
    for (int q = tid; q < qk; q += bdim) {
        const cuDoubleComplex xv = xcol[q];
        const cuDoubleComplex bv = bcol[q];
        double yr = xv.x;
        double yi = xv.y;
        for (int t = 0; t < ntiles; ++t) {
            const cuFloatComplex p = yp0[(size_t)t * qmax + q];
            yr += (double)p.x;
            yi += (double)p.y;
        }
        const double dr = bv.x - yr;
        const double di = bv.y - yi;
        rsq += dr * dr + di * di;
        const cuDoubleComplex nx = make_cuDoubleComplex(
            xv.x + omega * dr,
            xv.y + omega * di);
        xcol[q] = nx;
        xfcol[q] = make_cuFloatComplex((float)nx.x, (float)nx.y);
    }
    s_rsq[tid] = rsq;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) s_rsq[tid] += s_rsq[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        d_gs_rn[(size_t)irhs * nat + k] = s_rsq[0];
    }
}

// Sum per-atom FP64 GS residuals across all nat atoms (ZERO atomics).
__global__ void kernel_sum_gs_res(
    int nat,
    const double* __restrict__ d_gs_rn,
    double* __restrict__ d_rn)
{
    __shared__ double s_rn[256];
    const int irhs = blockIdx.x;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const double* row = d_gs_rn + (size_t)irhs * nat;
    double acc = 0.0;
    for (int k = tid; k < nat; k += bdim) acc += row[k];
    s_rn[tid] = acc;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) s_rn[tid] += s_rn[tid + s];
        __syncthreads();
    }
    if (tid == 0) d_rn[irhs] = s_rn[0];
}

// Compute FP64 ||B||^2 once per RHS at solve start.
__global__ void kernel_b_norms(
    int n, int ldb,
    const cuDoubleComplex* __restrict__ d_b,
    double* __restrict__ d_bn)
{
    __shared__ double s_bn[256];
    const int irhs = blockIdx.x;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const cuDoubleComplex* bcol = d_b + (size_t)irhs * ldb;
    double bn = 0.0;
    for (int i = tid; i < n; i += bdim) {
        bn += bcol[i].x * bcol[i].x + bcol[i].y * bcol[i].y;
    }
    s_bn[tid] = bn;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) s_bn[tid] += s_bn[tid + s];
        __syncthreads();
    }
    if (tid == 0) d_bn[irhs] = s_bn[0];
}

// Shell-batched off-diagonal FP32 action for group [p0, p1) of d_order.
// Each block (idx, irhs) owns one target atom k in the shell (ZERO atomics).
__global__ void kernel_shell_group_fp32(
    int p0, int nat, int lmaxmax, int qmax, int ldb,
    int npack, int mspan,
    const int* __restrict__ d_order,
    const int* __restrict__ pack_off,
    const int* __restrict__ pair_bond,
    const int* __restrict__ bond_shell,
    const int* __restrict__ atom_type,
    const int* __restrict__ atom_base,
    const int* __restrict__ atom_q,
    const int* __restrict__ atom_lmax,
    const cuFloatComplex* __restrict__ dl,
    const cuFloatComplex* __restrict__ ax,
    const cuFloatComplex* __restrict__ tl_pack,
    const cuFloatComplex* __restrict__ d_xf,
    cuFloatComplex* __restrict__ d_ybuf)
{
    extern __shared__ cuFloatComplex sh[];
    cuFloatComplex* sh_x  = sh;
    cuFloatComplex* sh_xr = sh + qmax;
    cuFloatComplex* sh_yr = sh + 2 * qmax;
    cuFloatComplex* sh_yt = sh + 3 * qmax;

    const int k = d_order[p0 + blockIdx.x];
    const int irhs = blockIdx.y;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int kbase = atom_base[k];
    const int qk = atom_q[k];
    const int ktyp = atom_type[k] - 1;
    const int lm1 = lmaxmax + 1;
    const int lm1_sq = lm1 * lm1;

    const cuFloatComplex* xf_col = d_xf + (size_t)irhs * ldb;
    const cuFloatComplex* tl_k = tl_pack + (size_t)ktyp * lm1;
    const int* pb_row = pair_bond + (size_t)k * nat;

    if (qk <= bdim) {
        const bool active_k = (tid < qk);
        int lt = 0, mt = 0, koff = 0, nw_k = 0, bof_k = 0, abs_mt = 0;
        int ax_off_m = 0;
        cuFloatComplex tlk = make_cuFloatComplex(0.0f, 0.0f);
        if (active_k) {
            lt = c_q_to_l[tid];
            mt = c_q_to_m[tid];
            koff = lt * lt;
            nw_k = 2 * lt + 1;
            bof_k = pack_off[lt] + (mt + lt);
            abs_mt = (mt < 0) ? -mt : mt;
            ax_off_m = (mt + lmaxmax) * lm1_sq + lt * lm1;
            tlk = tl_k[lt];
        }
        float yt_r = 0.0f, yt_i = 0.0f;

        for (int j = 0; j < nat; ++j) {
            if (j == k) continue;
            const int u1 = pb_row[j];
            if (u1 <= 0) continue;
            const int u = u1 - 1;
            const int s = bond_shell[u] - 1;
            const int jbase = atom_base[j];
            const int qj = atom_q[j];
            const int lms = atom_lmax[j];
            const cuFloatComplex* dl_b = dl + (size_t)u * npack;
            const cuFloatComplex* ax_s = ax + (size_t)s * mspan * lm1_sq;

            if (tid < qj) sh_x[tid] = xf_col[jbase + tid];
            __syncthreads();

            if (tid < qj) {
                const int ls = c_q_to_l[tid];
                const int ms = c_q_to_m[tid];
                const int joff = ls * ls;
                const int nw = 2 * ls + 1;
                const int base_idx = pack_off[ls] + (ms + ls) * nw;
                float sr = 0.0f, si = 0.0f;
                for (int i = 0; i < nw; ++i) {
                    const cuFloatComplex d = dl_b[base_idx + i];
                    const cuFloatComplex x = sh_x[joff + i];
                    sr = fmaf(d.x, x.x, fmaf(-d.y, x.y, sr));
                    si = fmaf(d.x, x.y, fmaf( d.y, x.x, si));
                }
                sh_xr[tid] = make_cuFloatComplex(sr, si);
            }
            __syncthreads();

            if (active_k) {
                float sr = 0.0f, si = 0.0f;
                const cuFloatComplex* ax_m = ax_s + ax_off_m;
                for (int ls = abs_mt; ls <= lms; ++ls) {
                    const cuFloatComplex a = ax_m[ls];
                    const cuFloatComplex x = sh_xr[ls * ls + ls + mt];
                    sr = fmaf(a.x, x.x, fmaf(-a.y, x.y, sr));
                    si = fmaf(a.x, x.y, fmaf( a.y, x.x, si));
                }
                sh_yr[tid] = make_cuFloatComplex(
                    fmaf(tlk.x, sr, -tlk.y * si),
                    fmaf(tlk.x, si,  tlk.y * sr));
            }
            __syncthreads();

            if (active_k) {
                float sr = 0.0f, si = 0.0f;
                for (int i = 0; i < nw_k; ++i) {
                    const cuFloatComplex d = dl_b[bof_k + i * nw_k];
                    const cuFloatComplex y = sh_yr[koff + i];
                    sr = fmaf(d.x, y.x, fmaf( d.y, y.y, sr));
                    si = fmaf(d.x, y.y, fmaf(-d.y, y.x, si));
                }
                yt_r += sr;
                yt_i += si;
            }
        }
        if (active_k) {
            d_ybuf[(size_t)irhs * ldb + kbase + tid] = make_cuFloatComplex(yt_r, yt_i);
        }
        return;
    }

    for (int q = tid; q < qk; q += bdim) sh_yt[q] = make_cuFloatComplex(0.0f, 0.0f);
    __syncthreads();
    for (int j = 0; j < nat; ++j) {
        if (j == k) continue;
        const int u1 = pb_row[j];
        if (u1 <= 0) continue;
        const int u = u1 - 1;
        const int s = bond_shell[u] - 1;
        const int jbase = atom_base[j];
        const int qj = atom_q[j];
        const int lms = atom_lmax[j];
        const cuFloatComplex* dl_b = dl + (size_t)u * npack;
        const cuFloatComplex* ax_s = ax + (size_t)s * mspan * lm1_sq;
        for (int q = tid; q < qj; q += bdim) sh_x[q] = xf_col[jbase + q];
        __syncthreads();
        for (int q = tid; q < qj; q += bdim) {
            const int ls = c_q_to_l[q];
            const int ms = c_q_to_m[q];
            const int joff = ls * ls;
            const int nw = 2 * ls + 1;
            const int base_idx = pack_off[ls] + (ms + ls) * nw;
            float sr = 0.0f, si = 0.0f;
            for (int i = 0; i < nw; ++i) {
                const cuFloatComplex d = dl_b[base_idx + i];
                const cuFloatComplex x = sh_x[joff + i];
                sr = fmaf(d.x, x.x, fmaf(-d.y, x.y, sr));
                si = fmaf(d.x, x.y, fmaf( d.y, x.x, si));
            }
            sh_xr[q] = make_cuFloatComplex(sr, si);
        }
        __syncthreads();
        for (int q = tid; q < qk; q += bdim) {
            const int lt = c_q_to_l[q];
            const int mt = c_q_to_m[q];
            const cuFloatComplex tlk = tl_k[lt];
            const int abs_mt = (mt < 0) ? -mt : mt;
            float sr = 0.0f, si = 0.0f;
            const cuFloatComplex* ax_m =
                ax_s + (size_t)(mt + lmaxmax) * lm1_sq + (size_t)lt * lm1;
            for (int ls = abs_mt; ls <= lms; ++ls) {
                const cuFloatComplex a = ax_m[ls];
                const cuFloatComplex x = sh_xr[ls * ls + ls + mt];
                sr = fmaf(a.x, x.x, fmaf(-a.y, x.y, sr));
                si = fmaf(a.x, x.y, fmaf( a.y, x.x, si));
            }
            sh_yr[q] = make_cuFloatComplex(
                fmaf(tlk.x, sr, -tlk.y * si),
                fmaf(tlk.x, si,  tlk.y * sr));
        }
        __syncthreads();
        for (int q = tid; q < qk; q += bdim) {
            const int lt = c_q_to_l[q];
            const int mt = c_q_to_m[q];
            const int koff = lt * lt;
            const int nw = 2 * lt + 1;
            const int bof = pack_off[lt] + (mt + lt);
            float sr = 0.0f, si = 0.0f;
            for (int i = 0; i < nw; ++i) {
                const cuFloatComplex d = dl_b[bof + i * nw];
                const cuFloatComplex y = sh_yr[koff + i];
                sr = fmaf(d.x, y.x, fmaf( d.y, y.y, sr));
                si = fmaf(d.x, y.y, fmaf(-d.y, y.x, si));
            }
            sh_yt[q].x += sr;
            sh_yt[q].y += si;
        }
    }
    cuFloatComplex* ycol = d_ybuf + (size_t)irhs * ldb + kbase;
    for (int q = tid; q < qk; q += bdim) ycol[q] = sh_yt[q];
}

// Race-free FP64 commit for a shell group [p0, p1) after kernel_shell_group_fp32.
__global__ void kernel_shell_commit_mp(
    int p0, int nat, int ldb, double omega,
    const int* __restrict__ d_order,
    const int* __restrict__ atom_base,
    const int* __restrict__ atom_q,
    const cuFloatComplex* __restrict__ d_ybuf,
    const cuDoubleComplex* __restrict__ d_b,
    cuDoubleComplex* __restrict__ d_x,
    cuFloatComplex* __restrict__ d_xf,
    double* __restrict__ d_gs_rn)
{
    __shared__ double s_rsq[256];
    const int k = d_order[p0 + blockIdx.x];
    const int irhs = blockIdx.y;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int kbase = atom_base[k];
    const int qk = atom_q[k];
    const size_t off = (size_t)irhs * ldb + kbase;
    const cuFloatComplex* ycol = d_ybuf + off;
    const cuDoubleComplex* bcol = d_b + off;
    cuDoubleComplex* xcol = d_x + off;
    cuFloatComplex* xfcol = d_xf + off;

    double rsq = 0.0;
    for (int q = tid; q < qk; q += bdim) {
        const cuDoubleComplex xv = xcol[q];
        const cuDoubleComplex bv = bcol[q];
        const cuFloatComplex p = ycol[q];
        const double dr = bv.x - (xv.x + (double)p.x);
        const double di = bv.y - (xv.y + (double)p.y);
        rsq += dr * dr + di * di;
        const cuDoubleComplex nx = make_cuDoubleComplex(
            xv.x + omega * dr,
            xv.y + omega * di);
        xcol[q] = nx;
        xfcol[q] = make_cuFloatComplex((float)nx.x, (float)nx.y);
    }
    s_rsq[tid] = rsq;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) s_rsq[tid] += s_rsq[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        d_gs_rn[(size_t)irhs * nat + k] = s_rsq[0];
    }
}

// Full matrix-vector action Y = (I - K) X using FP32 off-diagonal contractions
// and FP64 self term + output storage (ZERO atomics).
__global__ void kernel_full_action_mp(
    int nat, int lmaxmax, int qmax, int ldb,
    int npack, int mspan,
    const int* __restrict__ pack_off,
    const int* __restrict__ pair_bond,
    const int* __restrict__ bond_shell,
    const int* __restrict__ atom_type,
    const int* __restrict__ atom_base,
    const int* __restrict__ atom_q,
    const int* __restrict__ atom_lmax,
    const cuFloatComplex* __restrict__ dl,
    const cuFloatComplex* __restrict__ ax,
    const cuFloatComplex* __restrict__ tl_pack,
    const cuDoubleComplex* __restrict__ d_x,
    const cuFloatComplex* __restrict__ d_xf,
    cuDoubleComplex* __restrict__ d_y)
{
    extern __shared__ cuFloatComplex sh[];
    cuFloatComplex* sh_x  = sh;
    cuFloatComplex* sh_xr = sh + qmax;
    cuFloatComplex* sh_yr = sh + 2 * qmax;
    cuFloatComplex* sh_yt = sh + 3 * qmax;

    const int k = blockIdx.x;
    const int irhs = blockIdx.y;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const int kbase = atom_base[k];
    const int qk = atom_q[k];
    const int ktyp = atom_type[k] - 1;
    const int lm1 = lmaxmax + 1;
    const int lm1_sq = lm1 * lm1;

    const cuFloatComplex* xf_col = d_xf + (size_t)irhs * ldb;
    const cuDoubleComplex* xcol = d_x + (size_t)irhs * ldb;
    const cuFloatComplex* tl_k = tl_pack + (size_t)ktyp * lm1;
    const int* pb_row = pair_bond + (size_t)k * nat;

    if (qk <= bdim) {
        const bool active_k = (tid < qk);
        int lt = 0, mt = 0, koff = 0, nw_k = 0, bof_k = 0, abs_mt = 0;
        int ax_off_m = 0;
        cuFloatComplex tlk = make_cuFloatComplex(0.0f, 0.0f);
        if (active_k) {
            lt = c_q_to_l[tid];
            mt = c_q_to_m[tid];
            koff = lt * lt;
            nw_k = 2 * lt + 1;
            bof_k = pack_off[lt] + (mt + lt);
            abs_mt = (mt < 0) ? -mt : mt;
            ax_off_m = (mt + lmaxmax) * lm1_sq + lt * lm1;
            tlk = tl_k[lt];
        }
        float yt_r = 0.0f, yt_i = 0.0f;

        for (int j = 0; j < nat; ++j) {
            if (j == k) continue;
            const int u1 = pb_row[j];
            if (u1 <= 0) continue;
            const int u = u1 - 1;
            const int s = bond_shell[u] - 1;
            const int jbase = atom_base[j];
            const int qj = atom_q[j];
            const int lms = atom_lmax[j];
            const cuFloatComplex* dl_b = dl + (size_t)u * npack;
            const cuFloatComplex* ax_s = ax + (size_t)s * mspan * lm1_sq;

            if (tid < qj) sh_x[tid] = xf_col[jbase + tid];
            __syncthreads();

            if (tid < qj) {
                const int ls = c_q_to_l[tid];
                const int ms = c_q_to_m[tid];
                const int joff = ls * ls;
                const int nw = 2 * ls + 1;
                const int base_idx = pack_off[ls] + (ms + ls) * nw;
                float sr = 0.0f, si = 0.0f;
                for (int i = 0; i < nw; ++i) {
                    const cuFloatComplex d = dl_b[base_idx + i];
                    const cuFloatComplex x = sh_x[joff + i];
                    sr = fmaf(d.x, x.x, fmaf(-d.y, x.y, sr));
                    si = fmaf(d.x, x.y, fmaf( d.y, x.x, si));
                }
                sh_xr[tid] = make_cuFloatComplex(sr, si);
            }
            __syncthreads();

            if (active_k) {
                float sr = 0.0f, si = 0.0f;
                const cuFloatComplex* ax_m = ax_s + ax_off_m;
                for (int ls = abs_mt; ls <= lms; ++ls) {
                    const cuFloatComplex a = ax_m[ls];
                    const cuFloatComplex x = sh_xr[ls * ls + ls + mt];
                    sr = fmaf(a.x, x.x, fmaf(-a.y, x.y, sr));
                    si = fmaf(a.x, x.y, fmaf( a.y, x.x, si));
                }
                sh_yr[tid] = make_cuFloatComplex(
                    fmaf(tlk.x, sr, -tlk.y * si),
                    fmaf(tlk.x, si,  tlk.y * sr));
            }
            __syncthreads();

            if (active_k) {
                float sr = 0.0f, si = 0.0f;
                for (int i = 0; i < nw_k; ++i) {
                    const cuFloatComplex d = dl_b[bof_k + i * nw_k];
                    const cuFloatComplex y = sh_yr[koff + i];
                    sr = fmaf(d.x, y.x, fmaf( d.y, y.y, sr));
                    si = fmaf(d.x, y.y, fmaf(-d.y, y.x, si));
                }
                yt_r += sr;
                yt_i += si;
            }
        }
        if (active_k) {
            d_y[(size_t)irhs * ldb + kbase + tid] = make_cuDoubleComplex(
                xcol[kbase + tid].x + (double)yt_r,
                xcol[kbase + tid].y + (double)yt_i);
        }
        return;
    }

    for (int q = tid; q < qk; q += bdim) {
        sh_yt[q] = make_cuFloatComplex(0.0f, 0.0f);
    }
    __syncthreads();

    for (int j = 0; j < nat; ++j) {
        if (j == k) continue;
        const int u1 = pb_row[j];
        if (u1 <= 0) continue;
        const int u = u1 - 1;
        const int s = bond_shell[u] - 1;
        const int jbase = atom_base[j];
        const int qj = atom_q[j];
        const int lms = atom_lmax[j];
        const cuFloatComplex* dl_b = dl + (size_t)u * npack;
        const cuFloatComplex* ax_s = ax + (size_t)s * mspan * lm1_sq;

        for (int q = tid; q < qj; q += bdim) sh_x[q] = xf_col[jbase + q];
        __syncthreads();
        for (int q = tid; q < qj; q += bdim) {
            const int ls = c_q_to_l[q];
            const int ms = c_q_to_m[q];
            const int joff = ls * ls;
            const int nw = 2 * ls + 1;
            const int base_idx = pack_off[ls] + (ms + ls) * nw;
            float sr = 0.0f, si = 0.0f;
            for (int i = 0; i < nw; ++i) {
                const cuFloatComplex d = dl_b[base_idx + i];
                const cuFloatComplex x = sh_x[joff + i];
                sr = fmaf(d.x, x.x, fmaf(-d.y, x.y, sr));
                si = fmaf(d.x, x.y, fmaf( d.y, x.x, si));
            }
            sh_xr[q] = make_cuFloatComplex(sr, si);
        }
        __syncthreads();
        for (int q = tid; q < qk; q += bdim) {
            const int lt = c_q_to_l[q];
            const int mt = c_q_to_m[q];
            const cuFloatComplex tlk = tl_k[lt];
            const int abs_mt = (mt < 0) ? -mt : mt;
            float sr = 0.0f, si = 0.0f;
            const cuFloatComplex* ax_m =
                ax_s + (size_t)(mt + lmaxmax) * lm1_sq + (size_t)lt * lm1;
            for (int ls = abs_mt; ls <= lms; ++ls) {
                const cuFloatComplex a = ax_m[ls];
                const cuFloatComplex x = sh_xr[ls * ls + ls + mt];
                sr = fmaf(a.x, x.x, fmaf(-a.y, x.y, sr));
                si = fmaf(a.x, x.y, fmaf( a.y, x.x, si));
            }
            sh_yr[q] = make_cuFloatComplex(
                fmaf(tlk.x, sr, -tlk.y * si),
                fmaf(tlk.x, si,  tlk.y * sr));
        }
        __syncthreads();
        for (int q = tid; q < qk; q += bdim) {
            const int lt = c_q_to_l[q];
            const int mt = c_q_to_m[q];
            const int koff = lt * lt;
            const int nw = 2 * lt + 1;
            const int bof = pack_off[lt] + (mt + lt);
            float sr = 0.0f, si = 0.0f;
            for (int i = 0; i < nw; ++i) {
                const cuFloatComplex d = dl_b[bof + i * nw];
                const cuFloatComplex y = sh_yr[koff + i];
                sr = fmaf(d.x, y.x, fmaf( d.y, y.y, sr));
                si = fmaf(d.x, y.y, fmaf(-d.y, y.x, si));
            }
            sh_yt[q].x += sr;
            sh_yt[q].y += si;
        }
    }

    cuDoubleComplex* ycol = d_y + (size_t)irhs * ldb + kbase;
    for (int q = tid; q < qk; q += bdim) {
        ycol[q] = make_cuDoubleComplex(
            xcol[kbase + q].x + (double)sh_yt[q].x,
            xcol[kbase + q].y + (double)sh_yt[q].y);
    }
}

// Exact FP64 per-RHS residual norms ||B - Y||^2 and ||B||^2.
__global__ void kernel_residual_norms(
    int n, int ldb,
    const cuDoubleComplex* __restrict__ d_b,
    const cuDoubleComplex* __restrict__ d_y,
    double* __restrict__ d_rn,
    double* __restrict__ d_bn)
{
    __shared__ double s_rn[256];
    __shared__ double s_bn[256];
    const int irhs = blockIdx.x;
    const int tid = threadIdx.x;
    const int bdim = blockDim.x;
    const cuDoubleComplex* bcol = d_b + (size_t)irhs * ldb;
    const cuDoubleComplex* ycol = d_y + (size_t)irhs * ldb;
    double rn = 0.0, bn = 0.0;
    for (int i = tid; i < n; i += bdim) {
        const double dr = bcol[i].x - ycol[i].x;
        const double di = bcol[i].y - ycol[i].y;
        rn += dr * dr + di * di;
        bn += bcol[i].x * bcol[i].x + bcol[i].y * bcol[i].y;
    }
    s_rn[tid] = rn;
    s_bn[tid] = bn;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_rn[tid] += s_rn[tid + s];
            s_bn[tid] += s_bn[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_rn[irhs] = s_rn[0];
        d_bn[irhs] = s_bn[0];
    }
}

} // namespace

extern "C" {

int ms_sweep_gpu_is_built() {
    return 1;
}

int ms_sweep_gpu_solve(
    int je, int n, int nrhs, int ldb, int nat, int nprot,
    int lmaxmax, int qmax, int nbond, int nshell, int npack,
    int order_min, int maxorder, int converge, int verbose,
    double rtol, double omega,
    const int* h_pack_off,
    const int* h_pair_bond,
    const int* h_bond_shell,
    const int* h_atom_type,
    const int* h_atom_base,
    const int* h_atom_q,
    const int* h_atom_lmax,
    const cuDoubleComplex* h_dl,
    const cuDoubleComplex* h_ax,
    const cuDoubleComplex* h_tl_pack,
    cuDoubleComplex* h_b,
    int* out_orders,
    double* out_res,
    int* out_conv,
    int* out_info,
    const int* h_sweep_order,
    int ngrp,
    const int* h_grp_ptr)
{
    *out_orders = 0;
    *out_res = 0.0;
    *out_conv = 0;
    *out_info = 0;

    if (qmax > kMaxConstQ) {
        std::printf("MSSPEC_SWEEP_GPU_MP SKIP: qmax=%d > kMaxConstQ=%d\n",
                    qmax, kMaxConstQ);
        return -1;
    }

    const int lm1 = lmaxmax + 1;
    const int mspan = 2 * lmaxmax + 1;
    const int bdim = (qmax <= 64) ? 64 : ((qmax <= 128) ? 128 : 256);
    const bool use_reg_path = (qmax <= bdim);
    const size_t sh_fp32 = (size_t)(use_reg_path ? 3 : 4) * qmax * sizeof(cuFloatComplex);
    if (sh_fp32 > 49152) {
        std::printf("MSSPEC_SWEEP_GPU_MP SKIP: shared mem %zu > 49152 B (qmax=%d)\n",
                    sh_fp32, qmax);
        return -1;
    }

    const int tiles_env = read_env_int("MSSPEC_SWEEP_GPU_TILES", 0);
    int ntiles = (tiles_env > 0) ? tiles_env
               : ((nat >= 128) ? 16 : ((nat >= 32) ? 8 : 4));
    if (ntiles > nat) ntiles = nat;
    const int use_graph = (read_env_int("MSSPEC_SWEEP_GPU_GRAPH", 1) != 0) ? 1 : 0;
    const int fast_check = (read_env_int("MSSPEC_SWEEP_GPU_FAST_CHECK", 1) != 0) ? 1 : 0;
    const int do_profile = (read_env_int("MSSPEC_SWEEP_GPU_PROFILE", 0) != 0) ? 1 : 0;
    const bool use_shells = (ngrp > 0 && h_grp_ptr != nullptr);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        return -1;
    }

    // Build validated 0-based sweep order (defaults to identity).
    std::vector<int> ord_vec(nat);
    if (h_sweep_order != nullptr) {
        for (int i = 0; i < nat; ++i) ord_vec[i] = h_sweep_order[i];
    } else {
        for (int i = 0; i < nat; ++i) ord_vec[i] = i;
    }

    const size_t n_dl = (size_t)npack * nbond;
    const size_t n_ax = (size_t)lm1 * lm1 * mspan * nshell;
    const size_t n_tl = (size_t)lm1 * nprot;

    const size_t sz_dl    = n_dl * sizeof(cuFloatComplex);
    const size_t sz_ax    = n_ax * sizeof(cuFloatComplex);
    const size_t sz_tl    = n_tl * sizeof(cuFloatComplex);
    const size_t sz_vec64 = (size_t)ldb * nrhs * sizeof(cuDoubleComplex);
    const size_t sz_vec32 = (size_t)ldb * nrhs * sizeof(cuFloatComplex);
    const size_t sz_ypart = use_shells ? sz_vec32
                          : (size_t)nrhs * ntiles * qmax * sizeof(cuFloatComplex);
    const size_t sz_pb    = (size_t)nat * nat * sizeof(int);
    const size_t sz_bs    = (size_t)nbond * sizeof(int);
    const size_t sz_po    = (size_t)lm1 * sizeof(int);
    const size_t sz_at    = (size_t)nat * sizeof(int);
    const size_t sz_norm  = (size_t)nrhs * sizeof(double);
    const size_t sz_gsrn  = (size_t)nrhs * nat * sizeof(double);
    const size_t total_b  = sz_dl + sz_ax + sz_tl + 3 * sz_vec64 + sz_vec32 +
                            sz_ypart + sz_pb + sz_bs + sz_po + 5 * sz_at + 2 * sz_norm + sz_gsrn;

    size_t free_b = 0, tot_b = 0;
    if (cudaMemGetInfo(&free_b, &tot_b) != cudaSuccess ||
        total_b + 64ULL * 1048576ULL > free_b) {
        std::printf("MSSPEC_SWEEP_GPU_MP SKIP: need %.1f MiB, free %.1f MiB\n",
                    total_b / 1048576.0, free_b / 1048576.0);
        return -1;
    }

    auto t0 = std::chrono::steady_clock::now();

    // Precompute constant (l, m) lookup tables once per solve.
    std::vector<int> h_ql(qmax), h_qm(qmax);
    for (int l = 0; l <= lmaxmax; ++l) {
        for (int m = -l; m <= l; ++m) {
            const int q = l * l + l + m;
            if (q < qmax) {
                h_ql[q] = l;
                h_qm[q] = m;
            }
        }
    }

    // Downcast cached tables to FP32 once before H2D upload (halves VRAM & bandwidth).
    std::vector<cuFloatComplex> h_dl_f(n_dl), h_ax_f(n_ax), h_tl_f(n_tl);
    for (size_t i = 0; i < n_dl; ++i)
        h_dl_f[i] = make_cuFloatComplex((float)h_dl[i].x, (float)h_dl[i].y);
    for (size_t i = 0; i < n_ax; ++i)
        h_ax_f[i] = make_cuFloatComplex((float)h_ax[i].x, (float)h_ax[i].y);
    for (size_t i = 0; i < n_tl; ++i)
        h_tl_f[i] = make_cuFloatComplex((float)h_tl_pack[i].x, (float)h_tl_pack[i].y);

    bool ok = true;
    int *d_po = nullptr, *d_pb = nullptr, *d_bs = nullptr, *d_ord = nullptr;
    int *d_at = nullptr, *d_ab = nullptr, *d_aq = nullptr, *d_al = nullptr;
    cuFloatComplex *d_dl = nullptr, *d_ax = nullptr, *d_tl = nullptr;
    cuFloatComplex *d_xf = nullptr, *d_ypart = nullptr;
    cuDoubleComplex *d_x = nullptr, *d_y = nullptr, *d_b = nullptr;
    double *d_rn = nullptr, *d_bn = nullptr, *d_gs_rn = nullptr;
    cudaStream_t stream = nullptr;
    cudaGraph_t sweep_graph = nullptr;
    cudaGraphExec_t sweep_exec = nullptr;

    check_cuda(cudaStreamCreate(&stream), "create stream", ok);
    check_cuda(cudaMalloc(&d_po, sz_po), "malloc po", ok);
    check_cuda(cudaMalloc(&d_pb, sz_pb), "malloc pb", ok);
    check_cuda(cudaMalloc(&d_bs, sz_bs), "malloc bs", ok);
    check_cuda(cudaMalloc(&d_ord, sz_at), "malloc ord", ok);
    check_cuda(cudaMalloc(&d_at, sz_at), "malloc at", ok);
    check_cuda(cudaMalloc(&d_ab, sz_at), "malloc ab", ok);
    check_cuda(cudaMalloc(&d_aq, sz_at), "malloc aq", ok);
    check_cuda(cudaMalloc(&d_al, sz_at), "malloc al", ok);
    check_cuda(cudaMalloc(&d_dl, sz_dl), "malloc dl", ok);
    check_cuda(cudaMalloc(&d_ax, sz_ax), "malloc ax", ok);
    check_cuda(cudaMalloc(&d_tl, sz_tl), "malloc tl", ok);
    check_cuda(cudaMalloc(&d_xf, sz_vec32), "malloc xf", ok);
    check_cuda(cudaMalloc(&d_ypart, sz_ypart), "malloc ypart", ok);
    check_cuda(cudaMalloc(&d_x, sz_vec64), "malloc x", ok);
    check_cuda(cudaMalloc(&d_y, sz_vec64), "malloc y", ok);
    check_cuda(cudaMalloc(&d_b, sz_vec64), "malloc b", ok);
    check_cuda(cudaMalloc(&d_rn, sz_norm), "malloc rn", ok);
    check_cuda(cudaMalloc(&d_bn, sz_norm), "malloc bn", ok);
    check_cuda(cudaMalloc(&d_gs_rn, sz_gsrn), "malloc gsrn", ok);

    double t_h2d_ms = 0.0, t_graph_ms = 0.0, t_sweep_ms = 0.0, t_res_ms = 0.0;
    auto t_h2d_0 = std::chrono::steady_clock::now();
    if (ok) {
        check_cuda(cudaMemcpyToSymbol(c_q_to_l, h_ql.data(), qmax * sizeof(int)), "sym ql", ok);
        check_cuda(cudaMemcpyToSymbol(c_q_to_m, h_qm.data(), qmax * sizeof(int)), "sym qm", ok);
        check_cuda(cudaMemcpyAsync(d_po, h_pack_off, sz_po, cudaMemcpyHostToDevice, stream), "H2D po", ok);
        check_cuda(cudaMemcpyAsync(d_pb, h_pair_bond, sz_pb, cudaMemcpyHostToDevice, stream), "H2D pb", ok);
        check_cuda(cudaMemcpyAsync(d_bs, h_bond_shell, sz_bs, cudaMemcpyHostToDevice, stream), "H2D bs", ok);
        check_cuda(cudaMemcpyAsync(d_ord, ord_vec.data(), sz_at, cudaMemcpyHostToDevice, stream), "H2D ord", ok);
        check_cuda(cudaMemcpyAsync(d_at, h_atom_type, sz_at, cudaMemcpyHostToDevice, stream), "H2D at", ok);
        check_cuda(cudaMemcpyAsync(d_ab, h_atom_base, sz_at, cudaMemcpyHostToDevice, stream), "H2D ab", ok);
        check_cuda(cudaMemcpyAsync(d_aq, h_atom_q, sz_at, cudaMemcpyHostToDevice, stream), "H2D aq", ok);
        check_cuda(cudaMemcpyAsync(d_al, h_atom_lmax, sz_at, cudaMemcpyHostToDevice, stream), "H2D al", ok);
        check_cuda(cudaMemcpyAsync(d_dl, h_dl_f.data(), sz_dl, cudaMemcpyHostToDevice, stream), "H2D dl", ok);
        check_cuda(cudaMemcpyAsync(d_ax, h_ax_f.data(), sz_ax, cudaMemcpyHostToDevice, stream), "H2D ax", ok);
        check_cuda(cudaMemcpyAsync(d_tl, h_tl_f.data(), sz_tl, cudaMemcpyHostToDevice, stream), "H2D tl", ok);
        check_cuda(cudaMemcpyAsync(d_b, h_b, sz_vec64, cudaMemcpyHostToDevice, stream), "H2D b", ok);
        check_cuda(cudaMemsetAsync(d_x, 0, sz_vec64, stream), "memset x", ok);
        check_cuda(cudaMemsetAsync(d_xf, 0, sz_vec32, stream), "memset xf", ok);
        check_cuda(cudaMemsetAsync(d_y, 0, sz_vec64, stream), "memset y", ok);
        check_cuda(cudaMemsetAsync(d_gs_rn, 0, sz_gsrn, stream), "memset gsrn", ok);
        kernel_b_norms<<<nrhs, 256, 0, stream>>>(n, ldb, d_b, d_bn);
        check_cuda(cudaStreamSynchronize(stream), "sync H2D", ok);
    }
    t_h2d_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t_h2d_0).count();

    if (ok) {
        const dim3 grid_tile(ntiles, nrhs);
        const dim3 grid_upd(nrhs);
        const dim3 grid_full(nat, nrhs);
        const int sw_nit = (converge == 1) ? ((maxorder > order_min) ? maxorder : order_min) : order_min;

        auto emit_sweep = [&]() {
            if (use_shells) {
                for (int g = 0; g < ngrp; ++g) {
                    const int p0 = h_grp_ptr[g];
                    const int cnt = h_grp_ptr[g + 1] - p0;
                    if (cnt <= 0) continue;
                    const dim3 g_sh(cnt, nrhs);
                    kernel_shell_group_fp32<<<g_sh, bdim, sh_fp32, stream>>>(
                        p0, nat, lmaxmax, qmax, ldb, npack, mspan,
                        d_ord, d_po, d_pb, d_bs, d_at, d_ab, d_aq, d_al,
                        d_dl, d_ax, d_tl, d_xf, d_ypart);
                    kernel_shell_commit_mp<<<g_sh, bdim, 0, stream>>>(
                        p0, nat, ldb, omega, d_ord, d_ab, d_aq,
                        d_ypart, d_b, d_x, d_xf, d_gs_rn);
                }
            } else {
                for (int idx = 0; idx < nat; ++idx) {
                    const int k = ord_vec[idx];
                    kernel_target_atom_tiled_fp32<<<grid_tile, bdim, sh_fp32, stream>>>(
                        k, nat, ntiles, lmaxmax, qmax, ldb, npack, mspan,
                        d_po, d_pb, d_bs, d_at, d_ab, d_aq, d_al,
                        d_dl, d_ax, d_tl, d_xf, d_ypart);
                    kernel_reduce_update_mp<<<grid_upd, bdim, 0, stream>>>(
                        k, h_atom_base[k], h_atom_q[k], nat, ldb, qmax, ntiles, omega,
                        d_ypart, d_b, d_x, d_xf, d_gs_rn);
                }
            }
        };

        bool graph_ready = false;
        if (use_graph) {
            auto tg0 = std::chrono::steady_clock::now();
            cudaError_t ge = cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal);
            if (ge == cudaSuccess) {
                emit_sweep();
                ge = cudaStreamEndCapture(stream, &sweep_graph);
                if (ge == cudaSuccess && sweep_graph != nullptr) {
                    ge = cudaGraphInstantiate(&sweep_exec, sweep_graph, nullptr, nullptr, 0);
                    if (ge == cudaSuccess && sweep_exec != nullptr) {
                        graph_ready = true;
                    }
                }
            }
            if (!graph_ready) {
                std::printf("MSSPEC_SWEEP_GPU_MP WARN: graph capture disabled (%s)\n",
                            cudaGetErrorString(ge));
                if (sweep_exec) { cudaGraphExecDestroy(sweep_exec); sweep_exec = nullptr; }
                if (sweep_graph) { cudaGraphDestroy(sweep_graph); sweep_graph = nullptr; }
                cudaGetLastError();
            }
            t_graph_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tg0).count();
        }

        std::vector<double> h_rn(nrhs, 0.0), h_bn(nrhs, 0.0);
        check_cuda(cudaMemcpyAsync(h_bn.data(), d_bn, sz_norm, cudaMemcpyDeviceToHost, stream), "D2H bn init", ok);
        check_cuda(cudaStreamSynchronize(stream), "sync bn init", ok);
        double res_min = 0.0, gs_min = 0.0;
        double res = 0.0;
        int used = 0, n_true_chk = 0;

        for (int it = 1; it <= sw_nit && ok; ++it) {
            auto ts0 = std::chrono::steady_clock::now();
            if (graph_ready) {
                check_cuda(cudaGraphLaunch(sweep_exec, stream), "graph launch", ok);
            } else {
                emit_sweep();
            }
            if (do_profile) {
                check_cuda(cudaStreamSynchronize(stream), "prof sweep", ok);
                t_sweep_ms += std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - ts0).count();
            }

            // Always verify exact true residual when verbose==1 or at final order.
            // When fast_check==1 (default) and verbose==0, use the zero-cost FP64
            // Gauss-Seidel residual ||B_k - Y_k|| accumulated during the sweep to
            // trigger exact full-action verification only near convergence/divergence.
            bool do_exact = (verbose == 1) || (it == sw_nit);
            if (!do_exact && ok && converge == 1) {
                if (fast_check) {
                    kernel_sum_gs_res<<<nrhs, 256, 0, stream>>>(nat, d_gs_rn, d_rn);
                    check_cuda(cudaMemcpyAsync(h_rn.data(), d_rn, sz_norm, cudaMemcpyDeviceToHost, stream), "D2H gs_rn", ok);
                    check_cuda(cudaStreamSynchronize(stream), "sync gs_rn", ok);
                    if (!ok) break;
                    double res_gs = 0.0;
                    for (int ic = 0; ic < nrhs; ++ic) {
                        if (h_bn[ic] > 0.0) {
                            const double rb = std::sqrt(h_rn[ic] / h_bn[ic]);
                            if (rb > res_gs) res_gs = rb;
                            if (std::isnan(rb) || std::isinf(rb)) res_gs = 1e300;
                        }
                    }
                    const bool gs_div = std::isnan(res_gs) || std::isinf(res_gs) ||
                                        (gs_min > 0.0 && res_gs > 1e3 * gs_min);
                    if ((it >= order_min && res_gs <= 2.0 * rtol) || gs_div) {
                        do_exact = true;
                    }
                    if (gs_min <= 0.0 || res_gs < gs_min) gs_min = res_gs;
                } else if (it >= order_min) {
                    do_exact = true;
                }
            }

            if (do_exact && ok) {
                ++n_true_chk;
                auto tr0 = std::chrono::steady_clock::now();
                kernel_full_action_mp<<<grid_full, bdim, sh_fp32, stream>>>(
                    nat, lmaxmax, qmax, ldb, npack, mspan,
                    d_po, d_pb, d_bs, d_at, d_ab, d_aq, d_al,
                    d_dl, d_ax, d_tl, d_x, d_xf, d_y);
                kernel_residual_norms<<<nrhs, 256, 0, stream>>>(n, ldb, d_b, d_y, d_rn, d_bn);
                check_cuda(cudaMemcpyAsync(h_rn.data(), d_rn, sz_norm, cudaMemcpyDeviceToHost, stream), "D2H rn", ok);
                check_cuda(cudaStreamSynchronize(stream), "sync res", ok);
                if (do_profile) {
                    t_res_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - tr0).count();
                }
                if (!ok) break;
                res = 0.0;
                for (int ic = 0; ic < nrhs; ++ic) {
                    if (h_bn[ic] > 0.0) {
                        const double rb = std::sqrt(h_rn[ic] / h_bn[ic]);
                        if (rb > res) res = rb;
                        if (std::isnan(rb) || std::isinf(rb)) res = 1e300;
                    }
                }
                used = it;
                std::printf(" MSSPEC_SWEEP_MF order,omega,max rel residual = %11d %20.16f %24.16E\n",
                            it, omega, res);
                if (converge == 1 && rtol > 0.0 && it >= order_min && res <= rtol) {
                    break;
                }
                if (converge == 1 && (std::isnan(res) || std::isinf(res) ||
                    (res_min > 0.0 && res > 1e3 * res_min))) {
                    std::printf(" MSSPEC_SWEEP_DIVERGED order,res,min res = %11d %24.16E %24.16E\n",
                                it, res, res_min);
                    break;
                }
                if (res_min <= 0.0 || res < res_min) res_min = res;
            }
        }

        if (ok) {
            check_cuda(cudaMemcpyAsync(h_b, d_x, sz_vec64, cudaMemcpyDeviceToHost, stream), "D2H x", ok);
            check_cuda(cudaStreamSynchronize(stream), "sync D2H", ok);
            const int conv = ((res <= rtol) && !std::isnan(res) && !std::isinf(res)) ? 1 : 0;
            *out_orders = used;
            *out_res = res;
            *out_conv = conv;
            *out_info = (converge == 1 && rtol > 0.0 && conv == 0) ? 7 : 0;
            const double sec = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            std::printf(" MSSPEC_SWEEP_GPU_MP vram_mib,solve_s,ntiles,graph,shells,nchk = %10.2f %10.4f %4d %2d %4d %3d\n",
                        total_b / 1048576.0, sec, ntiles, graph_ready ? 1 : 0, use_shells ? ngrp : 0, n_true_chk);
            if (do_profile) {
                std::printf(" MSSPEC_SWEEP_GPU_PROF h2d_ms,graph_ms,sweep_ms,res_ms,bdim,reg = %8.2f %8.2f %8.2f %8.2f %4d %2d\n",
                            t_h2d_ms, t_graph_ms, t_sweep_ms, t_res_ms, bdim, use_reg_path ? 1 : 0);
            }
            std::printf(" MSSPEC_SWEEP_STATUS je,converged,orders,res,omega = %11d %11d %11d %24.16E %20.16f\n",
                        je, conv, used, res, omega);
            std::fflush(stdout);
        }
    }

    if (sweep_exec) cudaGraphExecDestroy(sweep_exec);
    if (sweep_graph) cudaGraphDestroy(sweep_graph);
    if (stream) cudaStreamDestroy(stream);
    cudaFree(d_po); cudaFree(d_pb); cudaFree(d_bs); cudaFree(d_ord);
    cudaFree(d_at); cudaFree(d_ab); cudaFree(d_aq); cudaFree(d_al);
    cudaFree(d_dl); cudaFree(d_ax); cudaFree(d_tl);
    cudaFree(d_xf); cudaFree(d_ypart);
    cudaFree(d_x);  cudaFree(d_y);  cudaFree(d_b);
    cudaFree(d_rn); cudaFree(d_bn); cudaFree(d_gs_rn);
    return ok ? 0 : -1;
}

} // extern "C"
