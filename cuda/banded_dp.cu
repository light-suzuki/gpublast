// Seed-anchored banded affine DP with traceback, one warp per extension side.
//
// This mirrors align::forward and align::traceback in src/align.rs exactly:
// the same i32 recurrences, the same NEG sentinel and resets, first-wins
// ties, the same best-cell rule and X-drop test. The host only sends sides
// for which align::fits_i32 holds, so no value overflows. See align.rs for
// the derivation of each step.
//
// Band column c (0 <= c < width = 2r+1) of row i holds j = i + c - r. Lane L
// holds the consecutive columns L*CHUNKS + t for t < CHUNKS; CHUNKS is
// defined by the host as ceil(max width / 32). Neighbouring columns are
// therefore mostly in the same lane: only the first and last column of a
// lane need a warp shuffle. The diagonal neighbour (i-1, j-1) is the same
// column of the previous row, the cell above (i-1, j) is column c+1 of the
// previous row, and the cell to the left (i, j-1) is column c-1 of this row.
//
// Trace byte of a cell: bits 0-1 the predecessor state of M, 2-3 of I, 4-5
// of D (0 = M, 1 = I, 2 = D), bit 6 set if the bases match (an `=` step).

typedef unsigned long long u64;

#define NEG (-1073741824)   /* i32::MIN / 2, as in align.rs */
#define LOW (-2147483647)   /* below every value; only compared */
#define FULL 0xffffffffu

__device__ __forceinline__ void best3(int a, int b, int c, int& v, int& s)
{
    const bool b_wins = b > a;
    const int t = b_wins ? b : a;
    const bool c_wins = c > t;
    v = c_wins ? c : t;
    s = c_wins ? 2 : (b_wins ? 1 : 0);
}

__device__ __forceinline__ unsigned base_at(
    const unsigned char* packed, const unsigned char* amb, u64 total, u64 pos)
{
    if (pos >= total) return 4;
    if ((amb[pos >> 3] >> (7 - (pos & 7))) & 1) return 4;
    return (packed[pos >> 2] >> (6 - 2 * (pos & 3))) & 3;
}

// Column c+1 of slot t: the next slot of this lane, or the first slot of
// the next lane (`edge` past lane 31). The shuffle sits in a branch on the
// unrolled constant t, so every lane executes it.
#define NEXT(arr, t, edge, out)                                              \
    do {                                                                     \
        if ((t) + 1 < CHUNKS) {                                              \
            out = arr[(t) + 1 < CHUNKS ? (t) + 1 : 0];                       \
        } else {                                                             \
            const int d_ = __shfl_down_sync(FULL, (int)arr[0], 1);           \
            out = lane == 31 ? (edge) : d_;                                  \
        }                                                                    \
    } while (0)

// Column c-1 of slot t: the previous slot, or the last slot of the previous
// lane (NEG left of column 0).
#define PREV(arr, t, out)                                                    \
    do {                                                                     \
        if ((t) > 0) {                                                       \
            out = arr[(t) > 0 ? (t) - 1 : 0];                                \
        } else {                                                             \
            const int u_ = __shfl_up_sync(FULL, arr[CHUNKS - 1], 1);         \
            out = lane == 0 ? NEG : u_;                                      \
        }                                                                    \
    } while (0)

extern "C" __global__ void banded_extend(
    const unsigned char* packed,
    const unsigned char* amb,
    u64 total,
    const unsigned char* qbases,
    const u64* task64,      // per task: q_first, s_first, trace offset, ops offset
    const unsigned* task32, // per task: n, m, radius, forward
    unsigned ntask,
    int reward,
    int mismatch,
    int go,
    int ge,
    int has_x,
    long long x_drop,
    unsigned char* trace,
    unsigned char* ops,
    int* out)               // per task: score, i, j, ops length, status
{
    const unsigned lane = threadIdx.x & 31;
    const u64 task = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (task >= ntask) return;  // whole warps exit together
    const u64 qf = task64[4 * task];
    const u64 sf = task64[4 * task + 1];
    unsigned char* tr = trace + task64[4 * task + 2];
    unsigned char* op = ops + task64[4 * task + 3];
    const int n = (int)task32[4 * task];
    const int m = (int)task32[4 * task + 1];
    const int r = (int)task32[4 * task + 2];
    const bool fwd = task32[4 * task + 3] != 0;
    const int width = 2 * r + 1;
    const int first = (int)lane * CHUNKS;  // column of slot 0

    int pm[CHUNKS], pi[CHUNKS], pd[CHUNKS];
#pragma unroll
    for (int t = 0; t < CHUNKS; ++t) {
        pm[t] = NEG;
        pi[t] = NEG;
        pd[t] = NEG;
    }
    // sv[t]: subject base s[j - 1] of the slot's column in the current row
    // (4 outside the side). Row i holds j = i + c - r, so moving down a row
    // shifts every column's base one column left: the next row's column c is
    // this row's column c + 1, and only the last column needs a new base.
#define SUBJECT(x) ((x) >= 0 && (x) < m ? base_at(packed, amb, total, fwd ? sf + (u64)(x) : sf - (u64)(x)) : 4u)
    unsigned sv[CHUNKS];
#pragma unroll
    for (int t = 0; t < CHUNKS; ++t) {
        const int c = first + t;
        sv[t] = c < width ? SUBJECT(c - r) : 4u;  // row 1: s[1 + c - r - 1]
    }
    const int last_lane = (width - 1) / CHUNKS, last_t = (width - 1) % CHUNKS;
    int best = 0, bi = 0, bj = 0, bs = 0;
    for (int i = 0; i <= n; ++i) {
        if (i >= 2) {
            unsigned shifted[CHUNKS];
#pragma unroll
            for (int t = 0; t < CHUNKS; ++t) NEXT(sv, t, 4u, shifted[t]);
#pragma unroll
            for (int t = 0; t < CHUNKS; ++t) {
                sv[t] = shifted[t];
                if (t == last_t && (int)lane == last_lane) sv[t] = SUBJECT(i + r - 1);
            }
        }
        const int lo = i > r ? i - r : 0;
        const int hi = min(m, i + r);
        if (lo > hi) break;  // past the subject end
        const int c0 = lo + r - i;              // first valid column
        const int cs = lo == 0 ? c0 + 1 : c0;   // first column with j >= 1
        const int ce = hi + r - i;              // last valid column
        unsigned qa = 4;
        if (i > 0) qa = qbases[fwd ? qf + (u64)(i - 1) : qf - (u64)(i - 1)];

        int cm[CHUNKS], ci[CHUNKS], cd[CHUNKS], lm[CHUNKS], li[CHUNKS];
        unsigned tb[CHUNKS];
        // Pass 1: match and insertion cells (previous row only).
#pragma unroll
        for (int t = 0; t < CHUNKS; ++t) {
            int um, ui, ud;
            NEXT(pm, t, NEG, um);
            NEXT(pi, t, NEG, ui);
            NEXT(pd, t, NEG, ud);
            const int c = first + t;
            const int j = i + c - r;
            const bool valid = c >= c0 && c <= ce;
            int vm = NEG, vi = NEG;
            unsigned b = 0;
            if (valid) {
                if (i == 0) {
                    if (j == 0) vm = 0;  // origin
                } else {
                    int v, s;
                    best3(um - go, ui - ge, ud - go, v, s);
                    vi = v;
                    b = (unsigned)s << 2;
                    if (j > 0) {
                        const bool same = qa < 4 && qa == sv[t];
                        best3(pm[t], pi[t], pd[t], v, s);
                        vm = v + (same ? reward : mismatch);
                        b |= (unsigned)s | (same ? 64u : 0u);
                    }
                }
            }
            cm[t] = vm;
            ci[t] = vi;
            tb[t] = b;
        }
        // Pass 2: deletions D[c] = max(x[c], D[c-1] - ge) for j >= 1, with
        // x[c] = max(M, I)[c-1] - go and NEG left of column cs. In z-space
        // (z = value + c*ge) this is a prefix maximum over the columns: first
        // within the lane, then across lanes. Integer max-plus algebra makes
        // the result identical to the serial recurrence.
        int z[CHUNKS];
#pragma unroll
        for (int t = 0; t < CHUNKS; ++t) {
            PREV(cm, t, lm[t]);
            PREV(ci, t, li[t]);
            const int c = first + t;
            const bool dcell = c >= cs && c <= ce;
            z[t] = dcell ? max(lm[t], li[t]) - go + c * ge : LOW;
        }
#pragma unroll
        for (int t = 1; t < CHUNKS; ++t) z[t] = max(z[t], z[t - 1]);
        int incl = z[CHUNKS - 1];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int u = __shfl_up_sync(FULL, incl, d);
            if ((int)lane >= d) incl = max(incl, u);
        }
        int excl = __shfl_up_sync(FULL, incl, 1);
        if (lane == 0) excl = LOW;
        const int init = NEG + (cs - 1) * ge;
#pragma unroll
        for (int t = 0; t < CHUNKS; ++t) {
            const int c = first + t;
            const bool dcell = c >= cs && c <= ce;
            cd[t] = dcell ? max(init, max(z[t], excl)) - c * ge : NEG;
        }
        // Deletion traceback bits, now that every left neighbour is known,
        // and this lane's part of the row maximum.
        int rb = NEG;
#pragma unroll
        for (int t = 0; t < CHUNKS; ++t) {
            int ld;
            PREV(cd, t, ld);
            const int c = first + t;
            if (c >= cs && c <= ce) {
                int v, s;
                best3(lm[t] - go, li[t] - go, ld - ge, v, s);
                tb[t] |= (unsigned)s << 4;
            }
            if (c >= c0 && c <= ce) rb = max(rb, max(cm[t], max(ci[t], cd[t])));
        }
        // Pass 3: row maximum and its first (lowest j) cell.
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) rb = max(rb, __shfl_xor_sync(FULL, rb, d));
        if (rb > best) {
            // This lane's first maximal cell, then the first such lane.
            int hm = 0, hi_ = 0, hd = 0, hc = -1;
#pragma unroll
            for (int t = CHUNKS - 1; t >= 0; --t) {
                const int c = first + t;
                if (c >= c0 && c <= ce && max(cm[t], max(ci[t], cd[t])) == rb) {
                    hm = cm[t];
                    hi_ = ci[t];
                    hd = cd[t];
                    hc = c;
                }
            }
            const unsigned ballot = __ballot_sync(FULL, hc >= 0);
            const int src = __ffs(ballot) - 1;
            const int vm = __shfl_sync(FULL, hm, src);
            const int vi = __shfl_sync(FULL, hi_, src);
            const int vd = __shfl_sync(FULL, hd, src);
            const int vc = __shfl_sync(FULL, hc, src);
            int v, s;
            best3(vm, vi, vd, v, s);
            best = v;
            bi = i;
            bj = i + vc - r;
            bs = s;
        }
        unsigned char* row = tr + (u64)i * (u64)width;
#pragma unroll
        for (int t = 0; t < CHUNKS; ++t) {
            const int c = first + t;
            if (c >= c0 && c <= ce) row[c] = (unsigned char)tb[t];
            pm[t] = cm[t];
            pi[t] = ci[t];
            pd[t] = cd[t];
        }
        if (has_x && (long long)rb < (long long)best - x_drop) break;
    }
    // Make every lane's trace stores visible to lane 0.
    __syncwarp();
    if (lane != 0) return;
    // Traceback, as align::traceback, writing operations from the best cell
    // back to the origin (the host reverses them).
    int i = bi, j = bj, state = bs, len = 0, status = 0;
    while (i != 0 || j != 0) {
        if (abs(i - j) > r || j > m) {
            status = 1;
            break;
        }
        const unsigned back = tr[(u64)i * (u64)width + (u64)(j + r - i)];
        const int prev = (back >> (2 * state)) & 3;
        if (state == 0 && i > 0 && j > 0) {
            op[len++] = (back & 64u) ? '=' : 'X';
            --i;
            --j;
        } else if (state == 1 && i > 0) {
            op[len++] = 'I';
            --i;
        } else if (state == 2 && j > 0) {
            op[len++] = 'D';
            --j;
        } else {
            status = 2;
            break;
        }
        state = prev;
    }
    int* o = out + 5 * task;
    o[0] = best;
    o[1] = bi;
    o[2] = bj;
    o[3] = len;
    o[4] = status;
}

// Copies each task's traceback (out[5t+3] bytes at its ops offset) into one
// compact buffer at dst_off[t], 2 bits per operation (= 0, X 1, I 2, D 3;
// four per byte, the first in the low bits). One warp per task. It also
// checks that the operations consume exactly the reported query (out[5t+1])
// and subject (out[5t+2]) lengths, and sets *bad otherwise.
extern "C" __global__ void pack_ops(
    const unsigned char* ops,
    const u64* task64,
    const int* out,
    const u64* dst_off,
    unsigned ntask,
    unsigned char* dst,
    unsigned* bad)
{
    const unsigned lane = threadIdx.x & 31;
    const u64 task = ((u64)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (task >= ntask) return;
    const unsigned char* src = ops + task64[4 * task + 3];
    const int len = out[5 * task + 3];
    unsigned char* d = dst + dst_off[task];
    const int nbytes = (len + 3) / 4;
    int nq = 0, ns = 0, invalid = 0;
    for (int b = (int)lane; b < nbytes; b += 32) {
        unsigned v = 0;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int at = 4 * b + q;
            if (at < len) {
                const unsigned char c = src[at];
                unsigned code = 0;
                if (c == '=') {
                    ++nq;
                    ++ns;
                } else if (c == 'X') {
                    code = 1;
                    ++nq;
                    ++ns;
                } else if (c == 'I') {
                    code = 2;
                    ++nq;
                } else if (c == 'D') {
                    code = 3;
                    ++ns;
                } else {
                    invalid = 1;
                }
                v |= code << (2 * q);
            }
        }
        d[b] = (unsigned char)v;
    }
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        nq += __shfl_xor_sync(FULL, nq, s);
        ns += __shfl_xor_sync(FULL, ns, s);
        invalid |= __shfl_xor_sync(FULL, invalid, s);
    }
    if (lane == 0 && (invalid || nq != out[5 * task + 1] || ns != out[5 * task + 2]))
        atomicOr(bad, 1u);
}
