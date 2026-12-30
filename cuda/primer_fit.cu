// One warp fits a complete primer against a supplied target window. Input
// records are [m, n, m primer bytes, n target bytes], with 1 <= m <= 64,
// 1 <= n <= 128. The host checks all offsets and lengths before upload.
#define FULL 0xffffffffu

template<int ROWS>
__device__ __forceinline__ void fit_window(
    const unsigned char *primer, const unsigned char *target, int m, int n,
    unsigned *trace, unsigned char *out)
{
    const int lane = threadIdx.x & 31;
    const int first = lane * ROWS;
    const int lanes = (m + ROWS - 1) / ROWS;
    int score[ROWS], base[ROWS];
    unsigned moves[ROWS];
    #pragma unroll
    for (int k = 0; k < ROWS; ++k) {
        score[k] = -2 * (first + k + 1);  // column zero
        base[k] = first + k < m ? primer[first + k] : -1;
        moves[k] = 0;
    }
    int previous_up = -2 * first;
    int best = -2 * m, end = 0;

    // The preceding lane evaluated the row above this group at column j
    // one step earlier. Row zero is free, so lane zero always receives 0.
    for (int step = 0; step < n + lanes - 1; ++step) {
        const int j = step - lane;
        int up = __shfl_up_sync(FULL, score[ROWS - 1], 1);
        if (lane == 0) up = 0;
        if (j >= 0 && j < n && first < m) {
            int diag = previous_up;
            previous_up = up;
            const int t = target[j];
            #pragma unroll
            for (int k = 0; k < ROWS; ++k) {
                const int row = first + k;
                if (row < m) {
                    const int left = score[k];
                    const int pair = diag + (base[k] == t ? 2 : -1);
                    const int v = max(pair, max(up, left) - 2);
                    // Ties prefer diagonal, then up, then left.
                    const unsigned move = v == pair ? 0u : up >= left ? 1u : 2u;
                    moves[k] |= move << (2 * (j & 15));
                    if ((j & 15) == 15 || j + 1 == n) {
                        trace[64 * (j >> 4) + row] = moves[k];
                        moves[k] = 0;
                    }
                    diag = left;
                    up = score[k] = v;
                    if (row + 1 == m && v > best) {
                        best = v;
                        end = j + 1;  // first best endpoint, free suffix
                    }
                }
            }
        }
    }
    end = __shfl_sync(FULL, end, lanes - 1);
    __syncwarp(FULL);
    if (lane != 0) return;

    // Each output reserves 4 + 2*(m+n) bytes. Trace backwards directly
    // into the right-aligned strings, omitting the unused target prefix.
    const int cap = m + n;
    unsigned char *a = out + 4, *b = a + cap;
    int i = m, j = end, pos = cap;
    out[3] = 0;
    while (i > 0) {
        unsigned move = 1;
        if (j > 0) {
            const unsigned bits = trace[64 * ((j - 1) >> 4) + i - 1];
            move = (bits >> (2 * ((j - 1) & 15))) & 3u;
        }
        if (move == 3 || pos == 0) return;
        --pos;
        a[pos] = move == 2 ? '-' : primer[--i];
        b[pos] = move == 1 ? '-' : target[--j];
    }
    out[0] = j;
    out[1] = end;
    out[2] = cap - pos;
    out[3] = 1;
}

extern "C" __global__ void primer_fit(
    const unsigned char *input, const unsigned *offsets, unsigned count,
    unsigned char *output)
{
    // Exactly 4 warps per block. Two bits per cell, 16 columns per word.
    __shared__ unsigned trace[4][64 * 8];
    const unsigned task = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (task >= count) return;
    const unsigned offset = offsets[task];
    const int m = input[offset], n = input[offset + 1];
    const unsigned char *q = input + offset + 2;
    unsigned *path = trace[threadIdx.x >> 5];
    unsigned char *out = output + 2 * offset;
    if (m <= 32) fit_window<1>(q, q + m, m, n, path, out);
    else fit_window<2>(q, q + m, m, n, path, out);
}
