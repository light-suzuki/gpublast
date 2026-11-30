// Exhaustive primer binding-site scan; semantics are those of src/primer.rs
// (Patterns::visit and window). One thread per subject position e, the
// position of a primer's 3' end. Every match is counted in *out_count; only
// the first `capacity` are stored, and the host re-runs a tile whose count
// exceeds the capacity, so no site is dropped.
typedef unsigned long long ull;

__device__ __forceinline__ unsigned char byte_at(const unsigned char* p, ull n, ull i) {
    return i < n ? p[i] : 0;
}

// Bit i of a 32-bit value moves to bit 2i.
__device__ __forceinline__ ull spread(ull x) {
    x = (x | (x << 16)) & 0x0000FFFF0000FFFFULL;
    x = (x | (x << 8)) & 0x00FF00FF00FF00FFULL;
    x = (x | (x << 4)) & 0x0F0F0F0F0F0F0F0FULL;
    x = (x | (x << 2)) & 0x3333333333333333ULL;
    x = (x | (x << 1)) & 0x5555555555555555ULL;
    return x;
}

// 32 bases starting at local position p, base p in the highest two bits;
// *a flags (both bits) ambiguous bases and bases outside the subject.
__device__ void window(const unsigned char* packed, ull packed_len,
                       const unsigned char* amb, ull amb_len,
                       ull off, ull len, long long p, ull* w, ull* a) {
    if (p >= 0 && (ull)p + 32 <= len) {
        const ull g = off + (ull)p;
        const ull b0 = g >> 2;
        const unsigned r = (unsigned)(g & 3);
        ull x = 0;
        for (int i = 0; i < 8; ++i) x = (x << 8) | byte_at(packed, packed_len, b0 + i);
        if (r) x = (x << (2 * r)) | (ull)(byte_at(packed, packed_len, b0 + 8) >> (8 - 2 * r));
        const ull a0 = g >> 3;
        const unsigned ra = (unsigned)(g & 7);
        ull y = 0;
        for (int i = 0; i < 5; ++i) y = (y << 8) | byte_at(amb, amb_len, a0 + i);
        const ull s = spread((y >> (8 - ra)) & 0xFFFFFFFFULL);
        *w = x;
        *a = s | (s << 1);
        return;
    }
    ull x = 0, m = 0;
    for (int j = 0; j < 32; ++j) {
        const long long q = p + j;
        unsigned c = 0, f = 3;
        if (q >= 0 && (ull)q < len) {
            const ull g = off + (ull)q;
            if (!((amb[g >> 3] >> (7 - (g & 7))) & 1)) {
                c = (packed[g >> 2] >> (6 - 2 * (g & 3))) & 3;
                f = 0;
            }
        }
        x = (x << 2) | c;
        m = (m << 2) | f;
    }
    *w = x;
    *a = m;
}

extern "C" __global__ void primer_scan(
    const unsigned char* packed, ull packed_len,
    const unsigned char* amb, ull amb_len,
    ull off, ull len, ull tile_start, unsigned int positions,
    const ull* value, const ull* care, const ull* three, const ull* term,
    const unsigned int* plen, unsigned int n_plus, unsigned int n_total,
    const unsigned int* offsets, const unsigned int* ids,
    unsigned int key_len, unsigned int key_bound,
    unsigned int max_mm, unsigned int max_tp, unsigned int req_term,
    ull* out_end, unsigned int* out_info, ull capacity, ull* out_count)
{
    const ull t = (ull)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= positions) return;
    const ull e = tile_start + t;
    if (e >= len) return;
    const ull LOW = 0x5555555555555555ULL;
    ull wf, af, wb, ab;
    window(packed, packed_len, amb, amb_len, off, len, (long long)e, &wf, &af);
    window(packed, packed_len, amb, amb_len, off, len, (long long)e - 31, &wb, &ab);
    for (unsigned int strand = 0; strand < 2; ++strand) {
        const ull w = strand ? wf : wb;
        const ull a = strand ? af : ab;
        unsigned int begin = strand ? n_plus : 0;
        unsigned int end = strand ? n_total : n_plus;
        bool direct = true;
        if (key_len) {
            const ull mask = (1ULL << (2 * key_len)) - 1;
            ull key, kamb;
            if (strand == 0) {
                key = w & mask;
                kamb = __popcll(a & LOW & mask);
            } else {
                key = w >> (64 - 2 * key_len);
                kamb = __popcll((a >> (64 - 2 * key_len)) & LOW);
            }
            if (kamb > key_bound) continue;
            if (kamb == 0) {
                const ull b = ((ull)strand << (2 * key_len)) + key;
                begin = offsets[b];
                end = offsets[b + 1];
                direct = false;
            }
        }
        for (unsigned int k = begin; k < end; ++k) {
            const unsigned int i = direct ? k : ids[k];
            const ull x = (w ^ value[i]) | a;
            const ull y = (x | (x >> 1)) & LOW;
            const unsigned int mm = __popcll(y & care[i]);
            if (mm > max_mm) continue;
            const unsigned int tp = __popcll(y & three[i]);
            if (tp > max_tp) continue;
            if (req_term && (y & term[i])) continue;
            const ull l = plen[i];
            if (strand == 0 ? (e + 1 < l) : (e + l > len)) continue;
            const ull slot = atomicAdd(out_count, 1ULL);
            if (slot < capacity) {
                out_end[slot] = e;
                out_info[slot] = (i << 8) | (mm << 4) | tp;
            }
        }
    }
}
