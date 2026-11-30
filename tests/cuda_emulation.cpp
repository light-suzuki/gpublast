// Sequential host emulation of the actual kernel for bounds/lookup tests.
// This is NOT a GPU, NVRTC, ABI, concurrency, or performance test.
#include <algorithm>
#include <numeric>
#include <random>
#include <vector>
#define __global__
struct Dim { unsigned int x; };
static Dim blockIdx, blockDim, threadIdx;
static unsigned int atomicAdd(unsigned int* p, unsigned int n) {
    const unsigned int old = *p; *p += n; return old;
}
#include "../cuda/exact_seed.cu"
extern "C" void emulate(
    const unsigned char* packed, const unsigned char* ambiguity,
    unsigned long long offset, unsigned long long length,
    const unsigned long long* keys, unsigned long long key_count,
    unsigned int word_size, unsigned long long start, unsigned int positions,
    unsigned long long* out_positions, unsigned long long* out_ids,
    unsigned int* count, unsigned int random_seed)
{
    blockDim.x = 256;
    const unsigned int padded = ((positions + 255) / 256) * 256;
    std::vector<unsigned int> threads(padded);
    std::iota(threads.begin(), threads.end(), 0);
    std::mt19937 rng(random_seed);
    std::shuffle(threads.begin(), threads.end(), rng);
    for (const auto thread : threads) {
        blockIdx.x = thread / 256; threadIdx.x = thread % 256;
        exact_seed_scan(packed, ambiguity, offset, length, keys, key_count,
            word_size, start, positions, out_positions, out_ids, count);
    }
}
