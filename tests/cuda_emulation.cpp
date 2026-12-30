// Sequential host emulation of the actual kernel for bounds/lookup tests.
// This is NOT a GPU, NVRTC, ABI, concurrency, or performance test.
#include <algorithm>
#include <numeric>
#include <random>
#include <vector>
#define __global__
#define __device__
#define __forceinline__ inline
struct Dim { unsigned int x; };
static Dim blockIdx, blockDim, threadIdx;
static unsigned int atomicAdd(unsigned int* p, unsigned int n) {
    const unsigned int old = *p; *p += n; return old;
}
static unsigned long long atomicAdd(unsigned long long* p, unsigned long long n) {
    const unsigned long long old = *p; *p += n; return old;
}
static unsigned int atomicOr(unsigned int* p, unsigned int n) {
    const unsigned int old = *p; *p |= n; return old;
}
#include "../cuda/exact_seed.cu"
extern "C" void emulate(
    const unsigned char* packed, const unsigned char* ambiguity,
    unsigned long long offset, unsigned long long length,
    const unsigned long long* keys, const unsigned int* directory, unsigned int suffix_bits,
    unsigned int word_size, unsigned long long start, unsigned int positions,
    unsigned long long* out_matches,
    unsigned int* count, unsigned long long* histogram, unsigned int random_seed)
{
    blockDim.x = 256;
    const unsigned int padded = ((positions + 255) / 256) * 256;
    std::vector<unsigned int> threads(padded);
    std::iota(threads.begin(), threads.end(), 0);
    std::mt19937 rng(random_seed);
    std::shuffle(threads.begin(), threads.end(), rng);
    for (const auto thread : threads) {
        blockIdx.x = thread / 256; threadIdx.x = thread % 256;
        exact_seed_scan(packed, ambiguity, offset, length, keys, directory,
            suffix_bits, word_size, start, positions, out_matches, count);
        exact_seed_count(packed, ambiguity, offset, length, keys, directory,
            suffix_bits, word_size, start, positions, histogram);
    }
}
