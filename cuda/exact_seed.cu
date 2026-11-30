// One thread per subject position, one dictionary lookup for ALL query words.
// Each position produces at most one (unique-word-id, position) pair. Duplicate
// query occurrences are expanded on the host, with an explicit seed budget.
// Output capacity equals tile positions, so scheduling cannot drop hits.
extern "C" __global__ void exact_seed_scan(
    const unsigned char* packed,
    const unsigned char* ambiguity,
    unsigned long long subject_offset,
    unsigned long long subject_length,
    const unsigned long long* keys,
    unsigned long long key_count,
    unsigned int word_size,
    unsigned long long tile_start,
    unsigned int positions,
    unsigned long long* out_positions,
    unsigned long long* out_ids,
    unsigned int* out_count)
{
    const unsigned long long thread =
        (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (thread >= positions || word_size == 0 || word_size > 32) return;
    const unsigned long long local = tile_start + thread;
    if (subject_length < word_size || local > subject_length - word_size) return;
    unsigned long long key = 0;
    for (unsigned int i = 0; i < word_size; ++i) {
        const unsigned long long global = subject_offset + local + i;
        if ((ambiguity[global / 8] >> (7 - global % 8)) & 1) return;
        const unsigned int code = (packed[global / 4] >> (6 - 2 * (global % 4))) & 3;
        key = (key << 2) | code;
    }
    unsigned long long lo = 0, hi = key_count;
    while (lo < hi) {
        const unsigned long long mid = lo + (hi - lo) / 2;
        if (keys[mid] < key) lo = mid + 1;
        else hi = mid;
    }
    if (lo == key_count || keys[lo] != key) return;
    const unsigned int slot = atomicAdd(out_count, 1u);
    // Host guarantees one zeroed counter and capacity >= positions per launch.
    if (slot < positions) {
        out_positions[slot] = local;
        out_ids[slot] = lo;
    }
}
