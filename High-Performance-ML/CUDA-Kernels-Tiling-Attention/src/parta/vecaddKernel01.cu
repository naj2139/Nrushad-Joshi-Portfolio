#include "vecaddKernel.h"

// vecaddKernel01: the COALESCED vector add.
//
// vecaddKernel00.cu gives thread `tid` a contiguous block of valuesPerThread
// elements, so at a fixed loop iteration consecutive threads in a warp touch
// addresses valuesPerThread floats apart. Here the mapping is interleaved:
// at a fixed iteration, consecutive threads touch consecutive addresses, so
// the warp's accesses coalesce into a few wide transactions. The work per
// thread is unchanged; only the access pattern differs.
__global__ void AddVectors(const float *A, const float *B, float *C, int valuesPerThread)
{
    // Each thread handles exactly valuesPerThread elements, one per row of
    // the folded array.
    
    // Step 1: who am I across the whole grid?
    //   blockIdx.x  = which block I'm in        (0 … gridDim.x − 1)
    //   blockDim.x  = threads per block          (e.g. 256)
    //   threadIdx.x = my position in my block    (0 … blockDim.x − 1)
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    // flat array:  [0 1 2 3 4 5 6 7 8 9 10 11]
    // folded into rows of width 4 (= totalThreads):
    //         tid 0   tid 1   tid 2   tid 3
    // row j=0:   0       1       2       3
    // row j=1:   4       5       6       7
    // row j=2:   8       9      10      11

    int totalThreads = blockDim.x * gridDim.x;

    // Columns = threads. Thread 0 owns column 0, thread 1 owns column 1, and so on.
    // Rows = loop iterations. Iteration j handles row j.
    // valuesPerThread = number of rows. Each thread does one element per row.
    int idx;
    for (int j = 0; j < valuesPerThread; ++j){
        idx = j * totalThreads + tid;
        C[idx] = A[idx] + B[idx];
    }
    
    
    
    
}
