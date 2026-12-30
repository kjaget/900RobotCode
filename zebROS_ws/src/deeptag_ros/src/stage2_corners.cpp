#include "deeptag_ros/cuda_utils.h"
#include "deeptag_ros/stage2_corners.h"
#include <iostream>

Stage2Corners::Stage2Corners(const size_t batchSize)
    : m_batchSize(batchSize)
{
    cudaSafeCall(cudaMallocHost(&m_hResults, 8 * sizeof(float) * m_batchSize)); // 4 corners, each with x and y
    cudaSafeCall(cudaEventCreate(&m_dataReadyEvent));
}

Stage2Corners::~Stage2Corners()
{
    cudaSafeCall(cudaFreeHost(m_hResults));
    cudaSafeCall(cudaEventDestroy(m_dataReadyEvent));
}

void Stage2Corners::copyAsync(const float *dInferResults,
                              cudaStream_t cudaStream)
{
  // Submit an async copy of the inference results to the host
  // This is the raw output of the model, which is 8 floats per batch
  // 4 x values and 4 y values
  cudaSafeCall(cudaMemcpyAsync(m_hResults, dInferResults, 8 * sizeof(float) * m_batchSize, cudaMemcpyDeviceToHost, cudaStream));

  // Record an event to signal when the copy is done
  cudaSafeCall(cudaEventRecord(m_dataReadyEvent, cudaStream));
}

void Stage2Corners::compute(tcb::span<std::array<float2, 4>> &result,
                            const tcb::span<const GridPriorValue> &priors,
                            const float centerVariance)
{
  constexpr auto batchStride = 8;
  // assert results.size == m_batchSize
  // assert priors.size == result.size
  // Verify copy complete before accessing host data
  cudaSafeCall(cudaEventSynchronize(m_dataReadyEvent));
  for (size_t batch = 0; batch < m_batchSize; batch++)
  {
    for (size_t idx = 0; idx < result[batch].size(); idx++)
    {
        // Data is arranged with 4 x values then 4 y values
        // for each batch.  The next batch starts with its 4 x 
        // values, then y values, then 4 x for next batch, etc.
        result[batch][idx].x = (m_hResults[batchStride * batch + idx]     * centerVariance + priors[idx].m_scale.x) * priors[idx].m_imageSize.x + priors[idx].m_offset.x;
        result[batch][idx].y = (m_hResults[batchStride * batch + idx + 4] * centerVariance + priors[idx].m_scale.y) * priors[idx].m_imageSize.y + priors[idx].m_offset.y;
    }
  }
}
