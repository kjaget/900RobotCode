#include "deeptag_ros/cuda_utils.h"
#include "deeptag_ros/stage2_corners.h"
#include <iostream>

Stage2Corners::Stage2Corners(const size_t batchSize)
    : m_batchSize(batchSize)
{
    cudaSafeCall(cudaMallocHost(&m_hResults, 8 * sizeof(float) * m_batchSize)); // 4 corners, each with x and y
}

Stage2Corners::~Stage2Corners()
{
    cudaSafeCall(cudaFreeHost(m_hResults));
}

void Stage2Corners::compute(tcb::span<std::array<float2, 4>> &result,
                            const tcb::span<const GridPriorValue> &priors,
                            const float centerVariance)
{
  constexpr auto batchStride = 8;
  // assert results.size == m_batchSize
  // assert priors.size == result.size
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
