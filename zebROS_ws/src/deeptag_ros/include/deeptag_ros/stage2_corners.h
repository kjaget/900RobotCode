#ifndef STAGE2_CORNERS_INC__
#define STAGE2_CORNERS_INC__

#include <array>
#include <vector>
#include "cuda_runtime.h"
#include "deeptag_ros/grid_prior_value.h"
#include "deeptag_ros/span.hpp"

// Class to handle postprocessing tag corners.
// Handles an entire batch of corners at once.
class Stage2Corners
{
public:
    explicit Stage2Corners(const size_t batch_size);

    Stage2Corners(const Stage2Corners &other) = delete;
    Stage2Corners(Stage2Corners &&other) noexcept = delete;

    Stage2Corners &operator=(const Stage2Corners &other) = delete;
    Stage2Corners &operator=(Stage2Corners &&other) noexcept = delete;

    virtual ~Stage2Corners();
    void copyAsync(const float *dInferResults, cudaStream_t cudaStream);
    void compute(tcb::span<std::array<float2, 4>> &result, const tcb::span<const GridPriorValue> &priors, const float centerVariance);

    size_t getBatchSize(void) const
    {
        return m_batchSize;
    }

private:
    float *m_hResults{nullptr};   // this batch's raw inference results
    cudaEvent_t m_dataReadyEvent; // used to track memcpy h2d into m_hResults from the GPU
    size_t m_batchSize{};         // number of tags in this batch
};
#endif