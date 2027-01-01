#include <iostream>
#include "deeptag_ros/stage1_grid.h"
#include "deeptag_ros/confidence_filter.h"
#include "deeptag_ros/cuCompactor.cuh"
#include "deeptag_ros/cuda_utils.h"
#include "deeptag_ros/ssd_box.h"
#include "deeptag_ros/ssd_tag_keypoint.h"

template <class OUTPUT, class GRID_DIM, class PREDICATE>
ConfidenceFilter<OUTPUT, GRID_DIM, PREDICATE>::ConfidenceFilter(void)
{
    // Output size is calculated as cumulative size up to the last block plus the
    // number of outputs from the final block.
    cudaSafeCall(cudaMallocHost(&m_hOutputCountPtr, sizeof(*m_hOutputCountPtr)));
    cudaSafeCall(cudaEventCreate(&m_outputReadyEvent));
}

template <class OUTPUT, class GRID_DIM, class PREDICATE>
ConfidenceFilter<OUTPUT, GRID_DIM, PREDICATE>::~ConfidenceFilter(void)
{
    destroyCudaGraph();
    cudaSafeCall(cudaFree(m_dOutput));
    cudaSafeCall(cudaFreeHost(m_hOutputCountPtr));
    cudaSafeCall(cudaFree(m_dBlocksCount));
    cudaSafeCall(cudaFree(m_dBlocksOffset));

    cudaSafeCall(cudaEventDestroy(m_outputReadyEvent));
}

// Set min confidence for a valid element
template <class OUTPUT, class GRID_DIM, class PREDICATE>
ConfidenceFilter<OUTPUT, GRID_DIM, PREDICATE> *ConfidenceFilter<OUTPUT, GRID_DIM, PREDICATE>::withConfidence(const float confidence)
{
    if (confidence != m_predicate.m_confidence)
    {
        m_predicate.m_confidence = confidence;
        m_needNewCudaGraph = true;
    }

    return this;
}

template <class OUTPUT, class GRID_DIM, class PREDICATE>
void ConfidenceFilter<OUTPUT, GRID_DIM, PREDICATE>::destroyCudaGraph()
{
    if (m_cudaGraphInstance)
    {
        cudaSafeCall(cudaGraphExecDestroy(m_cudaGraphInstance));
        m_cudaGraphInstance = nullptr;
    }
    if (m_cudaGraph)
    {
        cudaSafeCall(cudaGraphDestroy(m_cudaGraph));
        m_cudaGraph = nullptr;
    }
}

template <class OUTPUT, class GRID_DIM, class PREDICATE>
bool ConfidenceFilter<OUTPUT, GRID_DIM, PREDICATE>::reallocBuffers(const size_t count, cudaStream_t cudaStream)
{
    if (count > m_allocatedCount)
    {
        cudaSafeCall(cudaFreeAsync(m_dOutput, cudaStream));
        cudaSafeCall(cudaFreeAsync(m_dBlocksCount, cudaStream));
        cudaSafeCall(cudaFreeAsync(m_dBlocksOffset, cudaStream));
        cudaSafeCall(cudaMallocAsync(&m_dOutput, sizeof(OUTPUT) * count, cudaStream));

        const uint32_t numBlocks = iDivUp(count, m_blockSize);
        cudaSafeCall(cudaMallocAsync(&m_dBlocksCount, sizeof(*m_dBlocksCount) * numBlocks, cudaStream));
        // Add 1 to hold the overall total valid count
        cudaSafeCall(cudaMallocAsync(&m_dBlocksOffset, sizeof(*m_dBlocksOffset) * (numBlocks + 1), cudaStream));

        m_allocatedCount = count;
        return true;
    }
    return false;
}

template <class OUTPUT, class GRID_DIM, class PREDICATE>
void ConfidenceFilter<OUTPUT, GRID_DIM, PREDICATE>::detect(const std::array<const float *, 3> &inputs,
                                                           const GRID_DIM gridDims,
                                                           const float centerVariance,
                                                           const float sizeVariance,
                                                           cudaStream_t cudaStream,
                                                           const bool forceCudaGraphRegen)
{
    const bool buffersResized = reallocBuffers(gridDims.size(), cudaStream);
    // The count is captured in the graph, so a smaller input needs a new graph as well
    if (gridDims.size() != m_count)
    {
        m_count = gridDims.size();
        m_needNewCudaGraph = true;
    }
    if (buffersResized || forceCudaGraphRegen || m_needNewCudaGraph)
    {
        std::cout << "Keypoint detector : generating CUDA graph buffersResize = " <<  buffersResized << " forceCudaGraphRegen = " << forceCudaGraphRegen << std::endl;
        cudaSafeCall(cudaStreamSynchronize(cudaStream));
        destroyCudaGraph();
        // Not the global mode. That makes CUDA calls in other threads fail until the capture ends, such as those for another camera
        cudaSafeCall(cudaStreamBeginCapture(cudaStream, cudaStreamCaptureModeThreadLocal));
        cuCompactor::compact(inputs,
                             m_dOutput,
                             m_hOutputCountPtr,
                             gridDims.data(),
                             centerVariance,
                             sizeVariance,
                             m_count,
                             m_predicate,
                             m_blockSize,
                             m_dBlocksCount,
                             m_dBlocksOffset,
                             cudaStream);
        cudaSafeCall(cudaStreamEndCapture(cudaStream, &m_cudaGraph));

        cudaSafeCall(cudaGraphInstantiate(&m_cudaGraphInstance, m_cudaGraph, NULL, NULL, 0));
        cudaSafeCall(cudaStreamSynchronize(cudaStream));
        m_needNewCudaGraph = false;
    }
    cudaSafeCall(cudaGraphLaunch(m_cudaGraphInstance, cudaStream));
    cudaSafeCall(cudaEventRecord(m_outputReadyEvent, cudaStream));
}

// Have to wait until a queued async D2H memcpy into m_hOutputCountPtr finishes
// before allowing host to get the number of output which passed filtering
template <class OUTPUT, class GRID_DIM, class PREDICATE>
tcb::span<const OUTPUT> ConfidenceFilter<OUTPUT, GRID_DIM, PREDICATE>::getOutput()
{
    cudaSafeCall(cudaEventSynchronize(m_outputReadyEvent));
    return tcb::span<const OUTPUT>(m_dOutput, m_hOutputCountPtr[0]);
}


// Predicate to filter on a single float confidence value
__device__ bool Stage1Predicate::operator()(const float *f, const int index, const int length) const
{
    //printf("f[%u] = %f, m_confidence = %f\n", index, f[index], m_confidence);
    return f[index] > m_confidence;
}

// Predicate to filter on the max of two confidences
__device__ bool DecoderPredicate::operator()(const float *f, const int index, const int length) const
{
    return max(f[index], f[index + length]) > m_confidence;
}

#include "deeptag_ros/grid_prior_value.h"
template class ConfidenceFilter<Stage1Grid<1>, const tcb::span<const GridPriorValue> &, Stage1Predicate>;
template class ConfidenceFilter<Stage1Grid<4>, const tcb::span<const GridPriorValue> &, Stage1Predicate>;
template class ConfidenceFilter<Stage1Grid<5>, const tcb::span<const GridPriorValue> &, Stage1Predicate>;
template class ConfidenceFilter<Stage1Grid<9>, const tcb::span<const GridPriorValue> &, Stage1Predicate>;
template class ConfidenceFilter<Stage1Grid<10>, const tcb::span<const GridPriorValue> &, Stage1Predicate>;
template class ConfidenceFilter<SSDTagKeypoint, const tcb::span<const SSDBoxCenterForm> &, Stage1Predicate>;
#include "deeptag_ros/stage2_keypoint.h"
template class ConfidenceFilter<Stage2Keypoint, const tcb::span<const GridPriorValue> &, DecoderPredicate>;