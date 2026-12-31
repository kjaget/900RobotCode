#ifndef DECODER_KEYPOINTS_INC__
#define DECODER_KEYPOINTS_INC__

#include <cstddef>
#include <cstdint>
#include <vector>

#include <cuda_runtime.h>

#include "deeptag_ros/stage2_keypoint_group.h"
#include "deeptag_ros/span.hpp"

// Gets the keypoints (centers of the tag's black and white squares) from the decoder network's output.
//
// The network has a 32x32 grid of outputs per tag, few enough that a single block of a kernel can handle a tag.
// So 1 kernel call does everything which needs the GPU, for all tags in the batch: softmax, dropping keypoints with a
// low confidence, and packing the rest into host memory. The CPU then merges keypoints which are for the same square,
// since there are at most a few hundred of them.
class DecoderKeypoints
{
public:
    static constexpr uint32_t GRID_WIDTH = 32;
    static constexpr uint32_t GRID_POINTS = GRID_WIDTH * GRID_WIDTH;
    static constexpr uint32_t CORNER_VALUES = 8;

    struct Keypoint
    {
        float m_x;
        float m_y;
        float m_score;
        int32_t m_label;
    };

    explicit DecoderKeypoints(const size_t maxBatchSize);

    DecoderKeypoints(const DecoderKeypoints &other) = delete;
    DecoderKeypoints(DecoderKeypoints &&other) noexcept = delete;

    DecoderKeypoints &operator=(const DecoderKeypoints &other) = delete;
    DecoderKeypoints &operator=(DecoderKeypoints &&other) noexcept = delete;

    virtual ~DecoderKeypoints();

    // Drop keypoints with a lower confidence than this
    void setConfidence(const float confidence) { m_confidence = confidence; }

    // Queue finding the keypoints for each tag in the batch
    // hCorners - pinned host memory, gets CORNER_VALUES floats per tag, a copy of corners
    // confidences - for each tag, scores for background, then black, then white, for each point in the grid
    // locations - for each tag, x offsets then y offsets, for each point in the grid
    // corners - for each tag, the network's output for its outer corners
    // modelSize - width and height of the network's input
    // centerVariance - scale of the location offsets, defined when training the model
    void detect(float *hCorners, const float *confidences, const float *locations, const float *corners,
                const size_t batchSize,
                const float modelSize, const float centerVariance, cudaStream_t cudaStream);

    // Keypoints for 1 tag of the batch. The queued work has to be finished before calling this or any function below
    tcb::span<const Keypoint> getKeypoints(const size_t batchIdx) const;

    // Is the average confidence of the tag's keypoints high enough for it to look like a tag?
    bool isTrusted(const size_t batchIdx, const float minAverageConfidence) const;

    // Merge keypoints closer than maxDistance to each other
    void group(std::vector<Stage2KeypointGroup> &groups, const size_t batchIdx, const float maxDistance) const;

private:
    const size_t m_maxBatchSize;
    float m_confidence{0.6f};
    // Pinned memory, written directly by the kernel. There's room for GRID_POINTS keypoints per tag
    Keypoint *m_hKeypoints{nullptr};
    uint32_t *m_hCounts{nullptr};
};

#endif
