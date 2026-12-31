#include <stdexcept>

#include "deeptag_ros/cuda_utils.h"
#include "deeptag_ros/decoder_keypoints.h"

// Each block handles 1 tag, each thread 1 point of the tag's grid
__global__ static void decoderKeypointsKernel(DecoderKeypoints::Keypoint *output,
                                              uint32_t *counts,
                                              float *cornerOutput,
                                              const float *confidences,
                                              const float *locations,
                                              const float *corners,
                                              const float modelSize,
                                              const float centerVariance,
                                              const float minConfidence)
{
    constexpr uint32_t WIDTH = DecoderKeypoints::GRID_WIDTH;
    constexpr uint32_t POINTS = DecoderKeypoints::GRID_POINTS;
    constexpr uint32_t WARP_SIZE = 32;
    constexpr uint32_t WARPS = POINTS / WARP_SIZE;
    __shared__ uint32_t warpCounts[WARPS];

    const uint32_t tag = blockIdx.x;
    const uint32_t idx = threadIdx.x;

    if (idx < DecoderKeypoints::CORNER_VALUES)
    {
        const uint32_t i = tag * DecoderKeypoints::CORNER_VALUES + idx;
        cornerOutput[i] = corners[i];
    }

    // Softmax of background, black, white
    const float *conf = confidences + static_cast<size_t>(tag) * 3 * POINTS;
    const float background = expf(conf[idx]);
    const float black = expf(conf[idx + POINTS]);
    const float white = expf(conf[idx + 2 * POINTS]);
    const float sum = background + black + white;
    const float blackScore = black / sum;
    const float whiteScore = white / sum;
    const float score = max(blackScore, whiteScore);
    const bool keep = score > minConfidence;

    // Give each point which is kept the next free place in the output, in order. First get the number
    // kept by each warp, then add up the ones from all the previous warps, and previous threads in this one.
    const uint32_t keepMask = __ballot_sync(0xffffffff, keep);
    const uint32_t warp = idx / WARP_SIZE;
    const uint32_t lane = idx % WARP_SIZE;
    if (lane == 0)
    {
        warpCounts[warp] = __popc(keepMask);
    }
    __syncthreads();

    if (idx == 0)
    {
        uint32_t total = 0;
        for (uint32_t i = 0; i < WARPS; i++)
        {
            total += warpCounts[i];
        }
        counts[tag] = total;
    }
    if (!keep)
    {
        return;
    }
    uint32_t place = __popc(keepMask & ((1u << lane) - 1));
    for (uint32_t i = 0; i < warp; i++)
    {
        place += warpCounts[i];
    }

    // Locations are offsets from the center of this point's part of the image
    const float *loc = locations + static_cast<size_t>(tag) * 2 * POINTS;
    const float centerX = ((idx % WIDTH) + 0.5f) / WIDTH;
    const float centerY = ((idx / WIDTH) + 0.5f) / WIDTH;
    DecoderKeypoints::Keypoint keypoint;
    keypoint.m_x = (loc[idx] * centerVariance + centerX) * modelSize;
    keypoint.m_y = (loc[idx + POINTS] * centerVariance + centerY) * modelSize;
    keypoint.m_score = score;
    keypoint.m_label = (blackScore > whiteScore) ? 0 : 1;
    output[tag * POINTS + place] = keypoint;
}

DecoderKeypoints::DecoderKeypoints(const size_t maxBatchSize)
    : m_maxBatchSize{maxBatchSize}
{
    cudaSafeCall(cudaMallocHost(&m_hKeypoints, sizeof(*m_hKeypoints) * GRID_POINTS * m_maxBatchSize));
    cudaSafeCall(cudaMallocHost(&m_hCounts, sizeof(*m_hCounts) * m_maxBatchSize));
}

DecoderKeypoints::~DecoderKeypoints()
{
    cudaSafeCall(cudaFreeHost(m_hKeypoints));
    cudaSafeCall(cudaFreeHost(m_hCounts));
}

void DecoderKeypoints::detect(float *hCorners, const float *confidences, const float *locations, const float *corners,
                              const size_t batchSize,
                              const float modelSize, const float centerVariance, cudaStream_t cudaStream)
{
    if (batchSize > m_maxBatchSize)
    {
        throw std::runtime_error("DecoderKeypoints::detect : batch is too large");
    }
    decoderKeypointsKernel<<<batchSize, GRID_POINTS, 0, cudaStream>>>(m_hKeypoints, m_hCounts, hCorners, confidences, locations, corners,
                                                                      modelSize, centerVariance, m_confidence);
    cudaSafeCall(cudaGetLastError());
}

tcb::span<const DecoderKeypoints::Keypoint> DecoderKeypoints::getKeypoints(const size_t batchIdx) const
{
    return {m_hKeypoints + batchIdx * GRID_POINTS, m_hCounts[batchIdx]};
}

bool DecoderKeypoints::isTrusted(const size_t batchIdx, const float minAverageConfidence) const
{
    const auto keypoints = getKeypoints(batchIdx);
    float sum = 0;
    for (const auto &k : keypoints)
    {
        sum += k.m_score;
    }
    return !keypoints.empty() && ((sum / keypoints.size()) > minAverageConfidence);
}

void DecoderKeypoints::group(std::vector<Stage2KeypointGroup> &groups, const size_t batchIdx, const float maxDistance) const
{
    const auto keypoints = getKeypoints(batchIdx);
    // Start each group with the first keypoint not in a group yet, and add the others close
    // to it. What's left after that stays in order, for the next group to pick from.
    std::vector<Keypoint> remaining(keypoints.begin(), keypoints.end());
    const float maxDistance2 = maxDistance * maxDistance;
    while (!remaining.empty())
    {
        const Keypoint first = remaining[0];
        Stage2KeypointGroup &group = groups.emplace_back();
        group.append(first.m_x, first.m_y, first.m_score, first.m_label);
        size_t left = 0;
        for (size_t i = 1; i < remaining.size(); i++)
        {
            const Keypoint k = remaining[i];
            const float dx = k.m_x - first.m_x;
            const float dy = k.m_y - first.m_y;
            if ((dx * dx + dy * dy) <= maxDistance2)
            {
                group.append(k.m_x, k.m_y, k.m_score, k.m_label);
            }
            else
            {
                remaining[left++] = k;
            }
        }
        remaining.resize(left);
        group.end();
    }
}
