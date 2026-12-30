#ifndef STAG_DECODER_INC__
#define STAG_DECODER_INC__

#include <stddef.h>  // for size_t

#include <array>   // for array
#include <memory>  // for unique_ptr
#include <set>     // for set
#include <string>  // for string
#include <vector>  // for vector

#include <opencv2/core/mat.hpp>    // for Mat
#include <opencv2/core/types.hpp>  // for Point2d

#include "deeptag_ros/task_thread_pool.hpp"
#include "deeptag_ros/confidence_filter.h"      // for ConfidenceFilter
#include "deeptag_ros/decoded_tag.h"            // for DecodedTag
#include "deeptag_ros/decoder_engine.h"         // for DecoderEngine
#include "deeptag_ros/decoder_softmax.h"        // for DecoderSoftmax
#include "deeptag_ros/grid_prior.h"             // for GridPrior
#include "deeptag_ros/marker_dict.h"
#include "deeptag_ros/stage2_corners.h"         // for Stage2Corners
#include "deeptag_ros/stage2_keypoint_group_trust.h"  // for Stage2KeypointGroupTrust
#include "deeptag_ros/stage2_keypoint_trust.h"  // for Stage2KeypointTrust
#include "deeptag_ros/suppress_and_average_keypoints.h"  // for SuppressAndAverageKeypoints
#include "deeptag_ros/span.hpp"                         // for span

class GpuImageWrapper;
struct GridPriorValue;
class Stage2Keypoint;
class Stage2KeypointGroup;
class Timings;
template <size_t GRID_SIZE> struct PointsAndIDs;

// A GPU worker initialized for a specific model batch size
// Having different engines configures for static batch sizes allows
// us to use cudaGraphs for each batch size which is faster than
// dynamically changing the bacth size of a single engine.
class STagDecoderGPUWorker
{
public:
    STagDecoderGPUWorker(const std::string &modelPath,
                         const std::string &onnxModelFilename,
                         const int32_t batchSize,
                         const Precision precision,
                         const float minConfidence,
                         Timings &timing);
    virtual ~STagDecoderGPUWorker() = default;
    void runInference(std::vector<std::vector<Stage2KeypointGroup>> &stage2KeypointGroups,
                      std::vector<std::array<float2, 4>> &stage2Corners,
                      std::vector<cv::Mat> &Hs,
                      const std::vector<std::vector<GpuImageWrapper>> &detectInputs,
                      const std::vector<std::array<cv::Point2d, 4>> &rois);

    ushort2 getModelSize(void) const;
    cudaStream_t getCudaStream(void);
    void setConfidence(const float confidence);

private:
    Timings &m_timing;
    std::unique_ptr<DecoderEngine> m_decodeEngine;
    GridPrior<0, true, true> m_stage2CornerPrior;
    GridPrior<0, true, true> m_stage2GridPrior;
    DecoderSoftmax m_stage2DecoderSoftmax;

    std::vector<ConfidenceFilter<Stage2Keypoint, const tcb::span<const GridPriorValue> &, DecoderPredicate>> m_confidenceFilters;
    Stage2KeypointTrust m_keypointTrust;
    Stage2KeypointGroupTrust m_keypointGroupTrust;
    SuppressAndAverageKeypoints<Stage2Keypoint, Stage2KeypointGroup> m_keypointGrouper;
 
    Stage2Corners m_corners;

    //TODO : graph info for this work
};

template <class MARKER_DICT, size_t GRID_SIZE>
class STagDecoder
{
public:
    STagDecoder(const MARKER_DICT &markerDict,
                const cv::Mat &cameraMatrix,
                const cv::Mat &distCoeffs,
                Timings &timing);
    STagDecoder(const STagDecoder &other) = delete;
    STagDecoder(STagDecoder &&other) noexcept = delete;

    STagDecoder &operator=(const STagDecoder &other) = delete;
    STagDecoder &operator=(STagDecoder &&other) noexcept = delete;

    // precision - what the ONNX model was made for. INT8 needs a model with quantization nodes
    // minConfidence - keypoints with a lower confidence than this are dropped
    void initEngine(const std::string &modelPath,
                    const std::string &onnxModelFilename,
                    const Precision precision,
                    const float minConfidence);

    // Decode tags
    // detectInputs - the full input image, copied to device, as [0][0]. This is the shape the engine
    //        expects. The engine extracts each tag from this one image, so both vectors have size 1.
    //        The number of channels has to match the model
    // rois - vector of corners of tags. Tag corners are in clockwise order from tl->tr->br->bl
    // Returns 2-entry array per tag. Each array entry is 1 pass of the decode (the initial
    // followed by the one after refining corners)
    // validTags - only return these tag IDs. All IDs are valid if it is empty
    std::vector<std::array<DecodedTag<GRID_SIZE>, 2>> decodeTags(
        const std::vector<std::vector<GpuImageWrapper>> &detectInputs,
        const std::vector<std::array<cv::Point2d, 4>> &rois,
        const std::set<int> &validTags);

    virtual ~STagDecoder() = default;

    void setMinGridMatchRatio(const double minGridMatchRatio);
    double getMinGridMatchRatio(void) const;
    ushort2 getModelSize(void) const;
    cudaStream_t getCudaStream(void);

private:
    static constexpr size_t m_maxBatchSize = 3;

    void runInference(std::vector<std::vector<Stage2KeypointGroup>> &stage2KeypointGroups,
                      std::vector<std::array<float2, 4>> &stage2Corners,
                      std::vector<cv::Mat> &Hs,
                      const std::vector<std::vector<GpuImageWrapper>> &detectInputs,
                      const std::vector<std::array<cv::Point2d, 4>> &rois);

    void cpuPostProcess(DecodedTag<GRID_SIZE> &result, 
                        size_t batchNum,
                        const std::vector<Stage2KeypointGroup> &stage2KeypointGroups,
                        const std::array<float2, 4> &stage2Corners,
                        const cv::Mat &Hs,
                        cudaStream_t stream,
                        const std::set<int> &validTags);

    const MARKER_DICT &m_markerDict;
    cv::Mat m_cameraMatrix;
    cv::Mat m_distCoeffs;
    Timings &m_timing;

    std::array<std::unique_ptr<STagDecoderGPUWorker>, m_maxBatchSize> m_gpuWorkers;
    // BS::thread_pool<BS::tp::none> m_threadPool{m_maxBatchSize};
    task_thread_pool::task_thread_pool m_threadPool{m_maxBatchSize};

    double m_minGridMatchRatio = 0.4;
};

template <size_t GRID_SIZE>
using ArucoSTagDecoder = STagDecoder<ArucoMarkerDict<GRID_SIZE>, GRID_SIZE>;
#endif
