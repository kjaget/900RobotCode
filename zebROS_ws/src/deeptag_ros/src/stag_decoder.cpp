#include "deeptag_ros/stag_decoder.h"
#include <algorithm>                  // for min
#include <cmath>                      // for hypot
#include <iostream>                   // for operator<<, basic_ostream, endl
#include <opencv2/core/mat.inl.hpp>   // for _InputOutputArray::_InputOutput...
#include <opencv2/highgui.hpp>        // for waitKey, imshow
#include <opencv2/imgproc.hpp>        // for line, circle, putText
#include <stdexcept>                  // for runtime_error
#include "deeptag_ros/cuda_event_timing.h"        // for Timings
#include "deeptag_ros/engine.h"                   // for Options, doesFileExist, Precision
#include "deeptag_ros/gpu_image_wrapper.h"
#include "deeptag_ros/points_and_ids.h"           // for PointsAndIDs
#include "deeptag_ros/stage2_keypoint_group.h"    // for Stage2KeypointGroup
#include "deeptag_ros/unit_tag_template.h"        // for UnitTagTemplateArucotag
#include "deeptag_ros/warp_perspective_points.h"  // for warpPerspectivePts

// #define DEBUG
#include "deeptag_ros/debug.h"

#ifdef DEBUG
#include <fstream>
#include "deeptag_ros/cuda_utils.h"
static void dump_output(const std::string &filename, const float *dData, size_t size, cudaStream_t stream)
{
    cudaSafeCall(cudaStreamSynchronize(stream));
    auto hData = std::make_unique<float[]>(size);
    cudaSafeCall(cudaMemcpy(hData.get(), dData, size * sizeof(float), cudaMemcpyDeviceToHost));
    std::ofstream os(filename);
    for (size_t i = 0; i < size; i++)
    {
        os << i << ", " << hData[i] << std::endl;
    }
}
#endif

STagDecoderGPUWorker::STagDecoderGPUWorker(const std::string &modelPath,
                                           const std::string &onnxModelFilename,
                                           const int32_t batchSize,
                                           const Precision precision,
                                           const float minConfidence,
                                           Timings &timing)
    : m_timing{timing}
    , m_confidenceFilters{static_cast<size_t>(batchSize)}
    , m_corners{batchSize}
{
    if (const std::string onnxModelPath = modelPath + "/" + onnxModelFilename;
        !Util::doesFileExist(onnxModelPath))
    {
        throw std::runtime_error("Error: Unable to find ONNX model file at path: " + onnxModelPath);
    }
    // Specify our GPU inference configuration options
    Options decodeOptions;
    // Specify what precision to use for inference
    // FP16 is approximately twice as fast as FP32.
    decodeOptions.precision = precision;
    // If using INT8 precision, must specify path to directory containing calibration data.
    decodeOptions.calibrationDataDirectoryPath = "/home/ubuntu";
    // If the model does not support dynamic batch size, then the below two parameters must be set to 1.
    // Specify the batch size to optimize for.
    decodeOptions.optBatchSize = batchSize;
    // Specify the maximum batch size we plan on running.
    decodeOptions.maxBatchSize = batchSize;
    m_decodeEngine = std::make_unique<DecoderEngine>(decodeOptions);
    // Build the onnx model into a TensorRT engine file.
    if (!m_decodeEngine->build(modelPath, onnxModelFilename))
    {
        throw std::runtime_error("Unable to build TRT engine.");
    }
    // Load the TensorRT engine file from disk
    if (!m_decodeEngine->loadNetwork())
    {
        throw std::runtime_error("Unable to load TRT engine.");
    }

    setConfidence(minConfidence);
}

void STagDecoderGPUWorker::runInference(std::vector<std::vector<Stage2KeypointGroup>> &stage2KeypointGroups,
                                        std::vector<std::array<float2, 4>> &stage2Corners,
                                        std::vector<cv::Mat> &Hs,
                                        const std::vector<std::vector<GpuImageWrapper>> &detectInputs,
                                        const std::vector<std::array<cv::Point2d, 4>> &rois)
{
    // Run a batch of results in one inference pass
    ScopedEventTiming t(m_timing, "sTagDecoder_runInference", m_decodeEngine->getCudaStream());
    m_timing.start("setROIs", m_decodeEngine->getCudaStream());
#ifdef DEBUG
    printPoints("rois[0]", rois[0]);
    std::cout << "rois.size() = " << rois.size() << std::endl;
#endif
    m_decodeEngine->setROIs(rois);
    m_timing.end("setROIs");

    m_timing.start("decode_runInference", m_decodeEngine->getCudaStream());
    bool buffersResized;
    if (!m_decodeEngine->runInference(detectInputs, buffersResized, rois.size()))
    {
        throw std::runtime_error("Could not run decode inference.");
    }
    m_timing.end("decode_runInference");

#ifdef DEBUG
    // Debug raw model output
    for (size_t roiNum = 0; roiNum < rois.size(); roiNum++)
    {
        std::string fname = "stage2_softmax_" + std::to_string(roiNum) + ".csv";
        dump_output(fname, m_decodeEngine->getBufferByName("confidences_pred", roiNum), 32 * 32 * 3, m_decodeEngine->getCudaStream());
        fname = "locations_pred_" + std::to_string(roiNum) + ".csv";
        dump_output(fname, m_decodeEngine->getBufferByName("locations_pred", roiNum), 32 * 32 * 2, m_decodeEngine->getCudaStream());
        fname = "corners_locations_pred_" + std::to_string(roiNum) + ".csv";
        dump_output(fname, m_decodeEngine->getBufferByName("corner_locations_pred", roiNum), 2 * 2 * 2, m_decodeEngine->getCudaStream());
    }
#endif

    // Priors are the same for each batch # in the output, generate
    // them just once here
    m_timing.start("decode_corner_priors", m_decodeEngine->getCudaStream());
    // model input size and image size are the same
    // Divide x&y by 128 to get a 2x2 grid giving four corner points
    // of the outer black border of the tag
    m_stage2CornerPrior.generate(getModelSize(), 128, getModelSize(), {}, m_decodeEngine->getCudaStream());
    m_timing.end("decode_corner_priors");

    // Grid priors create a 32x32 grid of anchor points for keypoint detection
    // Each has an associated offset from the anchor point along with a class confidence
    // (background or foreground black or white)
    m_timing.start("decode_grid_priors", m_decodeEngine->getCudaStream());
    m_stage2GridPrior.generate(getModelSize(), 8, getModelSize(), {}, m_decodeEngine->getCudaStream());
    m_timing.end("decode_grid_priors");

    m_corners.copyAsync(m_decodeEngine->getBufferByName("corner_locations_pred", 0),
                        m_decodeEngine->getCudaStream());

    for (size_t batchIdx = 0; batchIdx < rois.size(); batchIdx++)
    {
        // TODO - consider a cudagraph capturing the softmax - > keypoint detect -> trust 
        // graph. Would require a separate softmax and trust for each batch output since the buffers
        // are different for each.

        // Run softmax on the keypoint grid output, giving a confidence for
        // each keypoint being a black or white corner. We drop any keypoints
        // which are part of the background class.
        m_timing.start("decode_softmax", m_decodeEngine->getCudaStream());
        m_stage2DecoderSoftmax.compute(m_decodeEngine->getBufferByName("confidences_pred", batchIdx),
                                       32 * 32,
                                       m_decodeEngine->getCudaStream());
        m_timing.end("decode_softmax");
#ifdef DEBUG
        std::string fname = "stage2_softmax_computed_" + std::to_string(batchIdx) + ".csv";
        const auto softmaxOutput = m_stage2DecoderSoftmax.getOutput();
        dump_output(fname, softmaxOutput.data(), softmaxOutput.size(), m_decodeEngine->getCudaStream());
#endif
        
        // Grab keypoint coordinates by applying offsets to the grid anchor points
        // Filter out keypoints with low confidence
        m_timing.start("decode_keypoint_detect", m_decodeEngine->getCudaStream());
        m_confidenceFilters[batchIdx].detect({m_stage2DecoderSoftmax.getOutput().data(),
                                            m_decodeEngine->getBufferByName("locations_pred", batchIdx),
                                            nullptr /* not used */},
                                           m_stage2GridPrior.getOutput(),
                                           0.05f,             // centerVariance - defined when training model so not configurable
                                           0.0f,              // sizeVariance - not used for keypoints
                                           m_decodeEngine->getCudaStream(),
                                           buffersResized);
        m_timing.end("decode_keypoint_detect");

        m_timing.start("decode_trust", m_decodeEngine->getCudaStream());
        const bool trustFlag = m_keypointTrust.check(m_confidenceFilters[batchIdx].getOutput(), m_decodeEngine->getCudaStream());
        m_timing.end("decode_trust");

#ifdef DEBUG
        std::cout << " batchIdx = " << batchIdx << " trustFlag = " << (int)trustFlag << std::endl;
#endif
        stage2KeypointGroups.emplace_back();
        Hs.emplace_back(m_decodeEngine->getH(batchIdx));
        if (batchIdx == 0)
        {
            const auto batchSize = m_corners.getBatchSize();
            stage2Corners.resize(stage2Corners.size() + batchSize);
            auto stage2CornersSpan = tcb::span<std::array<float2, 4>>(&stage2Corners[stage2Corners.size() - batchSize], batchSize);
            m_timing.start("m_corners_compute", m_decodeEngine->getCudaStream());
            m_corners.compute(stage2CornersSpan,
                              m_stage2CornerPrior.getHostOutput(),
                              0.05f); // centerVariance - defined when training model so not configurable
            m_timing.end("m_corners_compute");
            // TODO : check if corners form convex quadrilateral
        }
        if (trustFlag)
        {
            // Group nearby keypoints by taking the average of their locations weighted by confidence
            // TODO : sigma should be configurable
            m_timing.start("decode_keypoint_group", m_decodeEngine->getCudaStream());
            m_keypointGrouper.compute(m_confidenceFilters[batchIdx].getOutput(), 12, 0.0, m_decodeEngine->getCudaStream());
            m_timing.end("decode_keypoint_group");

            // Make sure there are enough valid keypoints to do anything with
            // And make sure there are enough white blocks to be a reasonable 
            // approximation of a valid tag
            // Note, still need a later check after assigning keypoints to ground truth
            // keypoint locations to make sure there aren't too many background points
            // associated with ground truth keypoints
            m_timing.start("decode_keypoint_group_trust", m_decodeEngine->getCudaStream());
            const tcb::span<const Stage2KeypointGroup> hStage2KeypointGroup = m_keypointGrouper.getOutput();
            const bool groupTrustFlag = m_keypointGroupTrust.check(hStage2KeypointGroup, 0.6f, 0.6f);
            m_timing.end("decode_keypoint_group_trust");
#ifdef DEBUG
            std::cout << " batchIdx = " << batchIdx << " groupTrustFlag = " << (int)groupTrustFlag << std::endl;
#endif
            if (groupTrustFlag)
            {
                // Grab the host outputs of each of the above operations
                m_timing.start("decode_keypoint_group_out", m_decodeEngine->getCudaStream());
                for (const auto &k : hStage2KeypointGroup)
                {
                    stage2KeypointGroups.back().emplace_back(k);
                }
                m_timing.end("decode_keypoint_group_out");
            }
        }
    }
}


ushort2 STagDecoderGPUWorker::getModelSize(void) const
{
    const auto inputDim = m_decodeEngine->getInputDims()[0];
    return ushort2{static_cast<ushort>(inputDim.d[2]), static_cast<ushort>(inputDim.d[3])};
}

cudaStream_t STagDecoderGPUWorker::getCudaStream(void)
{
    return m_decodeEngine->getCudaStream();
}

void STagDecoderGPUWorker::setConfidence(const float confidence)
{
    for (auto &cf : m_confidenceFilters)
    {
        cf.withConfidence(confidence);
    }
}

template <class MARKER_DICT, size_t GRID_SIZE>
STagDecoder<MARKER_DICT, GRID_SIZE>::STagDecoder(const MARKER_DICT &markerDict,
                                                 const cv::Mat &cameraMatrix,
                                                 const cv::Mat &distCoeffs,
                                                 Timings &timing)
    : m_markerDict(markerDict)
    , m_cameraMatrix{cameraMatrix}
    , m_distCoeffs{distCoeffs}
    , m_timing{timing}
{
}

template <class MARKER_DICT, size_t GRID_SIZE>
void STagDecoder<MARKER_DICT, GRID_SIZE>::initEngine(const std::string &modelPath,
                                                     const std::string &onnxModelFilename,
                                                     const Precision precision,
                                                     const float minConfidence)
{
    for (size_t i = 0; i < m_maxBatchSize; i++)
    {
        m_gpuWorkers[i] = std::make_unique<STagDecoderGPUWorker>(modelPath, onnxModelFilename, i + 1, precision, minConfidence, m_timing);
    }
}

// Run 1 batch of inference.
// Batch size is inferred from rois.size()
// append results to vector of Stage2Keypoint vectors, 1 per input RoI
// and the corresponding corners vector of Stage2Keypoint vectors, 1 per input RoI 
// Note : these accmulate values over each batch of the input, so the caller
// is responsible for clearing them if needed.
// (although TODO : those might be duplicates of data in the KeyPoints)
// TODO : is this 1 line function really needed?
template <class MARKER_DICT, size_t GRID_SIZE>
void STagDecoder<MARKER_DICT, GRID_SIZE>::runInference(std::vector<std::vector<Stage2KeypointGroup>> &stage2KeypointGroups,
                                                       std::vector<std::array<float2, 4>> &stage2Corners,
                                                       std::vector<cv::Mat> &Hs,
                                                       const std::vector<std::vector<GpuImageWrapper>> &detectInputs,
                                                       const std::vector<std::array<cv::Point2d, 4>> &rois)
{
    m_gpuWorkers[rois.size() - 1]->runInference(stage2KeypointGroups, stage2Corners, Hs, detectInputs, rois);
}

// TODOs
//  - only run pass 2 on tags which pass a reasonable-ness test in pass 1
//      not enough total foreground points - never seems to trigger, even on bad tags we get
//         enough (wrong) keypoints with high confidence
//      too many background points assigned to tag keypoints?
//                     white foreground points in border region?
//  - simplify assigning predicted points to tag ground truth coords
//      do an optimal assignment pass on them?
//      with distance threshold
//      maybe pre-generate distance on GPU - would require unit tags copied to GPU memory
// Verify all ids in a group are the same
// - config values for min area, hamming distance, add more here :
// - consider a cudagraph capturing the softmax - > keypoint detect -> trust graph
//      would require a separate softmax and trust for each batch output since the buffers
//      are different for each.
// - find out optimal batch size - at some point the avg time/result will level out
//      1, 2, 3 show useful speedups. 4 is very likely not that big of an improvement
// - if that optimal size is low enough, create separate engines for each size and set them to use cudaGraphs
//   along with separate optmiization profiles for each size.  I'm hoping the number is like 2 or 3, meaning the
//   size doesn't explode the number of engines we need.
// - confirm corner coords aren't adjusted for camera distortion
// - pipeline inference of tag i+1 with cpu post proc of tag i (or s/tag/batch/g)

template <class MARKER_DICT, size_t GRID_SIZE>
void STagDecoder<MARKER_DICT, GRID_SIZE>::cpuPostProcess(DecodedTag<GRID_SIZE> &result, 
                                                         size_t batchNum,
                                                         const std::vector<Stage2KeypointGroup> &stage2KeypointGroups,
                                                         const std::array<float2, 4> &stage2Corners,
                                                         const cv::Mat &Hs,
                                                         cudaStream_t stream,
                                                         const std::set<int> &validTags)
{
    result.m_HCrop = Hs;
    // This will check if trust from runInference is valid?
    result.m_isValid = !stage2KeypointGroups.empty();
    if (!result.m_isValid)
    {
        result.m_tagId = -1;
        return;
    }

    m_timing.start("decode_matchfinegrid_" + std::to_string(batchNum), stream);
    double matchRatio = 0;
    constexpr auto FINE_GRID_SIZE = MARKER_DICT::getGridSize() + 2;
    PointsAndIDs <FINE_GRID_SIZE> orderedFineGridPointsIds;
    // Assign the points detected in the crop to actual grid
    // points in the proposed tag. This is done by matching the
    // detected keypoints to the nearest grid points in the tag
    m_markerDict.getUnitTagTemplate().matchFineGrid(matchRatio,
                                                    orderedFineGridPointsIds,
                                                    stage2KeypointGroups,
                                                    Hs,
                                                    stage2Corners,
                                                    m_cameraMatrix,
                                                    m_distCoeffs,
                                                    m_timing,
                                                    stream);
    m_timing.end("decode_matchfinegrid_" + std::to_string(batchNum));

    int hammingDist = 2; // TODO - configurable, dynamic reconfig potential

    // If too few white keypoints are assigned to the tag, there's no way it is
    // going to decode to valid tag id.  Filter it out now
    // Wrong and unidentified bits which the ID matching accepts might be white
    size_t minTagOnes;
    size_t maxTagOnes;

    m_markerDict.getMinMaxOnesCount(minTagOnes, maxTagOnes);
    const auto ones_count = std::ranges::count_if(orderedFineGridPointsIds.m_id, [](const int i) { return i == 1; });
    const auto unknown_count = std::ranges::count_if(orderedFineGridPointsIds.m_id, [](const int i) { return i < 0; });
    const auto max_ones_count = ones_count + hammingDist + std::min<std::ptrdiff_t>(unknown_count, MARKER_DICT::getMaxUnknownBits());
    if (max_ones_count < static_cast<std::ptrdiff_t>(minTagOnes))
    {
        result.m_isValid = false;
        result.m_tagId = -1;
        return;
    }
#ifdef DEBUG
    std::cout << "batchNum = " << batchNum << " matchRatio = " << matchRatio << " m_minGridMatchRatio " << m_minGridMatchRatio << std::endl;
#endif
    if (matchRatio > m_minGridMatchRatio)
    {
        // Adjust the corners of the tag using the difference between the tag keypoints and the
        // ideal keypoints in the tag template. Use this roi as the input to the 2nd pass
        // of inference and decoding.
        m_timing.start("decode_updatecornersinimage_" + std::to_string(batchNum), stream);
        result.m_roi = m_markerDict.getUnitTagTemplate().updateCornersInImage(orderedFineGridPointsIds,
                                                                              Hs,
                                                                              m_cameraMatrix,
                                                                              m_distCoeffs);
        m_timing.end("decode_updatecornersinimage_" + std::to_string(batchNum));

        m_timing.start("decode_getmainindex_" + std::to_string(batchNum), stream);

        // Decode tag bits into a tagID and binaryID
        // Main index is the rotation of the tag (in 90* increments), e.g. 0 is upright, 1 is 90* clockwise, etc.
        m_markerDict.getMainIdx(result.m_mainIdx,
                                result.m_tagId,
                                result.m_binaryId,
                                orderedFineGridPointsIds.m_id,
                                hammingDist,
                                validTags);
        m_timing.end("decode_getmainindex_" + std::to_string(batchNum));

        m_timing.start("decode_reorderpointswithmainidx_" + std::to_string(batchNum), stream);
        m_markerDict.getUnitTagTemplate().reorderPointsWithMainIdx(result.m_keypointsWithIds, // [re] orderedFineGridPointsIds
                                                                   result.m_mainIdx,
                                                                   orderedFineGridPointsIds);
        warpPerspectivePts(result.m_HCrop.inv(), result.m_keypointsWithIds.m_point);
        m_timing.end("decode_reorderpointswithmainidx_" + std::to_string(batchNum));
#ifdef DEBUG
        std::cout << "mainIdx = " << result.m_mainIdx << " tagId = " << result.m_tagId << std::endl;
        std::cout << "orderedFineGripPointsIds" << std::endl
                    << orderedFineGridPointsIds << std::endl;
        std::cout << "result.m_keypointsWithIds.m_point" << std::endl
                    << result.m_keypointsWithIds << std::endl;
        for (const auto &kg : stage2KeypointGroups)
        {
            std::cout << kg << std::endl;
        }
        for (const auto &c : stage2Corners)
        {
            std::cout << c.x << " " << c.y << std::endl;
        }
#endif
    }
    else
    {
        result.m_isValid = false;
        result.m_tagId = -1;
    }
}


// Run tag decoding on a set of tag proprosals from the input image.  The input
// image is expected to be in GPU memory, with the number of channels the model needs.
// roi is a vector of 4 points defining the corners of the tag in the image
template <class MARKER_DICT, size_t GRID_SIZE>
std::vector<std::array<DecodedTag<GRID_SIZE>, 2>> STagDecoder<MARKER_DICT, GRID_SIZE>::decodeTags(const std::vector<std::vector<GpuImageWrapper>> &detectInputs,
                                                                                                  const std::vector<std::array<cv::Point2d, 4>> &rois,
                                                                                                  const std::set<int> &validTags)
{
    ScopedEventTiming t(m_timing, "sTagDecoder_detectTags", m_gpuWorkers[0]->getCudaStream());

    // Outputs of model inference on the extracted rois
    std::vector<std::vector<Stage2KeypointGroup>> stage2KeypointGroups;
    std::vector<std::array<float2, 4>> stage2Corners;
    std::vector<cv::Mat> Hs;

    // Decoded tag info. 2 iterations per tag to refine corners
    std::vector<std::array<DecodedTag<GRID_SIZE>, 2>> ret{rois.size()};

    // Run two iteration of decoding. The first uses the tag corners generated
    // by the tag detector.  The second iteration refines each tag's corners
    // using the difference between the detected tag keypoints and the 
    // tag template keypoints.  The tag template keypoints are the ideal
    // locations of the tag keypoints in a perfect tag detection.

    // Ideas for filters - too many background points assigned to tag keypoints

    // TODO - simplify assigning predicted points to tag ground truth coords
    //        do an optimal assignment pass on them?

    // TODO keypoint group rewrite using cub:: 
    // TODO - config values for min area, hamming distance, add more here :

    // The thread pool discards exceptions from detached tasks, which would
    // otherwise leave a failed tag marked as valid
    auto postProcess = [this, &validTags](DecodedTag<GRID_SIZE> &result,
                                          size_t batchNum,
                                          const std::vector<Stage2KeypointGroup> &keypointGroups,
                                          const std::array<float2, 4> &corners,
                                          const cv::Mat &H,
                                          cudaStream_t stream)
    {
        try
        {
            cpuPostProcess(result, batchNum, keypointGroups, corners, H, stream, validTags);
        }
        catch (const std::exception &e)
        {
            result.m_isValid = false;
            result.m_tagId = -1;
            std::cerr << "cpuPostProcess failed : " << e.what() << std::endl;
        }
    };

    for (size_t batchStart = 0; batchStart < rois.size(); batchStart += m_maxBatchSize)
    {
        stage2KeypointGroups.clear();
        stage2Corners.clear();
        Hs.clear();
        const size_t thisBatchSize = std::min(rois.size() - batchStart, m_maxBatchSize);
        
        // TODO : make this a span instead
        std::vector<std::array<cv::Point2d, 4>> thisRois(rois.begin() + batchStart, rois.begin() + batchStart + thisBatchSize);
        runInference(stage2KeypointGroups, stage2Corners, Hs, detectInputs, thisRois);

        for (size_t ii = 0; ii < thisBatchSize; ii++)
        {
            m_threadPool.submit_detach(
                [this, ii, batchStart, thisBatchSize, &ret, &stage2KeypointGroups, &stage2Corners, &Hs, &postProcess](int value)
                {
                    postProcess(ret[batchStart + ii][0],
                                ii,
                                stage2KeypointGroups[ii],
                                stage2Corners[ii],
                                Hs[ii],
                                m_gpuWorkers[thisBatchSize - 1]->getCudaStream());
                }, 0
            );
        } // loop over tags in batch
        m_threadPool.wait_for_tasks();
    } // loop over batch in batches

    // Iteration 2 : use the refined corners from iteration 1 to run inference
    // Do not re-run inference on tags which failed in iteration 1
    std::vector<std::array<cv::Point2d, 4>> thisRois;
    size_t jj = 0;
    while (jj < ret.size())
    {
        stage2KeypointGroups.clear();
        stage2Corners.clear();
        Hs.clear();
        thisRois.clear();
        // Batch up to m_maxBatchSize tags for inference, using only 
        // tags which passed the first iteration validation
        const size_t batchStart = jj;
        while ((jj < ret.size()) && (thisRois.size() < m_maxBatchSize))
        {
            if (ret[jj][0].m_isValid)
            {
                thisRois.push_back(ret[jj][0].m_roi);
            }
            else
            {
                ret[jj][1].m_isValid = false;
                ret[jj][1].m_tagId = -1;
                ret[jj][1].m_HCrop = ret[jj][0].m_HCrop;
            }
            jj += 1;
        }
        // If there are any tags to process, run inference and cpu post process
        // on them.
        if (!thisRois.empty())
        {
            runInference(stage2KeypointGroups, stage2Corners, Hs, detectInputs, thisRois);
            size_t inferenceResult = 0;
            for (size_t ii = batchStart; (ii < jj); ii++)
            {
                if (ret[ii][0].m_isValid)
                {
                    m_threadPool.submit_detach(
                        [this, ii, inferenceResult, &ret, &stage2KeypointGroups, &stage2Corners, &Hs, thisRois, &postProcess](int value)
                        {
                            postProcess(ret[ii][1],
                                        inferenceResult,
                                        stage2KeypointGroups[inferenceResult],
                                        stage2Corners[inferenceResult],
                                        Hs[inferenceResult],
                                        m_gpuWorkers[thisRois.size() - 1]->getCudaStream());
                        }, 0
                    );
                    inferenceResult += 1;
                }
            }
            m_threadPool.wait_for_tasks();
        }
    } // loop over all tags

    for (auto &passes : ret)
    {
        keepFirstPassTag(passes);
    }

    return ret;
}

template <class MARKER_DICT, size_t GRID_SIZE>
void STagDecoder<MARKER_DICT, GRID_SIZE>::setMinGridMatchRatio(const double minGridMatchRatio)
{
    m_minGridMatchRatio = minGridMatchRatio;
}
template <class MARKER_DICT, size_t GRID_SIZE>
double STagDecoder<MARKER_DICT, GRID_SIZE>::getMinGridMatchRatio(void) const
{
    return m_minGridMatchRatio;
}

template <class MARKER_DICT, size_t GRID_SIZE>
ushort2 STagDecoder<MARKER_DICT, GRID_SIZE>::getModelSize(void) const
{
    return m_gpuWorkers[0]->getModelSize();
}

template <class MARKER_DICT, size_t GRID_SIZE>
cudaStream_t STagDecoder<MARKER_DICT, GRID_SIZE>::getCudaStream(void)
{
    return m_gpuWorkers[0]->getCudaStream();
}

#include "deeptag_ros/marker_dict.h"
template class STagDecoder<ArucoMarkerDict<4>, 4>;
template class STagDecoder<ArucoMarkerDict<5>, 5>;
template class STagDecoder<ArucoMarkerDict<6>, 6>;