#ifndef DECODER_ENGINE_INC__
#define DECODER_ENGINE_INC__

#include "deeptag_ros/span.hpp"

#include "deeptag_ros/decoder_preprocess.h"
#include "deeptag_ros/engine.h"
#include "deeptag_ros/homography.h"

#if NV_TENSORRT_MAJOR < 11
class DecoderEngineCalibrator : public Int8EntropyCalibrator2
{
public:
    DecoderEngineCalibrator(int32_t batchSize,
                            int32_t inputW,
                            int32_t inputH,
                            cudaStream_t stream,
                            const std::string &calibDataDirPath,
                            const std::string &calibTableName,
                            const std::string &inputBlobName,
                            bool readCache = true);
    DecoderEngineCalibrator(const DecoderEngineCalibrator &other) = delete;
    DecoderEngineCalibrator(DecoderEngineCalibrator &&other) noexcept = delete;

    DecoderEngineCalibrator &operator=(const DecoderEngineCalibrator &other) = delete;
    DecoderEngineCalibrator &operator=(DecoderEngineCalibrator &&other) noexcept = delete;
    ~DecoderEngineCalibrator() override = default;
private:
    void blobFromGpuImages(const std::vector<GpuImageView>& batchInput) override;
};
#else
class DecoderEngineCalibrator : public Int8EntropyCalibrator2 {};
#endif

class DecoderEngine : public Engine<DecoderEngineCalibrator>
{
public:
    explicit DecoderEngine(const Options& options);

    DecoderEngine(const DecoderEngine &other) = delete;
    DecoderEngine(DecoderEngine &&other) noexcept = delete;

    DecoderEngine &operator=(const DecoderEngine &other) = delete;
    DecoderEngine &operator=(DecoderEngine &&other) noexcept = delete;

    ~DecoderEngine() override = default;


    void setROIs(const tcb::span<const std::array<cv::Point2d, 4>> &rois);
    cv::Mat getH(const size_t idx) const;

private:
    nvinfer1::Dims inputDimsFromInputImage(const GpuImageView& batchInput, const nvinfer1::Dims &modelInputDims) override;
    void blobFromGpuImages(const std::vector<GpuImageView>& batchInput, size_t bufferIdx) override;

    std::vector<std::array<cv::Point2d, 4>> m_rois; // regions of interest of the stage 1 image to decode as tags in this batch

    std::vector<Homography> m_Hs; // maps the original image to each crop
};
#endif
