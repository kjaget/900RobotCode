#ifndef TAG_FINDER_ENGINE_INC__
#define TAG_FINDER_ENGINE_INC__

#include <vector>

#include "deeptag_ros/decoder_engine.h" // for DecoderEngineCalibrator
#include "deeptag_ros/engine.h"

// Runs the network of TagFinder
// It's never quantized here, so any calibrator will do. Sharing the decoder's means there's no need to compile Engine for another one
class TagFinderEngine : public Engine<DecoderEngineCalibrator>
{
public:
    explicit TagFinderEngine(const Options &options);

private:
    nvinfer1::Dims inputDimsFromInputImage(const GpuImageView &batchInput, const nvinfer1::Dims &modelInputDims) override;
    void blobFromGpuImages(const std::vector<GpuImageView> &batchInput, size_t bufferIdx) override;

    const void *m_clearedBuffer{nullptr}; // the input buffer which already has zeros where the image doesn't reach
};

#endif
