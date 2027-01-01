#include "deeptag_ros/tag_finder.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <cuda_runtime.h>

#include "deeptag_ros/cuda_utils.h" // for cudaSafeCall
#include "deeptag_ros/tag_finder_engine.h"

// These match network/tag_finder.py
static constexpr size_t SIZE_MULTIPLE = 64;
static constexpr size_t STRIDE = 8; // pixels per cell of the output
static constexpr float OFFSET_SCALE = 16.f; // pixels per unit of the offsets
// Channels of the output
static constexpr size_t SCORE = 0;
static constexpr size_t DIAGONAL = 1; // > 0 if the second of the outlines is the one to use
static constexpr size_t OFFSETS = 2; // 2 outlines x 4 corners x (x, y)
static constexpr size_t LOG_ERRORS = 18; // 2 outlines x 4 corners
static constexpr size_t NUM_OUTPUTS = 26;

static constexpr size_t roundUp(const size_t size)
{
    return (size + SIZE_MULTIPLE - 1) / SIZE_MULTIPLE * SIZE_MULTIPLE;
}

TagFinderEngine::TagFinderEngine(const Options &options)
    : Engine(options)
{
    setUseCudaGraph(true);
}

nvinfer1::Dims TagFinderEngine::inputDimsFromInputImage(const GpuImageView &image, const nvinfer1::Dims &modelInputDims)
{
    if (image.channels != 1)
    {
        throw std::runtime_error("The tag finder needs a gray image, this one has " + std::to_string(image.channels) + " channels");
    }
    if ((roundUp(image.rows) != static_cast<size_t>(modelInputDims.d[2])) || (roundUp(image.cols) != static_cast<size_t>(modelInputDims.d[3])))
    {
        throw std::runtime_error("The tag finder's model is for images of up to " + std::to_string(modelInputDims.d[3]) + "x" + std::to_string(modelInputDims.d[2]) +
                                 ", this one is " + std::to_string(image.cols) + "x" + std::to_string(image.rows));
    }
    return modelInputDims;
}

void TagFinderEngine::blobFromGpuImages(const std::vector<GpuImageView> &batchInput, const size_t bufferIdx)
{
    const auto &image = batchInput[0];
    const size_t height = m_inputDims[bufferIdx].d[2];
    const size_t width = m_inputDims[bufferIdx].d[3];
    void *const buffer = m_buffers[bufferIdx];
    if (m_clearedBuffer != buffer)
    {
        // Images are always the same size, so nothing overwrites the padding
        cudaSafeCall(cudaMemsetAsync(buffer, 0, width * height, getCudaStream()));
        m_clearedBuffer = buffer;
    }
    cudaSafeCall(cudaMemcpy2DAsync(buffer, width, image.data, image.cols, image.cols, image.rows, cudaMemcpyDeviceToDevice, getCudaStream()));
}

TagFinder::TagFinder(const std::string &modelPath, const size_t imageWidth, const size_t imageHeight, const float minScore)
    : m_imageWidth{imageWidth}
    , m_imageHeight{imageHeight}
    , m_columns{roundUp(imageWidth) / STRIDE}
    , m_minScore{minScore}
{
    const std::string onnxModelFilename = "tag_finder_" + std::to_string(roundUp(imageWidth)) + "x" + std::to_string(roundUp(imageHeight)) + ".onnx";
    Options options;
#if NV_TENSORRT_MAJOR >= 11
    // This means using the ONNX file as it is. That's FP16 already, other than the outputs
    options.precision = Precision::FP32;
#else
    options.precision = Precision::FP16;
#endif
    options.optBatchSize = 1;
    options.maxBatchSize = 1;
    m_engine = std::make_unique<TagFinderEngine>(options);
    if (!m_engine->build(modelPath, onnxModelFilename))
    {
        throw std::runtime_error("Unable to build the TRT engine of " + onnxModelFilename);
    }
    if (!m_engine->loadNetwork())
    {
        throw std::runtime_error("Unable to load the TRT engine of " + onnxModelFilename);
    }
}

TagFinder::~TagFinder()
{
    // Nothing useful to do if these fail
    cudaFreeHost(m_hostTags);
    cudaFreeHost(m_hostCells);
}

const std::vector<TagOutline> &TagFinder::find(const GpuImageView &image)
{
    if ((image.cols != m_imageWidth) || (image.rows != m_imageHeight))
    {
        throw std::runtime_error("The tag finder was set up for " + std::to_string(m_imageWidth) + "x" + std::to_string(m_imageHeight) +
                                 " images, this one is " + std::to_string(image.cols) + "x" + std::to_string(image.rows));
    }
    bool buffersResized;
    if (!m_engine->runInference({{image}}, buffersResized))
    {
        throw std::runtime_error("Could not run the tag finder");
    }
    if (!m_hostTags)
    {
        const auto dims = m_engine->getContextDim("tags");
        if ((dims.nbDims != 3) || (dims.d[1] != static_cast<int64_t>(NUM_OUTPUTS)))
        {
            throw std::runtime_error("The tag finder's model doesn't have the expected outputs");
        }
        m_maxTags = dims.d[2];
        cudaSafeCall(cudaMallocHost(reinterpret_cast<void **>(&m_hostTags), NUM_OUTPUTS * m_maxTags * sizeof(float)));
        cudaSafeCall(cudaMallocHost(reinterpret_cast<void **>(&m_hostCells), m_maxTags * sizeof(int32_t)));
    }
    const auto stream = m_engine->getCudaStream();
    cudaSafeCall(cudaMemcpyAsync(m_hostTags, m_engine->getBufferByName("tags"), NUM_OUTPUTS * m_maxTags * sizeof(float), cudaMemcpyDeviceToHost, stream));
    cudaSafeCall(cudaMemcpyAsync(m_hostCells, m_engine->getBufferByName("cells"), m_maxTags * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    cudaSafeCall(cudaStreamSynchronize(stream));

    getOutlines(m_outlines, m_hostTags, m_hostCells, m_maxTags, m_columns, m_minScore);
    return m_outlines;
}

// The same as find_tags in network/tag_finder.py
void TagFinder::getOutlines(std::vector<TagOutline> &outlines, const float *tags, const int32_t *cells, const size_t maxTags, const size_t columns, const float minScore)
{
    outlines.clear();
    std::vector<std::pair<cv::Point2d, double>> found; // middle and size of each outline
    for (size_t i = 0; i < maxTags; i++)
    {
        const auto output = [&](const size_t channel) { return tags[channel * maxTags + i]; };
        const float score = 1.f / (1.f + std::exp(-output(SCORE)));
        if (score < minScore)
        {
            break; // They are sorted by score
        }
        const double centerX = (cells[i] % columns) * STRIDE + (STRIDE - 1) / 2.;
        const double centerY = (cells[i] / columns) * STRIDE + (STRIDE - 1) / 2.;
        const size_t which = (output(DIAGONAL) > 0.f) ? 1 : 0;

        TagOutline outline;
        outline.m_score = score;
        cv::Point2d middle{0, 0};
        for (size_t c = 0; c < 4; c++)
        {
            const size_t channel = OFFSETS + which * 8 + c * 2;
            outline.m_corners[c] = {centerX + output(channel) * OFFSET_SCALE, centerY + output(channel + 1) * OFFSET_SCALE};
            middle += outline.m_corners[c] / 4.;
        }
        double size = 0;
        for (size_t c = 0; c < 4; c++)
        {
            size += cv::norm(outline.m_corners[c] - outline.m_corners[(c + 1) % 4]) / 4.;
        }
        // The middle of a large tag covers many cells, and can have more than 1 peak. Actual tags don't overlap
        if (std::any_of(found.cbegin(), found.cend(), [&](const auto &other)
                        { return cv::norm(middle - other.first) < 0.5 * std::max(size, other.second); }))
        {
            continue;
        }
        for (size_t c = 0; c < 4; c++)
        {
            outline.m_errors[c] = std::exp(output(LOG_ERRORS + which * 4 + c)) * static_cast<float>(size);
        }
        found.emplace_back(middle, size);
        outlines.push_back(outline);
    }
}
