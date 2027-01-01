#ifndef TAG_FINDER_INC__
#define TAG_FINDER_INC__

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core/types.hpp>

#include "deeptag_ros/gpu_image_view.h"

class TagFinderEngine;

// The outline of something which looks like a tag
struct TagOutline
{
    // Of the black border, clockwise in the image. Integers are the centers of pixels.
    // Any of the corners of the tag can be the first one, the decoder works out which it is
    std::array<cv::Point2d, 4> m_corners;
    // How far off each of the corners is expected to be, in pixels
    std::array<float, 4> m_errors;
    // How sure the network is that it's a tag, 0..1
    float m_score;
};

// Finds the outlines of tags in a whole image using a neural net. STagDecoder then reads what's inside of them.
// The network is trained in the deeptag-pytorch repo, and exported from there with train/export_tag_finder.py.
// The ONNX file is for one image size, and includes picking the cells of the output with the best scores.
class TagFinder
{
public:
    // Builds the TensorRT engine if there isn't one yet, which takes a while.
    // modelPath - directory with the tag_finder_<width>x<height>.onnx files. Width and height are those of
    //             the camera's images, rounded up to a multiple of 64
    TagFinder(const std::string &modelPath, size_t imageWidth, size_t imageHeight, float minScore = 0.3f);
    TagFinder(const TagFinder &other) = delete;
    TagFinder(TagFinder &&other) noexcept = delete;

    TagFinder &operator=(const TagFinder &other) = delete;
    TagFinder &operator=(TagFinder &&other) noexcept = delete;
    ~TagFinder();

    // image - gray, with the size passed to the constructor
    // Returns the outlines with the best ones first
    const std::vector<TagOutline> &find(const GpuImageView &image);

    void setMinScore(const float minScore) { m_minScore = minScore; }
    float getMinScore(void) const { return m_minScore; }

    // Turns the network's output into outlines. tags is channels x maxTags, cells is maxTags long
    static void getOutlines(std::vector<TagOutline> &outlines, const float *tags, const int32_t *cells, size_t maxTags, size_t columns, float minScore);

private:
    std::unique_ptr<TagFinderEngine> m_engine;
    const size_t m_imageWidth;
    const size_t m_imageHeight;
    size_t m_columns{0}; // cells in each row of the output
    size_t m_maxTags{0};
    float m_minScore;
    // Copies of the outputs, in memory the GPU can write to directly
    float *m_hostTags{nullptr};
    int32_t *m_hostCells{nullptr};
    std::vector<TagOutline> m_outlines;
};

#endif
