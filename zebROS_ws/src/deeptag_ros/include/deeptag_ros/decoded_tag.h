#ifndef DECODED_TAG_INC__
#define DECODED_TAG_INC__
#include <array>
#include <cstdint>
#include "opencv2/core.hpp"
#include "deeptag_ros/points_and_ids.h"

template <size_t GRID_SIZE>
class DecodedTag
{
public:
    bool m_isValid;
    cv::Mat m_HCrop;
    int m_tagId;
    uint64_t m_binaryId;
    PointsAndIDs<GRID_SIZE + 2> m_keypointsWithIds;
    std::array<cv::Point2d, 4> m_roi;

    int m_mainIdx{0};
};

// The second pass sometimes can't read a tag which the first one could. When that happens
// use the result of the first pass for both
template <size_t GRID_SIZE>
void keepFirstPassTag(std::array<DecodedTag<GRID_SIZE>, 2> &passes)
{
    const auto hasId = [](const DecodedTag<GRID_SIZE> &tag) { return tag.m_isValid && (tag.m_tagId >= 0); };
    if (hasId(passes[0]) && !hasId(passes[1]))
    {
        passes[1] = passes[0];
    }
}

#endif
