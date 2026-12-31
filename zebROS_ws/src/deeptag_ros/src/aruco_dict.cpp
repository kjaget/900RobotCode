//#include <iostream>
#include <algorithm>
#include <bit>
#include <cmath>

#include "deeptag_ros/aruco_dict.h"

// Rotate a square grid of bits, stored row by row, by 90 degrees
static uint64_t rotate90(const uint64_t bits, const int gridSize)
{
    uint64_t ret{0};
    for (int row = 0; row < gridSize; row++)
    {
        for (int col = 0; col < gridSize; col++)
        {
            if (bits & (1ULL << (row * gridSize + col)))
            {
                ret |= 1ULL << (col * gridSize + gridSize - 1 - row);
            }
        }
    }
    return ret;
}

// getPredefinedDictionary returns a pointer before OpenCV 4.7 and the dictionary itself after
[[maybe_unused]] static const cv::aruco::Dictionary &getDictionary(const cv::Ptr<cv::aruco::Dictionary> &dict) { return *dict; }
[[maybe_unused]] static const cv::aruco::Dictionary &getDictionary(const cv::aruco::Dictionary &dict) { return dict; }

ArucoDict::ArucoDict(const ArucoDictionaryName dictType)
{
    const auto predefinedDictionary = cv::aruco::getPredefinedDictionary(dictType);
    const auto &dict = getDictionary(predefinedDictionary);
    m_gridSize = dict.markerSize;
    /**
     * bytesList contains the marker codewords where
     * - bytesList.rows is the dictionary size
     * - each marker is encoded using `nbytes = ceil(markerSize*markerSize/8.)`
     * - each row contains all 4 rotations of the marker, so its length is `4*nbytes`
     *
     * `bytesList.ptr(i)[k*nbytes + j]` is then the j-th byte of i-th marker, in its k-th rotation.
     */
    //std::cout << dict.bytesList << std::endl;
    const int tagBytes = ceil(m_gridSize * m_gridSize / 8.);
    for (int tagIdx = 0; tagIdx < dict.bytesList.rows; tagIdx++)
    {
        uint64_t tagBits{0};
        int bitCount = 0;
        for (int byte = 0; byte < tagBytes; byte++)
        {
            auto thisByte = dict.bytesList.at<uint8_t>(tagIdx, byte);
            //printf ("tagIdx = %d, byte = %d, tagBytes = %d, thisByte = %x\n", tagIdx, byte, tagBytes, thisByte);
            // Last byte is right justified, so in cases where the grid size squared
            // isn't a multiple of 8, need to start in the middle of the last byte
            // so the leading 0s are ignored
            int bitOffset = std::max(0, bitCount + 8 - m_gridSize * m_gridSize);
            for (int bit = bitOffset; bit < 8; bit++)
            {
                if (thisByte & (1ULL << (7 - bit)))
                {
                    tagBits |= 1ULL << ((8 * byte) + (bit - bitOffset));
                }
                bitCount += 1;
            }
        }
        //printf("id = %d, tagBits = %lx\n", tagIdx, tagBits);
        tagBits &= (1ULL << (m_gridSize * m_gridSize)) - 1;

        const auto onesCount = std::popcount(tagBits);
        m_minOnesCount = std::min<size_t>(m_minOnesCount, onesCount);
        m_maxOnesCount = std::max<size_t>(m_maxOnesCount, onesCount);

        m_tagLookupBitmap[tagBits] = tagIdx;
        m_tagLookupDecimal[tagIdx] = tagBits;
        m_tagKeys.push_back(tagBits);
    }

    for (size_t i = 0; i < m_tagKeys.size(); i++)
    {
        auto rotated = m_tagKeys[i];
        for (int rotation = 0; rotation < 4; rotation++)
        {
            // Also compare each tag with its own rotations, but not with itself
            for (size_t j = (rotation == 0) ? i + 1 : i; j < m_tagKeys.size(); j++)
            {
                m_minDistance = std::min(m_minDistance, std::popcount(rotated ^ m_tagKeys[j]));
            }
            rotated = rotate90(rotated, m_gridSize);
        }
    }
}

int ArucoDict::getGridSize(void) const
{
    return m_gridSize;
}

std::optional<int> ArucoDict::getDecimalId(const uint64_t tagBinaryId) const
{
    const auto it = m_tagLookupBitmap.find(tagBinaryId);
    if (it == m_tagLookupBitmap.cend())
    {
        return std::nullopt;
    }
    return it->second;
}

std::optional<uint64_t> ArucoDict::getBinaryId(const int tagDecimalId) const
{
    const auto it = m_tagLookupDecimal.find(tagDecimalId);
    if (it == m_tagLookupDecimal.cend())
    {
        return std::nullopt;
    }
    return it->second;
}

const std::vector<uint64_t> &ArucoDict::getKeys(void) const
{
    return m_tagKeys;
}

void ArucoDict::getMinMaxOnesCount(size_t &minOnesCount, size_t &maxOnesCount) const
{
    minOnesCount = m_minOnesCount;
    maxOnesCount = m_maxOnesCount;
}

int ArucoDict::getMinDistance(void) const
{
    return m_minDistance;
}
