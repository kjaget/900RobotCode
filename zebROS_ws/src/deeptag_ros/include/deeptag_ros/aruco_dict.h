#ifndef ARUCO_DICT_INC__
#define ARUCO_DICT_INC__

#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <vector>

#include "opencv2/aruco/dictionary.hpp"
// Class which stores binary tag values -> decimal tag ID mappings for a given
// dictionary type (e.g. 16h5 or 36h11)
class ArucoDict
{
public:
    explicit ArucoDict(const cv::aruco::PREDEFINED_DICTIONARY_NAME dictType);
    ArucoDict(const ArucoDict &other) = delete;
    ArucoDict(ArucoDict &&other) noexcept = delete;

    ArucoDict &operator=(const ArucoDict &other) = delete;
    ArucoDict &operator=(ArucoDict &&other) noexcept = delete;

    virtual ~ArucoDict() = default;
    int getGridSize(void) const;
    std::optional<int> getDecimalId(const uint64_t tagBinaryId) const;
    std::optional<uint64_t> getBinaryId(const int tagDecimalId) const;
    const std::vector<uint64_t> &getKeys(void) const;
    void getMinMaxOnesCount(size_t &minOnesCount, size_t &maxOnesCount) const;
    // Smallest number of bits which differ between any two tags, in any rotation
    int getMinDistance(void) const;

private:
    // Map from tag bitfield to decimal tag ID
    std::map<uint64_t, int> m_tagLookupBitmap;
    // Map from decimal tag ID to tag bitfield
    std::map<int, uint64_t> m_tagLookupDecimal;
    // List of tag keys - this is the full set of binary IDs for every valid decimal ID
    std::vector<uint64_t> m_tagKeys;
    int m_gridSize;
    size_t m_minOnesCount{std::numeric_limits<size_t>::max()};
    size_t m_maxOnesCount{0};
    int m_minDistance{std::numeric_limits<int>::max()};
};

#endif