#ifndef MARKER_DICT_INC__
#define MARKER_DICT_INC__

#include "opencv2/aruco/dictionary.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <set>

// stores codebook
// stores hamming dist - maybe move to getMainIdx param?, same with max_check_count
// used UnitTagTemplate. 
//   in get_rotation_set

// GRID_SIZE comes from codebook

template<size_t GRID_SIZE, class UNIT_TAG_TEMPLATE, class CODEBOOK>
class MarkerDict
{
public:
    explicit MarkerDict(const cv::aruco::PREDEFINED_DICTIONARY_NAME dictionaryName);
    MarkerDict(const MarkerDict &other) = delete;
    MarkerDict(MarkerDict &&other) noexcept = delete;

    MarkerDict &operator=(const MarkerDict &other) = delete;
    MarkerDict &operator=(MarkerDict &&other) noexcept = delete;
    virtual ~MarkerDict() = default;

    const UNIT_TAG_TEMPLATE &getUnitTagTemplate(void) const { return m_unitTagTemplate; }
    // Find the tag ID and rotation which best match a set of tag bits
    // bits - grid of 0/1 values including the border, -1 for unidentified
    // hammingDist - max number of identified bits which can be wrong. Families with
    //               few bits, such as 16h5, use a lower limit
    // validTags - only match these tag IDs. All IDs are valid if it is empty
    bool getMainIdx(int &mainIdx, int &decimalId, uint64_t &binaryId, const std::array<int, (GRID_SIZE + 2) * (GRID_SIZE + 2)> &bits, const int hammingDist, const std::set<int> &validTags) const;

    static constexpr size_t getGridSize(void) { return GRID_SIZE; }
    // Tags with more unidentified bits than this are never matched
    static constexpr int getMaxUnknownBits(void) { return 6; } // TODO : config item
    void getMinMaxOnesCount(size_t &minOnesCount, size_t &maxOnesCount) const;

private:
    const CODEBOOK m_codebook;
    const UNIT_TAG_TEMPLATE m_unitTagTemplate{};

    std::array<std::array<size_t, GRID_SIZE * GRID_SIZE>, 4> m_rotationSets{};
    size_t m_maxIdx{0};
};

#include "unit_tag_template.h"
#include "aruco_dict.h"
template <size_t GRID_SIZE>
using ArucoMarkerDict = MarkerDict<GRID_SIZE, UnitTagTemplateArucotag<GRID_SIZE>, ArucoDict>;
#endif