#include <algorithm>
#include <bit>
#include <limits>
#include <set>
#include <vector>
#include "deeptag_ros/marker_dict.h"

template <size_t GRID_SIZE>
static std::array<size_t, (GRID_SIZE + 2) * (GRID_SIZE + 2)> constexpr makeIdxListAll()
{
    constexpr size_t n = GRID_SIZE + 2;
    std::array<size_t, n * n> idxListAll{};
    for (size_t i = 0; i < idxListAll.size(); i++)
    {
        idxListAll[i] = i;
    }
    return idxListAll;
}

template <size_t GRID_SIZE, class UNIT_TAG_TEMPLATE, class CODEBOOK>
MarkerDict<GRID_SIZE, UNIT_TAG_TEMPLATE, CODEBOOK>::MarkerDict(const cv::aruco::PREDEFINED_DICTIONARY_NAME dictionaryName)
    : m_codebook{dictionaryName}
{
    constexpr auto idxListAll = makeIdxListAll<GRID_SIZE>();
    std::array<size_t, (GRID_SIZE + 2) * (GRID_SIZE + 2)> fineGridPointsRotated;
    for (size_t i = 0; i < m_rotationSets.size(); i++)
    {
        m_unitTagTemplate.reorderPointsWithMainIdx(fineGridPointsRotated, m_rotationSets[i], i, idxListAll);
        m_maxIdx = std::max(m_maxIdx, *std::ranges::max_element(m_rotationSets[i]));
    }
}

// Take a list of tag bits (0/1 plus -1 for not identified)
// Try to determine the decimal tag ID for that set of bits
//
// Unidentified bits are left out of the comparison instead of being tried as
// both 0 and 1, so each tag needs just one comparison per rotation
template <size_t GRID_SIZE, class UNIT_TAG_TEMPLATE, class CODEBOOK>
bool MarkerDict<GRID_SIZE, UNIT_TAG_TEMPLATE, CODEBOOK>::getMainIdx(int &mainIdx,
                                                                    int &decimalId,
                                                                    uint64_t &binaryId,
                                                                    const std::array<int, (GRID_SIZE + 2) * (GRID_SIZE + 2)> &bits,
                                                                    const int hammingDist,
                                                                    const std::set<int> &validTags) const
{
    // Default return values to indicate no matched tag ID
    mainIdx = 0;
    decimalId = -1;
    binaryId = 0;

    // For each possible rotation of the tag, put the bits from the detected
    // tag in the order used by the codebook, along with a mask of the bits
    // which were identified.
    std::array<uint64_t, 4> values{};
    std::array<uint64_t, 4> knownMasks{};
    for (size_t rotation = 0; rotation < m_rotationSets.size(); rotation++)
    {
        const auto &idxList = m_rotationSets[rotation];
        for (size_t bit = 0; bit < idxList.size(); bit++)
        {
            const auto value = bits[idxList[bit]];
            if (value >= 0)
            {
                const uint64_t bitMask = 1ULL << (idxList.size() - 1 - bit);
                knownMasks[rotation] |= bitMask;
                if (value)
                {
                    values[rotation] |= bitMask;
                }
            }
        }
    }

    // Every rotation has the same bits, so the same number of unknowns
    const int unknownCount = static_cast<int>(GRID_SIZE * GRID_SIZE) - std::popcount(knownMasks[0]);
    if (unknownCount > getMaxUnknownBits())
    {
        return false;
    }

    // Convert valid decimal IDs (if specified) to binary keys to match against marker bits
    std::vector<uint64_t> validKeys;
    for (const auto validTag : validTags)
    {
        if (const auto key = m_codebook.getBinaryId(validTag))
        {
            validKeys.push_back(*key);
        }
    }
    const auto &keys = validTags.empty() ? m_codebook.getKeys() : validKeys;

    // Find the tag and rotation with the fewest wrong bits
    int bestDist = std::numeric_limits<int>::max();
    uint64_t bestKey = 0;
    int bestRotation = 0;
    for (const auto key : keys)
    {
        for (size_t rotation = 0; rotation < values.size(); rotation++)
        {
            const int dist = std::popcount((key ^ values[rotation]) & knownMasks[rotation]);
            if (dist < bestDist)
            {
                bestDist = dist;
                bestKey = key;
                bestRotation = static_cast<int>(rotation);
            }
        }
    }

    // Tags differ in at least minDistance bits. As long as 2 * wrong + unknown is less
    // than that, no other tag or rotation can be as close as the best one.
    // Also stay one wrong bit below what that allows. This makes no difference for 36 bit tags, but
    // with 2 wrong bits allowed, 16h5 would find a tag in about 1/4 of all random patterns.
    const int minDistance = m_codebook.getMinDistance();
    const int maxWrongBits = std::min(hammingDist, std::max(0, (minDistance - 3) / 2));
    if (keys.empty() || (bestDist > maxWrongBits) || (2 * bestDist + unknownCount >= minDistance))
    {
        return false;
    }

    mainIdx = bestRotation;
    decimalId = *m_codebook.getDecimalId(bestKey);
    binaryId = bestKey;
    return true;
}

template <size_t GRID_SIZE, class UNIT_TAG_TEMPLATE, class CODEBOOK>
void MarkerDict<GRID_SIZE, UNIT_TAG_TEMPLATE, CODEBOOK>::getMinMaxOnesCount(size_t &minOnesCount, size_t &maxOnesCount) const
{
    m_codebook.getMinMaxOnesCount(minOnesCount, maxOnesCount);
}

template class MarkerDict<4, UnitTagTemplateArucotag<4>, ArucoDict>;
template class MarkerDict<5, UnitTagTemplateArucotag<5>, ArucoDict>;
template class MarkerDict<6, UnitTagTemplateArucotag<6>, ArucoDict>;
