#include <algorithm>
#include <iostream>
#include <optional>
#include <vector>
#include "deeptag_ros/camera_model.h"
#include "deeptag_ros/homography.h"
#include "deeptag_ros/points_and_ids.h"
#include "deeptag_ros/stage2_keypoint_group.h"
#include "deeptag_ros/unit_tag_template.h"
#include "deeptag_ros/warp_perspective_points.h"
// #define DEBUG
#include "deeptag_ros/debug.h"

static constexpr size_t maxWarpTry = 3;
template <size_t FINE_GRID_SIZE>
PointsAndIDs<FINE_GRID_SIZE> iterativeMatchAndWarp(const tcb::span<const Stage2KeypointGroup> &unorderedPoints,
                                                   const std::array<cv::Point2d, FINE_GRID_SIZE * FINE_GRID_SIZE> &unitPoints,
                                                   const std::array<cv::Point2d, 4> &unitCorners,
                                                   const std::array<cv::Point2d, 4> &cptsInCrop, // ordered corners in crop
                                                   const CropCameraModel &camera,
                                                   const size_t maxWarpTry);

template <size_t FINE_GRID_SIZE>
static void checkMatchRatio(double &matchRatio,
                            int &count,
                            int &totalCount,
                            const PointsAndIDs<FINE_GRID_SIZE> &orderedPoints,
                            const int unorderedPointsNum);

template <size_t GRID_SIZE, class UNIT_TAG_CLASS, bool IS_NEED_MAIN_IDX, size_t STEP_ELEM_NUM, size_t KPT_START_IDX>
UnitTagTemplate<GRID_SIZE, UNIT_TAG_CLASS, IS_NEED_MAIN_IDX, STEP_ELEM_NUM, KPT_START_IDX>::UnitTagTemplate()
    : m_unitTags{}
{
}

template <size_t GRID_SIZE, class UNIT_TAG_CLASS, bool IS_NEED_MAIN_IDX, size_t STEP_ELEM_NUM, size_t KPT_START_IDX>
void UnitTagTemplate<GRID_SIZE, UNIT_TAG_CLASS, IS_NEED_MAIN_IDX, STEP_ELEM_NUM, KPT_START_IDX>::matchFineGrid(double &maxMatchRatio,
                                                                                                               PointsAndIDs<GRID_SIZE + 2> &bestOrderedPoints,
                                                                                                               const tcb::span<const Stage2KeypointGroup> &unorderedPoints,
                                                                                                               const cv::Mat &H,
                                                                                                               const tcb::span<const float2> &stage2PredCorners,
                                                                                                               const cv::Mat &cameraMatrix,
                                                                                                               const cv::Mat &distCoeffs,
                                                                                                               [[maybe_unused]] Timings &timings,
                                                                                                               [[maybe_unused]] cudaStream_t timing_stream) const
{
    // Make sure there are actually predictions to work with.
    if (unorderedPoints.empty())
    {
        return;
    }
    const std::array<cv::Point2d, 4> orderedCorners = {cv::Point2d{stage2PredCorners[0].x, stage2PredCorners[0].y},
                                                       cv::Point2d{stage2PredCorners[1].x, stage2PredCorners[1].y},
                                                       cv::Point2d{stage2PredCorners[3].x, stage2PredCorners[3].y},
                                                       cv::Point2d{stage2PredCorners[2].x, stage2PredCorners[2].y}};
    const auto unitCorners = m_unitTags.getOrderedCorners();
    const auto unitPoints = m_unitTags.getFineGridPoints(0, true, STEP_ELEM_NUM);
    printPoints("unitCorners", unitCorners);
    printPoints("orderedCorners", orderedCorners);
    maxMatchRatio = 0;
    for (size_t i = 0; i < bestOrderedPoints.m_point.size(); i++)
    {
        bestOrderedPoints.m_point[i] = unitPoints[i];
        bestOrderedPoints.m_id[i] = -1;
    }

    constexpr auto unitPointsSize = (GRID_SIZE + 2) * (GRID_SIZE + 2);
    const double possibleMatchRatio = static_cast<double>(std::min(unorderedPoints.size(), unitPointsSize)) /
                                      static_cast<double>(std::max(unorderedPoints.size(), unitPointsSize));
    // std::cout << "possibleMatchRatio = " << possibleMatchRatio << std::endl;
    if (maxMatchRatio > possibleMatchRatio)
    {
        return;
    }
    auto orderedPoints = iterativeMatchAndWarp<GRID_SIZE + 2>(unorderedPoints,
                                                              unitPoints,
                                                              unitCorners,
                                                              orderedCorners,
                                                              CropCameraModel{cameraMatrix, distCoeffs, H},
                                                              maxWarpTry);
    double matchRatio;
    int count;
    int totalCount;
    checkMatchRatio<GRID_SIZE + 2>(matchRatio, count, totalCount, orderedPoints, static_cast<int>(unorderedPoints.size()));
    // std::cout << "matchRatio = " << matchRatio << std::endl;
    // std::cout << "count = " << count << std::endl;
    // std::cout << "totalCount = " << totalCount << std::endl;
    if (matchRatio > maxMatchRatio)
    {
        maxMatchRatio = matchRatio;
        bestOrderedPoints = orderedPoints;
    }
}

template <size_t GRID_SIZE, class UNIT_TAG_CLASS, bool IS_NEED_MAIN_IDX, size_t STEP_ELEM_NUM, size_t KPT_START_IDX>
std::array<cv::Point2d, 4> UnitTagTemplate<GRID_SIZE, UNIT_TAG_CLASS, IS_NEED_MAIN_IDX, STEP_ELEM_NUM, KPT_START_IDX>::updateCornersInImage(const PointsAndIDs<GRID_SIZE + 2> &orderedPointsAndIds,
                                                                                                                                            const cv::Mat &HCrop,
                                                                                                                                            const cv::Mat &cameraMatrix,
                                                                                                                                            const cv::Mat &distCoeffs) const
{
    const auto unitPoints = m_unitTags.getFineGridPoints(0, true, STEP_ELEM_NUM);
    const auto unitCorners = m_unitTags.getOrderedCorners();
    const auto cornersInCropUpdated = controlpointsToKeypointsInCrop(unitPoints,
                                                                     orderedPointsAndIds.m_point,
                                                                     unitCorners,
                                                                     CropCameraModel{cameraMatrix, distCoeffs, HCrop});

    return Homography{HCrop}.inv()(cornersInCropUpdated);
}

// Which detected point, if any, was found at each of the grid's points
template <size_t FINE_GRID_SIZE>
struct GridMatch
{
    std::array<int, FINE_GRID_SIZE * FINE_GRID_SIZE> m_ids; // index into the detected points, -1 if there's none
    size_t m_count{0};
    double m_maxDist{1e20}; // largest distance between a grid point and the detected point matched to it
};

// Try to match the detected points to the grid's points.
// In this context, the FINE_GRID_SIZE is the tag grid size + 2, adding
// a top/bottom or left/right border in each dimesion
//
// kptsCand -> grid points in the crop (centers of the grid cells)
// kptsWithIds -> detected points in the crop
// maxMatchDist -> maximum distance between a detected point and a grid point
//                   should be somewhere around 1/2 the distance between grid points
template <size_t FINE_GRID_SIZE>
static GridMatch<FINE_GRID_SIZE> matchGrid(const std::array<cv::Point2d, FINE_GRID_SIZE * FINE_GRID_SIZE> &kptsCand,
                                           const tcb::span<const Stage2KeypointGroup> &kptsWithIds,
                                           const double maxMatchDist)
{
    GridMatch<FINE_GRID_SIZE> match;
    std::vector<bool> used(kptsWithIds.size(), false); // detections already matched to a grid point
    const double maxDist2 = maxMatchDist * maxMatchDist;
    double maxMatchedDist2 = 0;
    for (size_t ii = 0; ii < kptsCand.size(); ii++)
    {
        match.m_ids[ii] = -1;
        for (size_t jj = 0; jj < kptsWithIds.size(); jj++)
        {
            const double dx = kptsWithIds[jj].m_keypoint.x - kptsCand[ii].x;
            const double dy = kptsWithIds[jj].m_keypoint.y - kptsCand[ii].y;
            const double dist2 = dx * dx + dy * dy;
            // The threshold is about half the distance between grid points, so there's
            // normally just 1 detection which is close enough
            if ((dist2 < maxDist2) && !used[jj])
            {
                used[jj] = true;
                match.m_ids[ii] = static_cast<int>(jj);
                match.m_count += 1;
                maxMatchedDist2 = std::max(maxMatchedDist2, dist2);
                break;
            }
        }
    }
    if (match.m_count > 0)
    {
        match.m_maxDist = std::sqrt(maxMatchedDist2);
    }
    return match;
}

// Find the transform which moves the matched grid points onto their detected points, with the least error.
// Returns nothing if too few points matched, or they don't define a transform (e.g. they're all on 1 line)
template <size_t FINE_GRID_SIZE>
static std::optional<Homography> fitMatch(const GridMatch<FINE_GRID_SIZE> &match,
                                          const std::array<cv::Point2d, FINE_GRID_SIZE * FINE_GRID_SIZE> &kptsCand,
                                          const tcb::span<const Stage2KeypointGroup> &kptsWithIds)
{
    std::array<cv::Point2d, FINE_GRID_SIZE * FINE_GRID_SIZE> matchedCand;
    std::array<cv::Point2d, FINE_GRID_SIZE * FINE_GRID_SIZE> matchedKpts;
    size_t count = 0;
    for (size_t ii = 0; ii < match.m_ids.size(); ii++)
    {
        if (match.m_ids[ii] >= 0)
        {
            const auto &keypoint = kptsWithIds[match.m_ids[ii]].m_keypoint;
            matchedCand[count] = kptsCand[ii];
            matchedKpts[count] = {keypoint.x, keypoint.y};
            count += 1;
        }
    }
    return fitHomography(matchedCand.data(), matchedKpts.data(), count);
}

// Assign detected points to the points of the tag's grid. First place the grid using the 4 corners the network found,
// then move the grid to fit the points which matched, and match again.
template <size_t FINE_GRID_SIZE>
PointsAndIDs<FINE_GRID_SIZE> iterativeMatchAndWarp(const tcb::span<const Stage2KeypointGroup> &stage2KeypointGroups,              // keypoints in detection
                                                   const std::array<cv::Point2d, FINE_GRID_SIZE * FINE_GRID_SIZE> &orderedKptsGt, // unit points ground truth
                                                   const std::array<cv::Point2d, 4> &cptsGt,                                      // unit corners ground truth
                                                   const std::array<cv::Point2d, 4> &cptsInCrop,                                  // ordered corners in detection
                                                   const CropCameraModel &camera,
                                                   const size_t maxWarpTry)
{
    const auto kptsStart = controlpointsToKeypointsInCrop(cptsGt, cptsInCrop, orderedKptsGt, camera);

    // Initialize max match dist to 1/2 distance between ground truth points
    const double startMatchDist = hypot(kptsStart[0].x - kptsStart[1].x, kptsStart[0].y - kptsStart[1].y) / 2.;

    cv::Point2d candMean{0, 0};
    for (const auto &p : kptsStart)
    {
        candMean += p;
    }
    cv::Point2d kptsMean{0, 0};
    for (const auto &p : stage2KeypointGroups)
    {
        kptsMean += cv::Point2d{p.m_keypoint.x, p.m_keypoint.y};
    }
    const cv::Point2d offset = kptsMean / static_cast<double>(stage2KeypointGroups.size()) - candMean / static_cast<double>(kptsStart.size());

    // Moving the grid to the centroid of the detected points corrects for an offset in the predicted corners.
    // But if part of the tag is hidden, the centroid of the rest isn't at the center of the tag, and the grid ends
    // up off by part of a square. So also try without moving it, and use whichever matches the most points.
    struct Start
    {
        Homography m_H;
        std::array<cv::Point2d, FINE_GRID_SIZE * FINE_GRID_SIZE> m_kpts;
        GridMatch<FINE_GRID_SIZE> m_match;
    };
    std::array<Start, 2> starts;
    starts[0].m_H = Homography::translation(offset.x, offset.y);
    starts[0].m_kpts = starts[0].m_H(kptsStart);
    starts[1].m_kpts = kptsStart;
    for (auto &start : starts)
    {
        start.m_match = matchGrid<FINE_GRID_SIZE>(start.m_kpts, stage2KeypointGroups, startMatchDist);
    }
    const auto &m0 = starts[0].m_match;
    const auto &m1 = starts[1].m_match;
    const size_t better = ((m1.m_count > m0.m_count) || ((m1.m_count == m0.m_count) && (m1.m_maxDist < m0.m_maxDist))) ? 1 : 0;

    // Only fit the better one. The other is just needed if that isn't possible
    std::optional<Homography> HCurr;
    GridMatch<FINE_GRID_SIZE> best;
    for (const size_t i : {better, 1 - better})
    {
        if (const auto HNew = fitMatch<FINE_GRID_SIZE>(starts[i].m_match, starts[i].m_kpts, stage2KeypointGroups))
        {
            HCurr = *HNew * starts[i].m_H;
            best = starts[i].m_match;
            break;
        }
    }

    PointsAndIDs<FINE_GRID_SIZE> orderedKptsWithIds;
    if (!HCurr)
    {
        orderedKptsWithIds.m_point = orderedKptsGt;
        return orderedKptsWithIds;
    }

    const double maxMatchDist = std::min(best.m_maxDist * 1.01, startMatchDist);
    for (size_t i = 0; i < maxWarpTry; i++)
    {
        const auto kptsCand = controlpointsToKeypointsInCrop(cptsGt, (*HCurr)(cptsInCrop), orderedKptsGt, camera);
        const auto match = matchGrid<FINE_GRID_SIZE>(kptsCand, stage2KeypointGroups, maxMatchDist);
        // Quit once it stops getting better. The first try is allowed to match fewer points
        if (((match.m_count < best.m_count) && (i > 0)) ||
            ((match.m_count == best.m_count) && (best.m_maxDist <= match.m_maxDist)))
        {
            break;
        }
        const auto HNew = fitMatch<FINE_GRID_SIZE>(match, kptsCand, stage2KeypointGroups);
        if (!HNew)
        {
            break;
        }
        HCurr = *HNew * *HCurr;
        best = match;
    }

    // Grid points without a detected point go where the final transform puts them
    std::array<cv::Point2d, FINE_GRID_SIZE * FINE_GRID_SIZE> kptsWarp;
    if (best.m_count < best.m_ids.size())
    {
        kptsWarp = controlpointsToKeypointsInCrop(cptsGt, (*HCurr)(cptsInCrop), orderedKptsGt, camera);
    }
    for (size_t ii = 0; ii < best.m_ids.size(); ii++)
    {
        if (best.m_ids[ii] >= 0)
        {
            const auto &kp = stage2KeypointGroups[best.m_ids[ii]];
            orderedKptsWithIds.m_point[ii] = {kp.m_keypoint.x, kp.m_keypoint.y};
            orderedKptsWithIds.m_id[ii] = kp.m_label;
            orderedKptsWithIds.m_score[ii] = kp.m_score;
        }
        else
        {
            orderedKptsWithIds.m_point[ii] = kptsWarp[ii];
            orderedKptsWithIds.m_id[ii] = -1;
        }
    }
    return orderedKptsWithIds;
}

template <size_t FINE_GRID_SIZE>
static void checkMatchRatio(double &matchRatio,
                            int &count,
                            int &totalCount,
                            const PointsAndIDs<FINE_GRID_SIZE> &orderedPoints,
                            [[maybe_unused]] const int unorderedPointsNum)
{
    count = 0;
    for (const auto &id: orderedPoints.m_id)
    {
        if (id >= 0)
        {
            count += 1;
        }
    }
    totalCount = std::max(static_cast<int>(orderedPoints.m_id.size()), count);
    matchRatio = static_cast<double>(count) / totalCount;
#ifdef DEBUG
    std::cout << "checkMatchRatio : count = " << count << " unorderedPointNum = " << unorderedPointsNum << " totalCount = " << totalCount << " matchRatio = " << matchRatio << std::endl;
#endif
}

#include "deeptag_ros/unit_arucotag.h"
template <size_t GRID_SIZE>
UnitTagTemplateArucotag<GRID_SIZE>::UnitTagTemplateArucotag(void)
    : UnitTagTemplate<GRID_SIZE, UnitArucoTag<GRID_SIZE>, false, 1, 0>{}
{
}
template class UnitTagTemplate<4, UnitArucoTag<4>, false, 1, 0>;
template class UnitTagTemplate<5, UnitArucoTag<5>, false, 1, 0>;
template class UnitTagTemplate<6, UnitArucoTag<6>, false, 1, 0>;
template class UnitTagTemplateArucotag<4>;
template class UnitTagTemplateArucotag<5>;
template class UnitTagTemplateArucotag<6>;