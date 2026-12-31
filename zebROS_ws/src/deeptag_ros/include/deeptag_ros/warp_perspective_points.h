#ifndef WARP_PERSPECTIVE_POINTS_INC__
#define WARP_PERSPECTIVE_POINTS_INC__

#include <math.h>                        // for fabs
#include <opencv2/core/hal/interface.h>  // for CV_64FC1
#include <stddef.h>                      // for size_t
#include <array>                         // for array
#include <opencv2/core/mat.hpp>          // for Mat, MatExpr, operator*
#include <opencv2/core/mat.inl.hpp>      // for Mat::at, Mat::operator()
#include <opencv2/core/types.hpp>        // for Point2d, Rect
#include <vector>                        // for vector

#include "deeptag_ros/homography.h"

#undef  DEBUG
#include "deeptag_ros/debug.h"

std::vector<cv::Point2d> warpPerspectivePts(const cv::Mat &H, const std::vector<cv::Point2d> &points, const double image_scale = 1.);

// H has to be a CV_64FC1. Points are returned unchanged if it's empty
template <size_t N>
void warpPerspectivePts(std::array<cv::Point2d, N> &ret, const cv::Mat &H, const std::array<cv::Point2d, N> &points, const double image_scale = 1.)
{
    if (H.rows <= 0)
    {
        ret = points;
        return;
    }
    const Homography h{H};
    for (size_t i = 0; i < N; i++)
    {
        ret[i] = h(points[i]) / image_scale;
    }
}

template <size_t N>
void warpPerspectivePts(const cv::Mat &H, std::array<cv::Point2d, N> &points, const double image_scale = 1.)
{
    warpPerspectivePts(points, H, points, image_scale);
}

template <size_t N>
std::array<cv::Point2d, N> warpPerspectivePts(const cv::Mat &H, const std::array<cv::Point2d, N> &points, const double image_scale = 1.)
{
    std::array<cv::Point2d, N> ret;
    warpPerspectivePts(ret, H, points, image_scale);
    return ret;
}

#endif