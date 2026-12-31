#ifndef CAMERA_MODEL_INC__
#define CAMERA_MODEL_INC__

#include <array>
#include <cstddef>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>

#include "deeptag_ros/homography.h"

// Converts points between a crop of the (distorted) camera image and undistorted coordinates.
// Does the same as cv::undistortPoints and cv::projectPoints without allocating memory.
// H maps from the camera image to the crop. If the camera isn't calibrated, undistorted is the same as the camera image.
class CropCameraModel
{
public:
    CropCameraModel(const cv::Mat &cameraMatrix, const cv::Mat &distCoeffs, const cv::Mat &H)
        : m_imageToCrop{H}
        , m_cropToImage{m_imageToCrop.inv()}
        , m_calibrated{!cameraMatrix.empty() && !distCoeffs.empty()}
    {
        if (!m_calibrated)
        {
            return;
        }
        cv::Mat K;
        cameraMatrix.convertTo(K, CV_64FC1);
        m_fx = K.at<double>(0, 0);
        m_fy = K.at<double>(1, 1);
        m_cx = K.at<double>(0, 2);
        m_cy = K.at<double>(1, 2);
        // Anything past the first 8 (thin prism, tilted sensor) is rare, so leave it to OpenCV
        m_useOpenCV = distCoeffs.total() > m_k.size();
        if (m_useOpenCV)
        {
            m_cameraMatrix = cameraMatrix;
            m_distCoeffs = distCoeffs;
            return;
        }
        cv::Mat D;
        distCoeffs.reshape(1, 1).convertTo(D, CV_64FC1);
        for (int i = 0; i < D.cols; i++)
        {
            m_k[i] = D.at<double>(0, i);
        }
    }

    template <size_t N>
    std::array<cv::Point2d, N> cropToUndistorted(const std::array<cv::Point2d, N> &pointsInCrop) const
    {
        auto points = m_cropToImage(pointsInCrop);
        if (!m_calibrated)
        {
            return points;
        }
        if (m_useOpenCV)
        {
            std::array<cv::Point2d, N> ret;
            cv::undistortPoints(points, ret, m_cameraMatrix, m_distCoeffs);
            return ret;
        }
        for (auto &p : points)
        {
            p = undistort(p);
        }
        return points;
    }

    template <size_t N>
    std::array<cv::Point2d, N> undistortedToCrop(const std::array<cv::Point2d, N> &pointsUndistorted) const
    {
        if (!m_calibrated)
        {
            return m_imageToCrop(pointsUndistorted);
        }
        std::array<cv::Point2d, N> points;
        if (m_useOpenCV)
        {
            std::array<cv::Point3d, N> homogeneous;
            cv::convertPointsToHomogeneous(pointsUndistorted, homogeneous);
            const cv::Mat zeros(1, 3, CV_64FC1, cv::Scalar(0));
            cv::projectPoints(homogeneous, zeros, zeros, m_cameraMatrix, m_distCoeffs, points);
        }
        else
        {
            for (size_t i = 0; i < N; i++)
            {
                points[i] = distort(pointsUndistorted[i]);
            }
        }
        return m_imageToCrop(points);
    }

private:
    double radial(const double r2) const
    {
        return (1. + ((m_k[4] * r2 + m_k[1]) * r2 + m_k[0]) * r2) / (1. + ((m_k[7] * r2 + m_k[6]) * r2 + m_k[5]) * r2);
    }
    cv::Point2d tangential(const double x, const double y, const double r2) const
    {
        return {2. * m_k[2] * x * y + m_k[3] * (r2 + 2. * x * x), m_k[2] * (r2 + 2. * y * y) + 2. * m_k[3] * x * y};
    }

    // From normalized coordinates to pixels
    cv::Point2d distort(const cv::Point2d &p) const
    {
        const double r2 = p.x * p.x + p.y * p.y;
        const double scale = radial(r2);
        const auto t = tangential(p.x, p.y, r2);
        return {(p.x * scale + t.x) * m_fx + m_cx, (p.y * scale + t.y) * m_fy + m_cy};
    }

    // From pixels to normalized coordinates. There's no closed form, so uses the same 5 iterations as OpenCV
    cv::Point2d undistort(const cv::Point2d &p) const
    {
        const double x0 = (p.x - m_cx) / m_fx;
        const double y0 = (p.y - m_cy) / m_fy;
        double x = x0;
        double y = y0;
        for (int i = 0; i < 5; i++)
        {
            const double r2 = x * x + y * y;
            const double scale = 1. / radial(r2);
            if (scale < 0)
            {
                return {x0, y0};
            }
            const auto t = tangential(x, y, r2);
            x = (x0 - t.x) * scale;
            y = (y0 - t.y) * scale;
        }
        return {x, y};
    }

    Homography m_imageToCrop;
    Homography m_cropToImage;
    bool m_calibrated;
    bool m_useOpenCV{false};
    double m_fx{1};
    double m_fy{1};
    double m_cx{0};
    double m_cy{0};
    std::array<double, 8> m_k{}; // k1, k2, p1, p2, k3, k4, k5, k6
    cv::Mat m_cameraMatrix;
    cv::Mat m_distCoeffs;
};

// Given that cptsGt (control points ground truth) are at cptsInCrop, find where kptsGt (keypoints ground truth) are in the crop
template <size_t N1, size_t N2>
std::array<cv::Point2d, N2> controlpointsToKeypointsInCrop(const std::array<cv::Point2d, N1> &cptsGt,
                                                           const std::array<cv::Point2d, N1> &cptsInCrop,
                                                           const std::array<cv::Point2d, N2> &kptsGt,
                                                           const CropCameraModel &camera)
{
    const auto HGt2Undist = fitHomography(cptsGt, camera.cropToUndistorted(cptsInCrop));
    return camera.undistortedToCrop(HGt2Undist ? (*HGt2Undist)(kptsGt) : kptsGt);
}

#endif
