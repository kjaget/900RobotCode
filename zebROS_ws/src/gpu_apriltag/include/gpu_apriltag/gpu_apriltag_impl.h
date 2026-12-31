#ifndef GPU_APRILTAG_IMPL_INC__
#define GPU_APRILTAG_IMPL_INC__
#include <vector>
#include <set>
#include "gpu_apriltag/gpu_apriltag_result.h"

#include <sensor_msgs/CameraInfo.h>
#include "frc/orin/apriltag.h"
#include "gpu_apriltag/input_format.h"
#include "third_party/apriltag/apriltag_pose.h"
#include "third_party/apriltag/apriltag.h"
namespace frc971_gpu_apriltag
{
class FRC971GpuApriltagDetectorImpl
{
public:
    FRC971GpuApriltagDetectorImpl(const sensor_msgs::CameraInfo::ConstPtr &camera_info,
                                  const InputFormat input_format,
                                  const int min_white_black_diff = 5);
    virtual ~FRC971GpuApriltagDetectorImpl();
    void Detect(std::vector<GpuApriltagResult> &results,
                std::vector<std::array<cv::Point2d, 4>> &rejected_margin_corners,
                std::vector<std::array<cv::Point2d, 4>> &rejected_noconverge_corners,
                const cv::Mat &color_image,
                const std::set<int> &legal_tags);

    // What DeepTag read in the last image. One entry per outline which could be a tag, with both passes of the decoder.
    // Detect() doesn't return these yet, its results are from the original AprilTag decoder
    const std::vector<frc::apriltag::DeepTagReader::Result> &getDeepTagResults() const { return gpu_detector_.DeepTagResults(); }

private:
    bool UndistortDetection(apriltag_detection_t *det) const;
    double ComputeDistortionFactor(const std::array<cv::Point2d, 4> &orig_corners,
                                   const std::array<cv::Point2d, 4> &corners) const;

    apriltag_family_t *tag_family_;
    apriltag_detector_t *tag_detector_;

    cv::Mat intrinsics_;
    frc::apriltag::CameraMatrix distortion_camera_matrix_;
    frc::apriltag::DistCoeffs distortion_coefficients_;

    frc::apriltag::GpuDetector gpu_detector_;
    cv::Size image_size_;

    double max_expected_distortion_{0.314}; // TODO - make this a config item
    double min_decision_margin_{50.};
    int32_t pixel_border_{5};
    uint64_t pose_estimation_iterations_{50};
    double tag_size_ = 0.1651; // 6.5 inches
};
}
#endif
