// Stands in for the header aos generates from frc/vision/calibration.fbs. aos's apriltag.h has functions which
// read a CameraCalibration. We get the calibration from ROS and never call them, so this only has to compile
#ifndef GPU_APRILTAG_AOS_SHIM_CALIBRATION_GENERATED_INC__
#define GPU_APRILTAG_AOS_SHIM_CALIBRATION_GENERATED_INC__

namespace frc::vision::calibration
{
struct FloatVector
{
    float Get(int index) const;
    int size() const;
};

struct CameraCalibration
{
    const FloatVector *intrinsics() const;
    const FloatVector *dist_coeffs() const;
};
} // namespace

#endif
