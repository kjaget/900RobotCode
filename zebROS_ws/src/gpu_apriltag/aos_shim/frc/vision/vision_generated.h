// Stands in for the header aos generates from frc/vision/vision.fbs, so building the detector doesn't need
// aos's build system. The detector only uses this enum. The values are the ones in vision.fbs
#ifndef GPU_APRILTAG_AOS_SHIM_VISION_GENERATED_INC__
#define GPU_APRILTAG_AOS_SHIM_VISION_GENERATED_INC__

#include <cstdint>

namespace frc::vision
{
enum class ImageFormat : uint8_t
{
    YUYV422 = 0,
    MJPEG = 1,
    MONO8 = 2,
    MONO16 = 3,
    BGR8 = 4,
    BGRA8 = 5,
};

inline const char *EnumNameImageFormat(const ImageFormat format)
{
    switch (format)
    {
        case ImageFormat::YUYV422:
            return "YUYV422";
        case ImageFormat::MJPEG:
            return "MJPEG";
        case ImageFormat::MONO8:
            return "MONO8";
        case ImageFormat::MONO16:
            return "MONO16";
        case ImageFormat::BGR8:
            return "BGR8";
        case ImageFormat::BGRA8:
            return "BGRA8";
    }
    return "";
}
} // namespace

#endif
