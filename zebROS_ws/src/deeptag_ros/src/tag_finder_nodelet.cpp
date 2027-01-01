// Finds tags with the TagFinder network and reads them with the DeepTag decoder.
// A replacement for gpu_apriltag's nodelet : the topics, service, parameters and the contents of the messages are the same.
// The detector in DeeptagRosNodelet is older and much slower.
#include <algorithm>
#include <array>
#include <limits>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <nodelet/nodelet.h>
#include <pluginlib/class_list_macros.h>
#include <ros/package.h>
#include <ros/ros.h>
#include <sensor_msgs/CameraInfo.h>
#include <sensor_msgs/image_encodings.h>

#include "apriltag_msgs/ApriltagArrayStamped.h"
#include "field_obj/TFDetection.h"
#include "gpu_apriltag_msgs/SetAllowedTags.h"

#include "deeptag_ros/cuda_event_timing.h"
#include "deeptag_ros/cuda_utils.h"
#include "deeptag_ros/gpu_image_wrapper.h"
#include "deeptag_ros/marker_dict.h"
#include "deeptag_ros/stag_decoder.h"
#include "deeptag_ros/tag_finder.h"

namespace deeptag_ros
{
using Corners = std::array<cv::Point2d, 4>;

// A tag which has been read. Corners are in the order and the coordinates used by the apriltag library :
// counter-clockwise from the bottom left of the upright tag, with 0,0 the corner of the top left pixel rather than its center
struct FoundTag
{
    int m_id;
    Corners m_corners;
    Corners m_undistortedCorners;
    cv::Point2d m_center;
};

// Everything which depends on the size of the images and the lens
class TagReader
{
public:
    TagReader(const std::string &modelPath, const std::string &decoderModel, const sensor_msgs::CameraInfo &cameraInfo, const cv::Size &size, const float minScore)
        : m_cameraMatrix{getCameraMatrix(cameraInfo)}
        , m_distCoeffs{getDistCoeffs(cameraInfo)}
        , m_decoder{m_markerDict, m_cameraMatrix, m_distCoeffs, m_timings}
        , m_finder{modelPath, static_cast<size_t>(size.width), static_cast<size_t>(size.height), minScore}
    {
        m_timings.setEnabled(false);
        m_decoder.initEngine(modelPath, decoderModel, Precision::FP16);
    }

    // image - 8 bit gray
    // unread - set to the outlines of everything which looked like a tag but doesn't have one of the legal ids
    std::vector<FoundTag> read(const cv::Mat &image, const std::set<int> &legalTags, std::vector<Corners> &unread)
    {
        m_image.upload(image, m_decoder.getCudaStream());
        cudaSafeCall(cudaStreamSynchronize(m_decoder.getCudaStream()));
        std::vector<Corners> rois;
        for (const auto &outline : m_finder.find(m_image.getView()))
        {
            rois.push_back(outline.m_corners);
        }

        std::vector<FoundTag> tags;
        unread.clear();
        if (rois.empty())
        {
            return tags;
        }
        const auto decoded = m_decoder.decodeTags({{m_image.getView()}}, rois, {});
        for (size_t i = 0; i < decoded.size(); i++)
        {
            const auto &tag = decoded[i][1];
            if (!tag.m_isValid || (legalTags.count(tag.m_tagId) == 0) || isCutOff(tag.m_roi, image.size()))
            {
                unread.push_back(rois[i]);
                continue;
            }
            FoundTag found;
            found.m_id = tag.m_tagId;
            for (size_t c = 0; c < found.m_corners.size(); c++)
            {
                found.m_corners[c] = tag.m_roi[(3 - c + tag.m_mainIdx) % 4] + cv::Point2d{.5, .5};
            }
            found.m_center = crossing(found.m_corners);
            // The best outlines are first
            if (std::any_of(tags.cbegin(), tags.cend(), [&found](const FoundTag &t) { return isSame(t, found); }))
            {
                continue;
            }
            if (!undistort(found.m_corners, found.m_undistortedCorners))
            {
                unread.push_back(rois[i]);
                continue;
            }
            tags.push_back(found);
        }
        return tags;
    }

private:
    static constexpr double BORDER = 5.; // pixels, same as gpu_apriltag

    static cv::Mat getCameraMatrix(const sensor_msgs::CameraInfo &cameraInfo)
    {
        return (cv::Mat_<double>(3, 3) << cameraInfo.K[0], 0, cameraInfo.K[2],
                                          0, cameraInfo.K[4], cameraInfo.K[5],
                                          0, 0, 1);
    }

    static cv::Mat getDistCoeffs(const sensor_msgs::CameraInfo &cameraInfo)
    {
        cv::Mat distCoeffs = cv::Mat::zeros(1, 8, CV_64FC1);
        for (size_t i = 0; i < std::min<size_t>(8, cameraInfo.D.size()); i++)
        {
            distCoeffs.at<double>(0, i) = cameraInfo.D[i];
        }
        return distCoeffs;
    }

    // Corners right at the edge of the image are often those of a tag which is partly outside of it
    static bool isCutOff(const Corners &corners, const cv::Size &size)
    {
        return std::any_of(corners.cbegin(), corners.cend(), [&size](const cv::Point2d &c)
                           { return !((c.x >= BORDER) && (c.y >= BORDER) && (c.x <= size.width - BORDER) && (c.y <= size.height - BORDER)); });
    }

    // Where the diagonals cross, which is the center of the tag no matter how much it is turned
    static cv::Point2d crossing(const Corners &c)
    {
        const auto d0 = c[2] - c[0];
        const auto d1 = c[3] - c[1];
        const double det = d0.cross(d1);
        return (std::abs(det) < 1e-9) ? (c[0] + c[1] + c[2] + c[3]) / 4. : c[0] + d0 * ((c[1] - c[0]).cross(d1) / det);
    }

    // Two outlines for a single tag in the image, rather than two tags with the same id
    static bool isSame(const FoundTag &a, const FoundTag &b)
    {
        return (a.m_id == b.m_id) && (cv::norm(a.m_center - b.m_center) < std::max(cv::norm(a.m_corners[0] - a.m_corners[2]), cv::norm(b.m_corners[0] - b.m_corners[2])) / 2.);
    }

    // Returns false if it doesn't work, which can happen far from the center of a wide lens
    bool undistort(const Corners &corners, Corners &undistorted) const
    {
        const std::vector<cv::Point2d> in(corners.cbegin(), corners.cend());
        std::vector<cv::Point2d> rays;
        cv::undistortPoints(in, rays, m_cameraMatrix, m_distCoeffs, cv::noArray(), cv::noArray(), cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 100, 1e-6));
        std::vector<cv::Point3d> points;
        for (const auto &r : rays)
        {
            points.emplace_back(r.x, r.y, 1.);
        }
        std::vector<cv::Point2d> back;
        cv::projectPoints(points, cv::Vec3d::zeros(), cv::Vec3d::zeros(), m_cameraMatrix, m_distCoeffs, back);
        for (size_t i = 0; i < in.size(); i++)
        {
            if (!(cv::norm(back[i] - in[i]) < .1))
            {
                return false;
            }
            undistorted[i] = cv::Point2d{rays[i].x * m_cameraMatrix.at<double>(0, 0) + m_cameraMatrix.at<double>(0, 2),
                                         rays[i].y * m_cameraMatrix.at<double>(1, 1) + m_cameraMatrix.at<double>(1, 2)};
        }
        return true;
    }

    const cv::Mat m_cameraMatrix;
    const cv::Mat m_distCoeffs;
    Timings m_timings;
    ArucoMarkerDict<6> m_markerDict{cv::aruco::DICT_APRILTAG_36h11};
    ArucoSTagDecoder<6> m_decoder;
    TagFinder m_finder;
    GpuImageWrapper m_image;
};

class TagFinderNodelet : public nodelet::Nodelet
{
public:
    TagFinderNodelet(void) = default;
    ~TagFinderNodelet() override = default;

private:
    void onInit() override
    {
        nh_ = getMTPrivateNodeHandle();
        auto base_nh = getNodeHandle();

        std::vector<int> legal_tags;
        nh_.param<std::vector<int>>("legal_tags", legal_tags, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22});
        setLegalTags(legal_tags);
        nh_.param("min_score", min_score_, min_score_);
        nh_.param("model_path", model_path_, ros::package::getPath("deeptag_ros") + "/models");
        nh_.param("decode_onnx_model_filename", decoder_model_, decoder_model_);

        pub_apriltag_detections_ = nh_.advertise<apriltag_msgs::ApriltagArrayStamped>("tags", 1);
        // To publish to a topic that screen to world can use directly
        pub_objdetect_ = nh_.advertise<field_obj::TFDetection>("tag_detection_msg", 1);
        image_transport::ImageTransport it(nh_);
        pub_debug_image_ = it.advertise("debug_image", 1);
        set_allowed_tags_service_ = nh_.advertiseService("set_allowed_tags_service", &TagFinderNodelet::setAllowedTagsCallback, this);

        image_transport::ImageTransport base_it(base_nh);
        camera_sub_ = base_it.subscribeCamera("image_raw", 1, &TagFinderNodelet::callback, this);
    }

    void callback(const sensor_msgs::ImageConstPtr &image, const sensor_msgs::CameraInfoConstPtr &camera_info)
    {
        // Converting 16 bits to 8 would need to know how many of them the camera uses
        if (sensor_msgs::image_encodings::bitDepth(image->encoding) != 8)
        {
            NODELET_ERROR_STREAM_THROTTLE(1.0, "Unsupported image encoding " << image->encoding);
            return;
        }
        if ((camera_info->K[0] == 0) || (camera_info->K[4] == 0))
        {
            NODELET_ERROR_STREAM_THROTTLE(1.0, "Camera info not available - make sure .yaml file is loaded from ~/.ros/camera_info/filename.yaml.");
            return;
        }
        // Doesn't copy images which are gray already
        const auto cv_frame = cv_bridge::toCvShare(image, sensor_msgs::image_encodings::MONO8);
        const cv::Mat gray = cv_frame->image.isContinuous() ? cv_frame->image : cv_frame->image.clone();

        if (!reader_ || (size_ != gray.size()))
        {
            // Nodelets for several cameras share the TensorRT engine files. Let the first one build them
            static std::mutex engine_mutex;
            std::scoped_lock lock(engine_mutex);
            NODELET_INFO_STREAM("Loading the tag finder for " << gray.cols << "x" << gray.rows << " images. This takes minutes if there isn't a TensorRT engine yet");
            try
            {
                reader_.reset();
                reader_ = std::make_unique<TagReader>(model_path_, decoder_model_, *camera_info, gray.size(), min_score_);
            }
            catch (const std::exception &e)
            {
                NODELET_ERROR_STREAM_THROTTLE(1.0, "Can't load the tag finder : " << e.what());
                return;
            }
            size_ = gray.size();
        }

        std::vector<Corners> unread;
        const auto tags = reader_->read(gray, getLegalTags(), unread);

        apriltag_msgs::ApriltagArrayStamped apriltag_array;
        apriltag_array.header = image->header;
        apriltag_array.header.frame_id = camera_info->header.frame_id;
        field_obj::TFDetection objdetect_msg;
        objdetect_msg.header = apriltag_array.header;
        for (const auto &tag : tags)
        {
            apriltag_array.apriltags.emplace_back();
            auto &msg = apriltag_array.apriltags.back();
            msg.id = tag.m_id;
            msg.family = "36h11";
            msg.center.x = tag.m_center.x;
            msg.center.y = tag.m_center.y;

            double br_x = -std::numeric_limits<double>::max();
            double br_y = -std::numeric_limits<double>::max();
            double tl_x =  std::numeric_limits<double>::max();
            double tl_y =  std::numeric_limits<double>::max();
            for (size_t i = 0; i < msg.corners.size(); i++)
            {
                const auto &corner = tag.m_undistortedCorners[i];
                msg.corners[i].x = corner.x;
                msg.corners[i].y = corner.y;
                br_x = std::max(br_x, corner.x);
                br_y = std::max(br_y, corner.y);
                tl_x = std::min(tl_x, corner.x);
                tl_y = std::min(tl_y, corner.y);
            }

            objdetect_msg.objects.emplace_back();
            auto &obj = objdetect_msg.objects.back();
            obj.br.x = static_cast<float>(br_x);
            obj.br.y = static_cast<float>(br_y);
            obj.tl.x = static_cast<float>(tl_x);
            obj.tl.y = static_cast<float>(tl_y);
            obj.id = tag.m_id;
            obj.label = std::to_string(tag.m_id);
            obj.confidence = 1.0;
        }
        pub_apriltag_detections_.publish(apriltag_array);
        pub_objdetect_.publish(objdetect_msg);

        if (pub_debug_image_.getNumSubscribers() > 0)
        {
            auto debug_image = cv_bridge::toCvCopy(image, sensor_msgs::image_encodings::BGR8);
            for (const auto &corners : unread)
            {
                drawOutline(debug_image->image, corners, cv::Scalar(0, 166, 255));
            }
            for (const auto &tag : tags)
            {
                drawOutline(debug_image->image, tag.m_corners, cv::Scalar(0, 255, 0));
                cv::putText(debug_image->image, std::to_string(tag.m_id), tag.m_center, cv::FONT_HERSHEY_SIMPLEX, .75, cv::Scalar(0, 255, 0), 2);
            }
            pub_debug_image_.publish(debug_image->toImageMsg());
        }
    }

    bool setAllowedTagsCallback(gpu_apriltag_msgs::SetAllowedTags::Request &req, gpu_apriltag_msgs::SetAllowedTags::Response &res)
    {
        setLegalTags({req.allowed_tags.cbegin(), req.allowed_tags.cend()});
        res.success = true;
        return true;
    }

    void setLegalTags(const std::vector<int> &tags)
    {
        std::stringstream s;
        std::copy(tags.cbegin(), tags.cend(), std::ostream_iterator<int>(s, " "));
        NODELET_INFO_STREAM("Allowed tags: " << s.str());
        std::scoped_lock lock(legal_tags_mutex_);
        legal_tags_ = {tags.cbegin(), tags.cend()};
    }

    std::set<int> getLegalTags(void)
    {
        std::scoped_lock lock(legal_tags_mutex_);
        return legal_tags_;
    }

    static void drawOutline(cv::Mat &image, const Corners &corners, const cv::Scalar &color)
    {
        for (size_t i = 0; i < corners.size(); i++)
        {
            cv::line(image, corners[i], corners[(i + 1) % corners.size()], color, 2);
        }
    }

    ros::NodeHandle nh_;
    image_transport::CameraSubscriber camera_sub_;
    image_transport::Publisher pub_debug_image_;
    ros::Publisher pub_apriltag_detections_;
    ros::Publisher pub_objdetect_;
    ros::ServiceServer set_allowed_tags_service_; // service for receiving commands listing allowed apriltags

    std::mutex legal_tags_mutex_; // the service and the images are handled by different threads
    std::set<int> legal_tags_;
    float min_score_{.3f};
    std::string model_path_;
    std::string decoder_model_{"apriltag_decoder_mono_2026.onnx"};

    cv::Size size_;
    std::unique_ptr<TagReader> reader_;
};
}

PLUGINLIB_EXPORT_CLASS(deeptag_ros::TagFinderNodelet, nodelet::Nodelet)
