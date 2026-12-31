#ifndef OPENCV_ARUCO_INC__
#define OPENCV_ARUCO_INC__

// OpenCV 4.7 moved the ArUco and AprilTag dictionaries from the contrib module aruco, which
// JetPack's OpenCV doesn't have, to objdetect. It also renamed the enum of their names.
#include <opencv2/core/version.hpp>
#if (CV_VERSION_MAJOR > 4) || ((CV_VERSION_MAJOR == 4) && (CV_VERSION_MINOR >= 7))
#include <opencv2/objdetect/aruco_dictionary.hpp>
using ArucoDictionaryName = cv::aruco::PredefinedDictionaryType;
#else
#include <opencv2/aruco/dictionary.hpp>
using ArucoDictionaryName = cv::aruco::PREDEFINED_DICTIONARY_NAME;
#endif

#endif
