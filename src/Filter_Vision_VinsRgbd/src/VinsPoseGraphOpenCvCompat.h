// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Force-included (-include) into the sources of the pose graph of VINS-RGBD (see CMakeLists.txt). They use three
// constants of OpenCV's C API, CV_FONT_HERSHEY_SIMPLEX, CV_GRAY2RGB and CV_RGB2GRAY, which <opencv2/opencv.hpp>
// no longer brings since OpenCV 4: they are in OpenCV's C headers, included here. Without those headers, the
// constants are defined from their C++ names.

#ifndef CYC_VINS_POSE_GRAPH_OPENCV_COMPAT_H_
#define CYC_VINS_POSE_GRAPH_OPENCV_COMPAT_H_

#ifdef __cplusplus

#include <opencv2/core/version.hpp>

#if CV_VERSION_MAJOR >= 4
#if defined(__has_include)
#if __has_include(<opencv2/imgproc/imgproc_c.h>)
#include <opencv2/imgproc/imgproc_c.h>      // CV_FONT_HERSHEY_SIMPLEX, and types_c.h: CV_GRAY2RGB, CV_RGB2GRAY
#define CYC_VINS_OPENCV_C_CONSTANTS 1
#endif
#endif
#ifndef CYC_VINS_OPENCV_C_CONSTANTS
#include <opencv2/imgproc.hpp>
#define CV_FONT_HERSHEY_SIMPLEX cv::FONT_HERSHEY_SIMPLEX
#define CV_GRAY2RGB             cv::COLOR_GRAY2RGB
#define CV_RGB2GRAY             cv::COLOR_RGB2GRAY
#endif
#endif // OpenCV 4

#endif // __cplusplus

#endif // CYC_VINS_POSE_GRAPH_OPENCV_COMPAT_H_
