// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <sensor_msgs/Image.h>: see ros/ros.h in this folder. The pose graph publishes its loop match images
// in it (only with save_image: 1); the images go to the keyframes as cv::Mat here.

#ifndef CYC_VINS_ROS_STUB_SENSOR_MSGS_IMAGE_H_
#define CYC_VINS_ROS_STUB_SENSOR_MSGS_IMAGE_H_

#include "../std_msgs/Header.h"
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sensor_msgs
{
    struct Image
    {
        Image() : height(0), width(0), is_bigendian(0), step(0) {}

        std_msgs::Header        header;
        uint32_t                height;
        uint32_t                width;
        std::string             encoding;
        uint8_t                 is_bigendian;
        uint32_t                step;
        std::vector<uint8_t>    data;
    };

    typedef std::shared_ptr<Image> ImagePtr;
    typedef std::shared_ptr<const Image> ImageConstPtr;
}

#endif // CYC_VINS_ROS_STUB_SENSOR_MSGS_IMAGE_H_
