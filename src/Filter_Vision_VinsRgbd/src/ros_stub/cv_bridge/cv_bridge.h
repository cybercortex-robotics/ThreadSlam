// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <cv_bridge/cv_bridge.h>: see ros/ros.h in this folder. The pose graph converts its loop match images
// to messages (only with save_image: 1); the message here carries the size and the encoding, not the pixels.

#ifndef CYC_VINS_ROS_STUB_CV_BRIDGE_H_
#define CYC_VINS_ROS_STUB_CV_BRIDGE_H_

#include "../sensor_msgs/Image.h"
#include <memory>
#include <string>
#include <opencv2/core.hpp>

namespace cv_bridge
{
    class CvImage
    {
    public:
        CvImage() {}
        CvImage(const std_msgs::Header& _header, const std::string& _encoding, const cv::Mat& _image)
            : header(_header), encoding(_encoding), image(_image) {}

        sensor_msgs::ImagePtr toImageMsg() const
        {
            sensor_msgs::ImagePtr message(new sensor_msgs::Image());
            message->header = header;
            message->encoding = encoding;
            message->height = static_cast<uint32_t>(image.rows);
            message->width = static_cast<uint32_t>(image.cols);
            return message;
        }

        std_msgs::Header    header;
        std::string         encoding;
        cv::Mat             image;
    };

    typedef std::shared_ptr<CvImage> CvImagePtr;
    typedef std::shared_ptr<const CvImage> CvImageConstPtr;
}

#endif // CYC_VINS_ROS_STUB_CV_BRIDGE_H_
