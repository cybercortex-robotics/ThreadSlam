// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <sensor_msgs/PointCloud.h>: see ros/ros.h in this folder. The pose graph publishes the matches of a
// loop in it ("match_points"), for the fast relocalization of the estimator.

#ifndef CYC_VINS_ROS_STUB_SENSOR_MSGS_POINTCLOUD_H_
#define CYC_VINS_ROS_STUB_SENSOR_MSGS_POINTCLOUD_H_

#include "../geometry_msgs/messages.h"
#include <string>
#include <vector>

namespace sensor_msgs
{
    struct ChannelFloat32
    {
        std::string         name;
        std::vector<float>  values;
    };

    struct PointCloud
    {
        std_msgs::Header                    header;
        std::vector<geometry_msgs::Point32> points;
        std::vector<ChannelFloat32>         channels;
    };
}

#endif // CYC_VINS_ROS_STUB_SENSOR_MSGS_POINTCLOUD_H_
