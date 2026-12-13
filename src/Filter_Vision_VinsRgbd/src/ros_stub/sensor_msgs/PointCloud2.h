// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <sensor_msgs/PointCloud2.h>: see ros/ros.h in this folder. The dense map of the pose graph is
// published in it; that map is not built here (see VinsPoseGraphBridge.cpp), the message carries no points.

#ifndef CYC_VINS_ROS_STUB_SENSOR_MSGS_POINTCLOUD2_H_
#define CYC_VINS_ROS_STUB_SENSOR_MSGS_POINTCLOUD2_H_

#include "../std_msgs/Header.h"

namespace sensor_msgs
{
    struct PointCloud2
    {
        std_msgs::Header header;
    };
}

#endif // CYC_VINS_ROS_STUB_SENSOR_MSGS_POINTCLOUD2_H_
