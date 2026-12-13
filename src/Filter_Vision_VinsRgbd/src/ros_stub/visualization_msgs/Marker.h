// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <visualization_msgs/Marker.h>: see ros/ros.h in this folder. Named by the members of the pose
// graph's display class (utility/CameraPoseVisualization.h), whose methods are no-ops here (VinsPoseGraphBridge.cpp).

#ifndef CYC_VINS_ROS_STUB_VISUALIZATION_MSGS_MARKER_H_
#define CYC_VINS_ROS_STUB_VISUALIZATION_MSGS_MARKER_H_

#include "../geometry_msgs/messages.h"
#include "../std_msgs/ColorRGBA.h"
#include <string>
#include <vector>

namespace visualization_msgs
{
    struct Marker
    {
        Marker() : id(0) {}

        std_msgs::Header                    header;
        std::string                         ns;
        int                                 id;
        std::vector<geometry_msgs::Point>   points;
        std::vector<std_msgs::ColorRGBA>    colors;
    };
}

#endif // CYC_VINS_ROS_STUB_VISUALIZATION_MSGS_MARKER_H_
