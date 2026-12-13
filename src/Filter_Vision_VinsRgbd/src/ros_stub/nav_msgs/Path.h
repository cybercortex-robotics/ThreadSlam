// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <nav_msgs/Path.h>: see ros/ros.h in this folder. The pose graph keeps its keyframe paths in it.

#ifndef CYC_VINS_ROS_STUB_NAV_MSGS_PATH_H_
#define CYC_VINS_ROS_STUB_NAV_MSGS_PATH_H_

#include "../geometry_msgs/messages.h"
#include <vector>

namespace nav_msgs
{
    struct Path
    {
        std_msgs::Header                        header;
        std::vector<geometry_msgs::PoseStamped> poses;
    };
}

#endif // CYC_VINS_ROS_STUB_NAV_MSGS_PATH_H_
