// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <nav_msgs/Odometry.h>: see ros/ros.h in this folder. Included by the pose graph's header; the
// odometry messages between the estimator and the pose graph are function calls of the adapter here.

#ifndef CYC_VINS_ROS_STUB_NAV_MSGS_ODOMETRY_H_
#define CYC_VINS_ROS_STUB_NAV_MSGS_ODOMETRY_H_

#include "../geometry_msgs/messages.h"
#include <string>

namespace nav_msgs
{
    struct Odometry
    {
        std_msgs::Header                    header;
        std::string                         child_frame_id;
        geometry_msgs::PoseWithCovariance   pose;
        geometry_msgs::TwistWithCovariance  twist;
    };
}

#endif // CYC_VINS_ROS_STUB_NAV_MSGS_ODOMETRY_H_
