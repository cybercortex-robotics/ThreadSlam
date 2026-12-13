// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for the geometry_msgs types the pose graph of VINS-RGBD uses: see ros/ros.h in this folder. One file
// for all of them (ROS has one per type); the per-type headers that upstream includes forward to it.

#ifndef CYC_VINS_ROS_STUB_GEOMETRY_MSGS_MESSAGES_H_
#define CYC_VINS_ROS_STUB_GEOMETRY_MSGS_MESSAGES_H_

#include "../std_msgs/Header.h"

namespace geometry_msgs
{
    struct Point
    {
        Point() : x(0.), y(0.), z(0.) {}
        double x, y, z;
    };

    struct Point32
    {
        Point32() : x(0.f), y(0.f), z(0.f) {}
        float x, y, z;
    };

    struct Vector3
    {
        Vector3() : x(0.), y(0.), z(0.) {}
        double x, y, z;
    };

    struct Quaternion
    {
        Quaternion() : x(0.), y(0.), z(0.), w(1.) {}
        double x, y, z, w;
    };

    struct Pose
    {
        Point       position;
        Quaternion  orientation;
    };

    struct PoseWithCovariance
    {
        Pose pose;
    };

    struct Twist
    {
        Vector3 linear;
        Vector3 angular;
    };

    struct TwistWithCovariance
    {
        Twist twist;
    };

    struct PoseStamped
    {
        std_msgs::Header    header;
        Pose                pose;
    };

    struct PointStamped
    {
        std_msgs::Header    header;
        Point               point;
    };
}

#endif // CYC_VINS_ROS_STUB_GEOMETRY_MSGS_MESSAGES_H_
