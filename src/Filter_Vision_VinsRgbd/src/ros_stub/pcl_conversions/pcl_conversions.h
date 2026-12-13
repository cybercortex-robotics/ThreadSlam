// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <pcl_conversions/pcl_conversions.h> (ROS): see pcl/point_cloud.h in this folder. The dense map is
// converted to a message for display only; nothing to convert here.

#ifndef CYC_VINS_PCL_CONVERSIONS_STUB_H_
#define CYC_VINS_PCL_CONVERSIONS_STUB_H_

#include "../pcl/point_cloud.h"
#include "../sensor_msgs/PointCloud2.h"

namespace pcl
{
    template <typename PointT>
    void toROSMsg(const PointCloud<PointT>&, sensor_msgs::PointCloud2&) {}
}

#endif // CYC_VINS_PCL_CONVERSIONS_STUB_H_
