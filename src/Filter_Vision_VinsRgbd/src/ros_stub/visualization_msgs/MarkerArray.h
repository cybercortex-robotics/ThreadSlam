// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <visualization_msgs/MarkerArray.h>: see Marker.h in this folder.

#ifndef CYC_VINS_ROS_STUB_VISUALIZATION_MSGS_MARKERARRAY_H_
#define CYC_VINS_ROS_STUB_VISUALIZATION_MSGS_MARKERARRAY_H_

#include "Marker.h"
#include <vector>

namespace visualization_msgs
{
    struct MarkerArray
    {
        std::vector<Marker> markers;
    };
}

#endif // CYC_VINS_ROS_STUB_VISUALIZATION_MSGS_MARKERARRAY_H_
