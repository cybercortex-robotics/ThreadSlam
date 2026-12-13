// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <pcl/point_cloud.h> (PCL), for the pose graph of VINS-RGBD: see ros/ros.h in this folder.
//
// The pose graph builds a dense map of the scene from the depth images of its keyframes, in a PCL octree. That map
// is a mapping output and has no effect on the poses; it is not built here (the bridge gives the keyframes no
// depth points, see VinsPoseGraphBridge.cpp). This header and pcl/octree/octree.h provide the types the pose graph
// names, without the PCL library.

#ifndef CYC_VINS_PCL_STUB_POINT_CLOUD_H_
#define CYC_VINS_PCL_STUB_POINT_CLOUD_H_

#include <cstdint>
#include <memory>
#include <vector>

namespace pcl
{
    struct PointXYZ
    {
        PointXYZ() : x(0.f), y(0.f), z(0.f) {}
        PointXYZ(const float _x, const float _y, const float _z) : x(_x), y(_y), z(_z) {}
        float x, y, z;
    };

    template <typename PointT>
    class PointCloud
    {
    public:
        typedef std::shared_ptr<PointCloud<PointT> > Ptr;
        typedef std::shared_ptr<const PointCloud<PointT> > ConstPtr;
        typedef typename std::vector<PointT>::iterator iterator;
        typedef typename std::vector<PointT>::const_iterator const_iterator;

        PointCloud() : width(0), height(0) {}

        iterator        begin() { return points.begin(); }
        iterator        end() { return points.end(); }
        const_iterator  begin() const { return points.begin(); }
        const_iterator  end() const { return points.end(); }
        size_t          size() const { return points.size(); }
        bool            empty() const { return points.empty(); }
        void            push_back(const PointT& _point) { points.push_back(_point); }
        void            clear() { points.clear(); }

        std::vector<PointT> points;
        uint32_t            width;
        uint32_t            height;
    };
}

#endif // CYC_VINS_PCL_STUB_POINT_CLOUD_H_
