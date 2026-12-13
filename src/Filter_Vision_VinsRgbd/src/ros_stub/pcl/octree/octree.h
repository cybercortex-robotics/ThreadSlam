// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <pcl/octree/octree.h> (PCL): see pcl/point_cloud.h in this folder. The octree of the dense map
// holds no points: the keyframes bring none, and a point added anyway is dropped.

#ifndef CYC_VINS_PCL_STUB_OCTREE_H_
#define CYC_VINS_PCL_STUB_OCTREE_H_

#include "../point_cloud.h"

namespace pcl
{
    namespace octree
    {
        template <typename PointT>
        class OctreePointCloudDensity
        {
        public:
            typedef typename PointCloud<PointT>::Ptr PointCloudPtr;
            typedef typename PointCloud<PointT>::ConstPtr PointCloudConstPtr;

            explicit OctreePointCloudDensity(const double _resolution) : m_Resolution(_resolution) {}

            void                setInputCloud(const PointCloudConstPtr& _cloud) { m_Input = _cloud; }
            PointCloudConstPtr  getInputCloud() const { return m_Input; }
            void                addPointsFromInputCloud() {}
            void                defineBoundingBox(double, double, double, double, double, double) {}
            void                deleteTree() {}
            void                addPointToCloud(const PointT&, PointCloudPtr) {}
            unsigned int        getVoxelDensityAtPoint(const PointT&) const { return 0; }
            double              getResolution() const { return m_Resolution; }

        private:
            double              m_Resolution;
            PointCloudConstPtr  m_Input;
        };
    }
}

#endif // CYC_VINS_PCL_STUB_OCTREE_H_
