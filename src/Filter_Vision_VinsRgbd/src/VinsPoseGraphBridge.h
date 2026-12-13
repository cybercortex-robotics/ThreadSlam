// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// The loop closure of VINS-RGBD (its pose_graph node) behind a plain interface.
//
// Upstream, the pose graph is a third ROS node. It receives the keyframes of the estimator (pose, the 2D-3D points
// of the window and the image), detects loops with DBoW2 on BRIEF descriptors, verifies them with a PnP RANSAC,
// sends the matches back to the estimator (fast relocalization, "match_points") and optimizes a 4-DoF pose graph in
// a thread of its own. Its output is the drift correction it applies to the estimator's odometry, and the keyframe
// poses after its optimizations.
//
// Its headers declare globals of the same names as the estimator's (ROW, COL, VINS_RESULT_PATH), with other types
// for ROW and COL: as for the tracker (VinsFeatureTrackerBridge.h), they stay on the bridge's side, and the adapter
// sees only this file.

#ifndef CYC_VINS_POSE_GRAPH_BRIDGE_H_
#define CYC_VINS_POSE_GRAPH_BRIDGE_H_

#include <string>
#include <vector>
#include <Eigen/Core>
#include <opencv2/core.hpp>

namespace cyc_vins
{
    // One point of a keyframe, as the estimator node publishes it ("keyframe_point", float values)
    struct KeyframePoint
    {
        float   x, y, z;    // landmark in the world frame of the odometry
        float   nx, ny;     // its observation in the keyframe, on the normalized image plane
        float   u, v;       // the same, in pixels
        double  id;         // feature id
    };

    // A keyframe: the second newest window frame after a MARGIN_OLD step (pubKeyframe() of visualization.cpp)
    struct KeyframeInput
    {
        double                      t = 0.;     // its header stamp in the estimator
        Eigen::Vector3d             P;          // IMU pose in the world frame of the odometry (Ps, Rs)
        Eigen::Matrix3d             R;
        Eigen::Vector3d             tic;        // camera in the IMU frame: the estimator's extrinsic ("extrinsic"
        Eigen::Matrix3d             ric;        // topic, which the pose graph uses in its PnP)
        cv::Mat                     image;      // CV_8UC1, the image of that frame
        std::vector<KeyframePoint>  points;
        int                         tag = 0;    // the caller's, given back with the keyframe by finish()
    };

    // The matches of a loop for the fast relocalization of the estimator ("match_points"), as the estimator node
    // reads them: points[i] = (x, y) of the match in the old keyframe on the normalized plane, and the feature id;
    // channel = position (3) and quaternion w x y z (4) of the old keyframe, and the index of the current keyframe.
    struct ReloMatch
    {
        double                          t = 0.;     // stamp of the current keyframe (a window frame)
        std::vector<Eigen::Vector3d>    points;
        double                          channel[8] = { 0., 0., 0., 0., 0., 0., 0., 0. };
    };

    // A keyframe of the pose graph at the end of the run
    struct KeyframeResult
    {
        double          t = 0.;
        int             tag = 0;
        Eigen::Vector3d P_vio;  // the odometry pose it was created with (IMU in the world frame of the odometry)
        Eigen::Matrix3d R_vio;
        Eigen::Vector3d P;      // its pose after the last optimization (IMU in the world frame of the pose graph)
        Eigen::Matrix3d R;
    };

    class CPoseGraphBridge
    {
    public:
        CPoseGraphBridge();
        ~CPoseGraphBridge();
        CPoseGraphBridge(const CPoseGraphBridge&) = delete;
        CPoseGraphBridge& operator=(const CPoseGraphBridge&) = delete;

        // Reads the loop closure settings of the VINS-RGBD configuration file (main() of pose_graph_node.cpp). With
        // loop_closure: 0 nothing else happens and enabled() stays false; otherwise the vocabulary is loaded and the
        // pose graph started.
        bool init(const std::string& _config_file, std::string& _out_error);
        bool enabled() const;

        // A keyframe of the estimator, with its image (moved out of _kf). The first ones are skipped, as upstream;
        // the others are processed in the bridge's thread (process() of pose_graph_node.cpp).
        void add_keyframe(KeyframeInput& _kf);

        // The estimator's refinement of a loop it was given matches for ("relo_relative_pose"): relative position
        // (3), quaternion w x y z (4) and relative yaw [deg] of the current keyframe in the old one. Processed in the
        // bridge's thread, in order with the keyframes.
        void update_loop(const int _index, const double _loop_info[8]);

        // The image stream jumped (new_sequence() of pose_graph_node.cpp): the next keyframes start a new sequence
        void new_sequence();

        // The newest matches the pose graph published since the last call, if any
        bool take_relo_match(ReloMatch& _out);

        // The correction the pose graph applies to the odometry (vio_callback() of pose_graph_node.cpp): a pose of
        // the odometry world maps to R * p + t in the pose graph world
        void correction(Eigen::Matrix3d& _out_R, Eigen::Vector3d& _out_t) const;

        // At the end of the run: processes the keyframes still queued, waits for the optimization of the last loop,
        // and returns the keyframes, oldest first. The pose graph itself is left to the end of the process: its
        // optimization thread never returns.
        void finish(std::vector<KeyframeResult>& _out_keyframes);

        int num_keyframes() const;  // keyframes in the pose graph
        int num_loops() const;      // loops found (each followed by an optimization)

    private:
        struct Impl;
        Impl* m_pImpl;
    };
}

#endif // CYC_VINS_POSE_GRAPH_BRIDGE_H_
