// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Adapter between CBaselineFilter and VINS-RGBD (https://github.com/STAR-Center/VINS-RGBD), RGB-D-inertial.
// Includes the estimator's headers and no CyC header (see BaselineTypes.h).
//
// Upstream is three ROS nodes: the feature tracker (KLT tracks with their depth), the estimator (sliding window
// optimization) and the pose graph (loop closure). The algorithm classes are used as they are; what is rewritten
// here is the glue of estimator_node.cpp: the pairing of the IMU samples with the feature frames, the
// interpolation of the IMU at the image time, the restart on a stream discontinuity, and the messages exchanged
// with the pose graph (VinsPoseGraphBridge.h): the keyframes (pubKeyframe() of visualization.cpp), the loop
// matches for the fast relocalization of the estimator and its result (pubRelocalization()).
//
// Output, with loop closure (loop_closure: 1, as in VINS-RGBD's RealSense configuration):
//   - published: the newest window state with the pose graph's current correction applied, the pose upstream
//     displays in real time (vio_callback() of pose_graph_node.cpp);
//   - final_trajectory, at shutdown: each published frame moved by the correction of the first pose graph keyframe
//     at or after it (of the same world frame of the odometry), after the pose graph's last optimization.
// Without loop closure (vins.loop_closure = 0): the odometry of the estimator, which is what the VINS-RGBD paper
// evaluates as VIO, and no final trajectory.
//
// Filter parameters (datablock configuration):
//   config            a native VINS-RGBD configuration file, used as it is. Without it, one is generated from the
//                     CyC calibration and written to <work_dir>/vins_rgbd.yaml
//   vins.<key>        overrides a key of the generated file, e.g. vins.max_cnt = 150, vins.freq = 10,
//                     vins.estimate_td = 0, vins.rolling_shutter = 1 (with vins.rolling_shutter_tr), vins.acc_n = 0.1,
//                     vins.loop_closure = 0
//   log_level         the estimator's, the tracker's and the pose graph's own messages in the CyC log, as
//                     "[VINS-RGBD] ..." lines: warn (default), info (initialization stages and their failures, failure
//                     detection, one timing line per estimator frame), debug (also several lines per frame), error,
//                     off. See ros_stub/ros/ros.h
//   final_trajectory  file that receives, at shutdown, the trajectory after the loop closures (TUM format, body
//                     poses, Unix times)

#include "estimator.h"      // vins_estimator/src/estimator.h

#include "VinsEstimatorParameters.h"
#include "VinsFeatureTrackerBridge.h"
#include "VinsPoseGraphBridge.h"
#include "IBaselineAdapter.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <new>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace
{
    std::string number(const double _value)
    {
        std::ostringstream s;
        s << std::setprecision(12) << _value;
        std::string out = s.str();
        if (out.find('.') == std::string::npos && out.find('e') == std::string::npos)
            out += ".0";
        return out;
    }

    bool file_exists(const std::string& _path)
    {
        std::ifstream f(_path.c_str());
        return f.good();
    }

    class CVinsRgbdAdapter : public cyc_baselines::IAdapter
    {
    public:
        ~CVinsRgbdAdapter() override { destroy_estimator(); }

        const char* name() const override { return "VINS-RGBD"; }

        bool init(const cyc_baselines::Calibration& _calib, const cyc_baselines::Params& _params, std::string& _out_error) override;
        bool uses_imu() const override { return true; }
        bool uses_depth() const override { return true; }
        bool wants_gray() const override { return true; }
        double imu_lookahead() const override;
        bool track(const cyc_baselines::Frame& _frame, const std::vector<cyc_baselines::ImuSample>& _imu, cyc_baselines::Output& _out) override;
        bool map_points(std::vector<double>& _out_xyz_Wa) override;
        void shutdown() override;

    private:
        bool write_config(const cyc_baselines::Calibration& _calib, const cyc_baselines::Params& _params, const std::string& _path) const;
        void destroy_estimator();
        void restart();
        void fill_output(const cyc_baselines::Frame& _frame, cyc_baselines::Output& _out);
        bool feature_in_world(const FeaturePerId& _feature, Eigen::Vector3d& _out_p_W) const;
        void send_keyframe();
        void write_final_trajectory(const std::vector<cyc_vins::KeyframeResult>& _keyframes);
        cyc_baselines::Mat4 body_pose(const Eigen::Matrix3d& _R_W_I, const Eigen::Vector3d& _P_W_I) const;

    private:
        Estimator*                      m_pEstimator = nullptr;
        cyc_vins::CFeatureTrackerBridge m_Tracker;
        cyc_vins::CPoseGraphBridge      m_PoseGraph;
        cyc_baselines::Mat4             m_T_I_B = cyc_baselines::mat4_identity();   // CyC body in the IMU frame
        bool                            m_bShutdown = false;

        // The images of the frames handed to the estimator, by header stamp: a keyframe goes to the pose graph with
        // its image (the pose graph node pairs them by stamp)
        std::deque<std::pair<double, cv::Mat> > m_FrameImages;

        // For the final trajectory: every published pose, as the odometry estimated it (IMU in the world frame of
        // m_Epoch) and as published (with the pose graph's correction of that moment)
        struct EvalPose
        {
            double          t;          // estimator time (the keyframes' stamps)
            double          t_abs;      // Unix time, for the file
            int             epoch;
            Eigen::Vector3d P;
            Eigen::Matrix3d R;
            Eigen::Vector3d P_published;
            Eigen::Matrix3d R_published;
        };
        std::vector<EvalPose>   m_EvalPoses;
        std::string             m_FinalTrajectoryPath;

        // The state of estimator_node.cpp
        std::deque<cyc_baselines::ImuSample> m_ImuBuf;
        double  m_CurrentTime = -1.;
        double  m_LastImuT = 0.;
        bool    m_bInitFeature = false;

        int     m_Epoch = 0;
        bool    m_bWasInitialized = false;

        // For display, as visualization.cpp's pubPointCloud: the landmarks leaving the window are accumulated
        // (its margin cloud), in the world frame of m_Epoch; map_points() adds those of the window
        static constexpr size_t MAX_MARGIN_CLOUD_POINTS = 100000;
        std::vector<double>     m_MarginCloud_W;    // x y z ...
    };

    // One file for the tracker, the camera model and the estimator, as upstream. The tuning values are those of
    // VINS-RGBD's own RealSense configuration (config/realsense/realsense_color_config.yaml), except the rolling
    // shutter model, which is off unless asked for (the D455 colour and infrared imagers are global shutter).
    bool CVinsRgbdAdapter::write_config(const cyc_baselines::Calibration& _calib, const cyc_baselines::Params& _params, const std::string& _path) const
    {
        std::vector<std::pair<std::string, std::string> > entries;
        const auto add = [&entries](const std::string& _key, const std::string& _value) { entries.emplace_back(_key, _value); };

        add("imu_topic", "\"/imu\"");
        add("image_topic", "\"/image\"");
        add("depth_topic", "\"/depth\"");
        add("output_path", "\"" + _calib.work_dir + "\"");

        add("image_width", std::to_string(_calib.width));
        add("image_height", std::to_string(_calib.height));

        add("estimate_extrinsic", "0");

        add("max_cnt", "200");
        add("min_dist", "15");
        add("freq", "10");
        add("F_threshold", "1.0");
        add("show_track", "0");
        add("equalize", "0");
        add("fisheye", "0");

        add("max_solver_time", "0.04");
        add("max_num_iterations", "8");
        add("keyframe_parallax", "10.0");

        add("acc_n", number(_calib.acc_noise));
        add("gyr_n", number(_calib.gyro_noise));
        add("acc_w", number(_calib.acc_walk));
        add("gyr_w", number(_calib.gyro_walk));
        add("g_norm", number(_calib.gravity));

        // The filter already shifted the image timestamps by its own offset: VINS starts from zero and refines
        add("estimate_td", "1");
        add("td", "0.0");

        add("rolling_shutter", "0");
        add("rolling_shutter_tr", "0.033");

        // Loop closure, as in the RealSense configuration; save_image (the loop match images, for display) is off
        add("loop_closure", "1");
        add("fast_relocalization", "1");
        add("load_previous_pose_graph", "0");
        add("pose_graph_save_path", "\"" + _calib.work_dir + "/pose_graph/\"");
        add("save_image", "0");

        const cyc_baselines::Params overrides = cyc_baselines::params_with_prefix(_params, "vins.");
        for (cyc_baselines::Params::const_iterator it = overrides.begin(); it != overrides.end(); ++it)
        {
            bool bReplaced = false;
            for (size_t i = 0; i < entries.size() && !bReplaced; ++i)
                if (entries[i].first == it->first)
                {
                    entries[i].second = it->second;
                    bReplaced = true;
                }
            if (!bReplaced)
                add(it->first, it->second);
        }

        std::ofstream f(_path.c_str(), std::ios::out | std::ios::trunc);
        if (!f.is_open())
            return false;

        f << "%YAML:1.0\n\n";
        f << "# Generated by Filter_Vision_VinsRgbd from the CyC calibration. Rewritten at every start.\n\n";
        for (size_t i = 0; i < entries.size(); ++i)
            f << entries[i].first << ": " << entries[i].second << "\n";

        // Camera model (camodocal)
        f << "\nmodel_type: PINHOLE\n";
        f << "camera_name: camera\n";
        f << "distortion_parameters:\n";
        f << "   k1: " << number(_calib.dist[0]) << "\n";
        f << "   k2: " << number(_calib.dist[1]) << "\n";
        f << "   p1: " << number(_calib.dist[2]) << "\n";
        f << "   p2: " << number(_calib.dist[3]) << "\n";
        f << "projection_parameters:\n";
        f << "   fx: " << number(_calib.fx) << "\n";
        f << "   fy: " << number(_calib.fy) << "\n";
        f << "   cx: " << number(_calib.cx) << "\n";
        f << "   cy: " << number(_calib.cy) << "\n";

        // Camera pose in the IMU frame: imu^R_cam, imu^T_cam
        const cyc_baselines::Mat4 T_I_C = cyc_baselines::mat4_mul(cyc_baselines::mat4_inv(_calib.T_B_I), _calib.T_B_C);
        f << "\nextrinsicRotation: !!opencv-matrix\n   rows: 3\n   cols: 3\n   dt: d\n   data: [";
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 3; ++c)
                f << number(T_I_C[r * 4 + c]) << ((r == 2 && c == 2) ? "" : ", ");
        f << "]\n";
        f << "extrinsicTranslation: !!opencv-matrix\n   rows: 3\n   cols: 1\n   dt: d\n   data: ["
          << number(T_I_C[3]) << ", " << number(T_I_C[7]) << ", " << number(T_I_C[11]) << "]\n";

        return f.good();
    }

    bool CVinsRgbdAdapter::init(const cyc_baselines::Calibration& _calib, const cyc_baselines::Params& _params, std::string& _out_error)
    {
        if (!_calib.has_imu || !_calib.has_depth)
        {
            _out_error = "VINS-RGBD needs an IMU and a depth image";
            return false;
        }

        m_T_I_B = cyc_baselines::mat4_inv(_calib.T_B_I);

        // Set first: the tracker already logs while it reads its camera model
        std::string log_level = cyc_baselines::param(_params, "log_level", "warn");
        if (!cyc_vins::set_log_level(log_level))
        {
            cyc_baselines::log_line(cyc_baselines::LogLevel::Warn, "VINS-RGBD: unknown log_level '" + log_level +
                "' (debug, info, warn, error, off): warn is used");
            log_level = "warn";
            cyc_vins::set_log_level(log_level);
        }

        std::string config = cyc_baselines::param(_params, "config");
        if (config.empty())
        {
            config = _calib.work_dir + "/vins_rgbd.yaml";
            if (!write_config(_calib, _params, config))
            {
                _out_error = "cannot write the configuration file '" + config + "'";
                return false;
            }
        }
        else if (!file_exists(config))
        {
            _out_error = "configuration file '" + config + "' not found";
            return false;
        }

        if (!cyc_vins::load_estimator_parameters(config, _out_error))
            return false;
        if (!m_Tracker.init(config, _out_error))
            return false;
        if (!m_PoseGraph.init(config, _out_error))
            return false;

        m_FinalTrajectoryPath = cyc_baselines::param(_params, "final_trajectory");

        // Upstream's estimator is a global object: its constructor relies on the pointers it owns starting as null.
        // The same holds here for memory that is zeroed before the object is built in it.
        destroy_estimator();
        void* memory = Eigen::internal::aligned_malloc(sizeof(Estimator));
        std::memset(memory, 0, sizeof(Estimator));
        m_pEstimator = new (memory) Estimator();
        m_pEstimator->setParameter();

        cyc_baselines::log_line(cyc_baselines::LogLevel::Info, "VINS-RGBD: configuration " + config + ", log_level " + log_level +
            ", loop closure " + (m_PoseGraph.enabled() ? "on" : "off"));
        if (!m_PoseGraph.enabled() && !m_FinalTrajectoryPath.empty())
            cyc_baselines::log_line(cyc_baselines::LogLevel::Warn, "VINS-RGBD: loop closure is off: no final trajectory is written");
        return true;
    }

    void CVinsRgbdAdapter::destroy_estimator()
    {
        if (m_pEstimator == nullptr)
            return;

        m_pEstimator->clearState();
        m_pEstimator->~Estimator();
        Eigen::internal::aligned_free(m_pEstimator);
        m_pEstimator = nullptr;
    }

    // restart_callback() of estimator_node.cpp
    // The pose graph node sees the same discontinuity of the image stream and starts a new sequence
    void CVinsRgbdAdapter::restart()
    {
        ROS_WARN("restart the estimator!");
        m_ImuBuf.clear();
        m_pEstimator->clearState();
        m_pEstimator->setParameter();
        m_CurrentTime = -1.;
        m_LastImuT = 0.;

        m_FrameImages.clear();
        m_PoseGraph.new_sequence();
    }

    // The estimator integrates the IMU up to (image time + td) and interpolates the last sample from the one after
    double CVinsRgbdAdapter::imu_lookahead() const
    {
        const double td = (m_pEstimator != nullptr) ? m_pEstimator->td : 0.;
        return std::min(0.1, std::max(0., td) + 0.02);
    }

    void CVinsRgbdAdapter::fill_output(const cyc_baselines::Frame& _frame, cyc_baselines::Output& _out)
    {
        const bool bInitialized = (m_pEstimator->solver_flag == Estimator::NON_LINEAR);

        // Every (re-)initialization defines a new, gravity-aligned world frame
        if (bInitialized && !m_bWasInitialized)
        {
            ++m_Epoch;
            m_MarginCloud_W.clear();    // its points were in the old frame
        }
        m_bWasInitialized = bInitialized;

        _out.world_epoch = m_Epoch;
        _out.gravity_aligned = true;
        _out.num_map_points = m_pEstimator->f_manager.getFeatureCount();

        if (!bInitialized)
        {
            _out.state = cyc_baselines::TRACKING_NOT_INITIALIZED;
            return;
        }

        // The newest state of the window: IMU pose and velocity in the world frame (what pubOdometry() publishes)
        const Eigen::Matrix3d R = m_pEstimator->Rs[WINDOW_SIZE];
        const Eigen::Vector3d P = m_pEstimator->Ps[WINDOW_SIZE];
        const Eigen::Vector3d V = m_pEstimator->Vs[WINDOW_SIZE];
        const Eigen::Vector3d Ba = m_pEstimator->Bas[WINDOW_SIZE];
        const Eigen::Vector3d Bg = m_pEstimator->Bgs[WINDOW_SIZE];

        // With loop closure, moved by the pose graph's current correction (identity without it)
        Eigen::Matrix3d R_corr;
        Eigen::Vector3d t_corr;
        m_PoseGraph.correction(R_corr, t_corr);
        const Eigen::Matrix3d R_pub = R_corr * R;
        const Eigen::Vector3d P_pub = R_corr * P + t_corr;
        const Eigen::Vector3d V_pub = R_corr * V;

        _out.T_Wa_B = body_pose(R_pub, P_pub);
        _out.pose_valid = true;
        _out.state = cyc_baselines::TRACKING_OK;
        _out.has_velocity = true;
        _out.has_bias = true;
        for (int i = 0; i < 3; ++i)
        {
            _out.vel_Wa[i] = V_pub(i);
            _out.bias_acc[i] = Ba(i);
            _out.bias_gyro[i] = Bg(i);
        }

        if (m_PoseGraph.enabled() && !m_FinalTrajectoryPath.empty())
            m_EvalPoses.push_back({ _frame.t, _frame.t_abs, m_Epoch, P, R, P_pub, R_pub });
    }

    cyc_baselines::Mat4 CVinsRgbdAdapter::body_pose(const Eigen::Matrix3d& _R_W_I, const Eigen::Vector3d& _P_W_I) const
    {
        cyc_baselines::Mat4 T_W_I = cyc_baselines::mat4_identity();
        for (int r = 0; r < 3; ++r)
        {
            for (int c = 0; c < 3; ++c)
                T_W_I[r * 4 + c] = _R_W_I(r, c);
            T_W_I[r * 4 + 3] = _P_W_I(r);
        }
        return cyc_baselines::mat4_mul(T_W_I, m_T_I_B);
    }

    // A landmark in the world frame, from its first observation: the measured depth when there is one, else the
    // estimated one (as visualization.cpp's pubPointCloud)
    bool CVinsRgbdAdapter::feature_in_world(const FeaturePerId& _feature, Eigen::Vector3d& _out_p_W) const
    {
        if (_feature.feature_per_frame.empty() || _feature.start_frame < 0 || _feature.start_frame > WINDOW_SIZE)
            return false;
        const double depth = _feature.feature_per_frame[0].depth;
        const double z = (depth == 0.) ? _feature.estimated_depth : depth;
        if (!(z > 0.))
            return false;

        const int i = _feature.start_frame;
        const Eigen::Vector3d p_C = _feature.feature_per_frame[0].point * z;
        _out_p_W = m_pEstimator->Rs[i] * (m_pEstimator->ric[0] * p_C + m_pEstimator->tic[0]) + m_pEstimator->Ps[i];
        return _out_p_W.allFinite();
    }

    // The accumulated margin cloud plus the landmarks of the window (pubPointCloud's point_cloud)
    bool CVinsRgbdAdapter::map_points(std::vector<double>& _out_xyz_Wa)
    {
        if (m_pEstimator == nullptr || m_pEstimator->solver_flag != Estimator::NON_LINEAR)
            return false;

        const size_t first = _out_xyz_Wa.size();
        _out_xyz_Wa.insert(_out_xyz_Wa.end(), m_MarginCloud_W.begin(), m_MarginCloud_W.end());
        Eigen::Vector3d p_W;
        for (const FeaturePerId& f : m_pEstimator->f_manager.feature)
        {
            const int used_num = static_cast<int>(f.feature_per_frame.size());
            if (used_num < 2 || f.start_frame >= WINDOW_SIZE - 2 || f.start_frame > WINDOW_SIZE * 3.0 / 4.0 || f.solve_flag != 1)
                continue;
            if (feature_in_world(f, p_W))
                _out_xyz_Wa.insert(_out_xyz_Wa.end(), { p_W.x(), p_W.y(), p_W.z() });
        }

        // In the frame of the published poses: with the pose graph's current correction
        if (m_PoseGraph.enabled())
        {
            Eigen::Matrix3d R_corr;
            Eigen::Vector3d t_corr;
            m_PoseGraph.correction(R_corr, t_corr);
            for (size_t i = first; i + 2 < _out_xyz_Wa.size(); i += 3)
            {
                const Eigen::Vector3d p = R_corr * Eigen::Vector3d(_out_xyz_Wa[i], _out_xyz_Wa[i + 1], _out_xyz_Wa[i + 2]) + t_corr;
                _out_xyz_Wa[i] = p.x();
                _out_xyz_Wa[i + 1] = p.y();
                _out_xyz_Wa[i + 2] = p.z();
            }
        }
        return !_out_xyz_Wa.empty();
    }

    bool CVinsRgbdAdapter::track(const cyc_baselines::Frame& _frame, const std::vector<cyc_baselines::ImuSample>& _imu, cyc_baselines::Output& _out)
    {
        if (m_pEstimator == nullptr)
            return false;

        // ---- imu_callback(): samples in time order go to the buffer
        for (size_t i = 0; i < _imu.size(); ++i)
        {
            if (_imu[i].t <= m_LastImuT)
                continue;
            m_LastImuT = _imu[i].t;
            m_ImuBuf.push_back(_imu[i]);
        }

        // ---- Feature tracker node. Depth goes in as 16-bit millimetres, the format the node subscribes to.
        cv::Mat depth_mm;
        _frame.depth.convertTo(depth_mm, CV_16UC1, 1000.0);

        std::vector<cyc_vins::FeaturePoint> points;
        const cyc_vins::CFeatureTrackerBridge::Result result = m_Tracker.process(_frame.image, depth_mm, _frame.t, points);

        if (result == cyc_vins::CFeatureTrackerBridge::RESTART)
        {
            restart();
            fill_output(_frame, _out);
            return true;
        }

        // The tracker hands only every n-th image to the estimator ("freq"), and never its first result
        if (result == cyc_vins::CFeatureTrackerBridge::NOTHING)
        {
            _out.skipped = true;
            return true;
        }

        // feature_callback(): the first feature message is skipped, it carries no optical flow velocity
        if (!m_bInitFeature)
        {
            m_bInitFeature = true;
            _out.skipped = true;
            return true;
        }

        // ---- getMeasurements(): the IMU samples up to the image time, plus the first one after it
        const double img_t = _frame.t + m_pEstimator->td;
        if (m_ImuBuf.empty() || !(m_ImuBuf.back().t > img_t) || !(m_ImuBuf.front().t < img_t))
        {
            // No IMU data around this image: upstream waits for it, or throws the image away at start-up
            _out.skipped = true;
            return true;
        }

        std::vector<cyc_baselines::ImuSample> imus;
        while (m_ImuBuf.front().t < img_t)
        {
            imus.push_back(m_ImuBuf.front());
            m_ImuBuf.pop_front();
        }
        imus.push_back(m_ImuBuf.front());

        // ---- process(): IMU integration, the last step interpolated at the image time
        double dx = 0, dy = 0, dz = 0, rx = 0, ry = 0, rz = 0;
        for (size_t i = 0; i < imus.size(); ++i)
        {
            const double t = imus[i].t;
            if (t <= img_t)
            {
                if (m_CurrentTime < 0)
                    m_CurrentTime = t;
                const double dt = t - m_CurrentTime;
                m_CurrentTime = t;
                dx = imus[i].acc[0];
                dy = imus[i].acc[1];
                dz = imus[i].acc[2];
                rx = imus[i].gyro[0];
                ry = imus[i].gyro[1];
                rz = imus[i].gyro[2];
                m_pEstimator->processIMU(dt, Eigen::Vector3d(dx, dy, dz), Eigen::Vector3d(rx, ry, rz));
            }
            else
            {
                const double dt_1 = img_t - m_CurrentTime;
                const double dt_2 = t - img_t;
                m_CurrentTime = img_t;
                const double w1 = dt_2 / (dt_1 + dt_2);
                const double w2 = dt_1 / (dt_1 + dt_2);
                dx = w1 * dx + w2 * imus[i].acc[0];
                dy = w1 * dy + w2 * imus[i].acc[1];
                dz = w1 * dz + w2 * imus[i].acc[2];
                rx = w1 * rx + w2 * imus[i].gyro[0];
                ry = w1 * ry + w2 * imus[i].gyro[1];
                rz = w1 * rz + w2 * imus[i].gyro[2];
                m_pEstimator->processIMU(dt_1, Eigen::Vector3d(dx, dy, dz), Eigen::Vector3d(rx, ry, rz));
            }
        }

        // ---- The relocalization frame: the newest loop matches the pose graph published, as the node sets them
        cyc_vins::ReloMatch relo;
        const bool bRelo = m_PoseGraph.take_relo_match(relo);
        if (bRelo)
        {
            std::vector<Eigen::Vector3d> match_points = relo.points;
            const Eigen::Vector3d relo_t(relo.channel[0], relo.channel[1], relo.channel[2]);
            const Eigen::Quaterniond relo_q(relo.channel[3], relo.channel[4], relo.channel[5], relo.channel[6]);
            const Eigen::Matrix3d relo_r = relo_q.toRotationMatrix();
            const int frame_index = static_cast<int>(relo.channel[7]);
            m_pEstimator->setReloFrame(relo.t, frame_index, match_points, relo_t, relo_r);
        }

        // ---- The feature frame, as the node builds it from the tracker's message
        std::map<int, std::vector<std::pair<int, Eigen::Matrix<double, 8, 1> > > > image;
        for (size_t i = 0; i < points.size(); ++i)
        {
            Eigen::Matrix<double, 8, 1> xyz_uv_velocity_depth;
            xyz_uv_velocity_depth << points[i].x, points[i].y, 1.0, points[i].u, points[i].v, points[i].vx, points[i].vy, points[i].depth;
            image[points[i].id].emplace_back(0, xyz_uv_velocity_depth);
        }

        std_msgs::Header header;
        header.stamp = ros::Time(_frame.t);
        header.frame_id = "world";

        // Its image, for the keyframe it may become
        if (m_PoseGraph.enabled())
        {
            m_FrameImages.emplace_back(_frame.t, _frame.image.clone());
            while (m_FrameImages.size() > 2 * (WINDOW_SIZE + 1))
                m_FrameImages.pop_front();
        }

        m_pEstimator->processImage(image, header);

        fill_output(_frame, _out);

        // ---- To the pose graph: the keyframe (pubKeyframe()), then the relocalization result (pubRelocalization())
        send_keyframe();
        if (bRelo)
        {
            const double loop_info[8] = {
                m_pEstimator->relo_relative_t.x(), m_pEstimator->relo_relative_t.y(), m_pEstimator->relo_relative_t.z(),
                m_pEstimator->relo_relative_q.w(), m_pEstimator->relo_relative_q.x(), m_pEstimator->relo_relative_q.y(),
                m_pEstimator->relo_relative_q.z(), m_pEstimator->relo_relative_yaw };
            m_PoseGraph.update_loop(static_cast<int>(m_pEstimator->relo_frame_index), loop_info);
        }

        // Display cloud: the landmarks about to be marginalized (pubPointCloud's margin cloud), a few per frame
        if (m_pEstimator->solver_flag == Estimator::NON_LINEAR)
        {
            Eigen::Vector3d p_W;
            for (const FeaturePerId& f : m_pEstimator->f_manager.feature)
                if (f.start_frame == 0 && f.feature_per_frame.size() == 2 && f.solve_flag == 1 && feature_in_world(f, p_W))
                    m_MarginCloud_W.insert(m_MarginCloud_W.end(), { p_W.x(), p_W.y(), p_W.z() });
            if (m_MarginCloud_W.size() > 3 * MAX_MARGIN_CLOUD_POINTS)
                m_MarginCloud_W.erase(m_MarginCloud_W.begin(), m_MarginCloud_W.begin() + 3 * (MAX_MARGIN_CLOUD_POINTS / 10));
        }
        return true;
    }

    // pubKeyframe() of visualization.cpp: after a MARGIN_OLD step, the second newest window frame with the points it
    // observes that were solved and are hosted in an older frame, in the world frame
    void CVinsRgbdAdapter::send_keyframe()
    {
        if (!m_PoseGraph.enabled() || m_pEstimator->solver_flag != Estimator::NON_LINEAR || m_pEstimator->marginalization_flag != 0)
            return;

        const int i = WINDOW_SIZE - 2;
        const double t = m_pEstimator->Headers[i].stamp.toSec();

        cyc_vins::KeyframeInput kf;
        for (const std::pair<double, cv::Mat>& frame : m_FrameImages)
            if (frame.first == t)
                kf.image = frame.second;
        if (kf.image.empty())
        {
            ROS_WARN("pose graph: no image for the keyframe at %f, not sent", t);
            return;
        }

        // The pose goes through the message's quaternion, as upstream
        kf.t = t;
        kf.P = m_pEstimator->Ps[i];
        kf.R = Eigen::Quaterniond(m_pEstimator->Rs[i]).toRotationMatrix();
        kf.tic = m_pEstimator->tic[0];
        kf.ric = m_pEstimator->ric[0];
        kf.tag = m_Epoch;

        for (const FeaturePerId& it_per_id : m_pEstimator->f_manager.feature)
        {
            const int frame_size = static_cast<int>(it_per_id.feature_per_frame.size());
            if (it_per_id.start_frame < WINDOW_SIZE - 2 && it_per_id.start_frame + frame_size - 1 >= WINDOW_SIZE - 2 && it_per_id.solve_flag == 1)
            {
                const int imu_i = it_per_id.start_frame;
                double depth = it_per_id.feature_per_frame[0].depth;
                depth = (depth == 0) ? it_per_id.estimated_depth : depth;
                const Eigen::Vector3d pts_i = it_per_id.feature_per_frame[0].point * depth;
                const Eigen::Vector3d w_pts_i = m_pEstimator->Rs[imu_i] * (m_pEstimator->ric[0] * pts_i + m_pEstimator->tic[0]) + m_pEstimator->Ps[imu_i];

                const int imu_j = WINDOW_SIZE - 2 - it_per_id.start_frame;
                const FeaturePerFrame& obs = it_per_id.feature_per_frame[imu_j];

                // float, as the PointCloud message carries them
                cyc_vins::KeyframePoint p;
                p.x = static_cast<float>(w_pts_i(0));
                p.y = static_cast<float>(w_pts_i(1));
                p.z = static_cast<float>(w_pts_i(2));
                p.nx = static_cast<float>(obs.point.x());
                p.ny = static_cast<float>(obs.point.y());
                p.u = static_cast<float>(obs.uv.x());
                p.v = static_cast<float>(obs.uv.y());
                p.id = static_cast<float>(it_per_id.feature_id);
                kf.points.push_back(p);
            }
        }

        m_PoseGraph.add_keyframe(kf);
    }

    // Each published frame, moved by the correction of the first pose graph keyframe at or after it, of the same
    // world frame of the odometry (or of its last keyframe): final * (odometry pose of the keyframe)^-1. The pose
    // graph optimizes yaw and position only, so the correction is a rotation about gravity and a translation. A
    // frame of a world frame without keyframes keeps its published pose.
    void CVinsRgbdAdapter::write_final_trajectory(const std::vector<cyc_vins::KeyframeResult>& _keyframes)
    {
        std::ofstream out(m_FinalTrajectoryPath.c_str(), std::ios::out | std::ios::trunc);
        if (!out.is_open())
        {
            cyc_baselines::log_line(cyc_baselines::LogLevel::Warn, "VINS-RGBD: cannot write the final trajectory '" + m_FinalTrajectoryPath + "'");
            return;
        }

        // The keyframes of each world frame, oldest first
        std::map<int, std::vector<const cyc_vins::KeyframeResult*> > by_epoch;
        for (const cyc_vins::KeyframeResult& kf : _keyframes)
            by_epoch[kf.tag].push_back(&kf);

        size_t num_published = 0;
        for (const EvalPose& e : m_EvalPoses)
        {
            Eigen::Matrix3d R = e.R_published;
            Eigen::Vector3d P = e.P_published;

            const std::map<int, std::vector<const cyc_vins::KeyframeResult*> >::const_iterator it = by_epoch.find(e.epoch);
            if (it != by_epoch.end() && !it->second.empty())
            {
                const std::vector<const cyc_vins::KeyframeResult*>& kfs = it->second;
                std::vector<const cyc_vins::KeyframeResult*>::const_iterator k = std::lower_bound(kfs.begin(), kfs.end(), e.t,
                    [](const cyc_vins::KeyframeResult* _kf, const double _t) { return _kf->t < _t; });
                if (k == kfs.end())
                    k = std::prev(kfs.end());

                const Eigen::Matrix3d R_corr = (*k)->R * (*k)->R_vio.transpose();
                const Eigen::Vector3d t_corr = (*k)->P - R_corr * (*k)->P_vio;
                R = R_corr * e.R;
                P = R_corr * e.P + t_corr;
            }
            else
            {
                ++num_published;
            }

            const cyc_baselines::Mat4 T_W_B = body_pose(R, P);
            Eigen::Matrix3d R_W_B;
            for (int r = 0; r < 3; ++r)
                for (int c = 0; c < 3; ++c)
                    R_W_B(r, c) = T_W_B[r * 4 + c];
            const Eigen::Quaterniond q(R_W_B);

            out << std::fixed << std::setprecision(6) << e.t_abs << " "
                << std::setprecision(9) << T_W_B[3] << " " << T_W_B[7] << " " << T_W_B[11] << " "
                << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
        }

        cyc_baselines::log_line(cyc_baselines::LogLevel::Info, "VINS-RGBD: final trajectory: " + std::to_string(m_EvalPoses.size()) +
            " poses (" + std::to_string(num_published) + " without a keyframe, as published), " + std::to_string(_keyframes.size()) +
            " pose graph keyframes, " + std::to_string(m_PoseGraph.num_loops()) + " loops, written to " + m_FinalTrajectoryPath);
    }

    void CVinsRgbdAdapter::shutdown()
    {
        if (m_bShutdown)
            return;
        m_bShutdown = true;

        if (m_PoseGraph.enabled())
        {
            std::vector<cyc_vins::KeyframeResult> keyframes;
            m_PoseGraph.finish(keyframes);
            if (!m_FinalTrajectoryPath.empty())
                write_final_trajectory(keyframes);
        }

        destroy_estimator();
    }
}

namespace cyc_baselines
{
    IAdapter* create_adapter()
    {
        return new CVinsRgbdAdapter();
    }
}
