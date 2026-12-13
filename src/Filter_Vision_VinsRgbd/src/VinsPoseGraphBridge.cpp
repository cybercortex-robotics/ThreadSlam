// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Replaces pose_graph_node.cpp of VINS-RGBD: the parameters are read without the ROS node handle, and the node's
// callbacks and its processing thread are reproduced without the ROS messages. The loop closure itself is
// upstream's PoseGraph and KeyFrame (pose_graph.cpp, keyframe.cpp), untouched.
//
// What is left out, all of it display or mapping output without effect on the poses:
//   - the dense map: the node gives each keyframe a grid of depth points, which the pose graph accumulates in a PCL
//     octree. Here the keyframes have no depth points (the PCL types are stand-ins, ros_stub/pcl);
//   - the ROS display class of the pose graph (utility/CameraPoseVisualization.cpp): its methods are no-ops, at the
//     end of this file;
//   - the node's keyboard commands (save / load the pose graph, filter and save the dense map).
// One difference: upstream stops the process at the sixth image stream discontinuity (it supports 5 sequences);
// here the keyframes after it stay in sequence 5.
//
// This translation unit and the pose graph's are compiled with ROW, COL and VINS_RESULT_PATH renamed (see
// CMakeLists.txt): the estimator has globals of the same names, and both end up in one library.

#include "pose_graph.h"     // pose_graph/src/pose_graph.h, with keyframe.h and the pose graph's parameters.h
#include "VinsPoseGraphBridge.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>

#ifndef CYC_VINS_SUPPORT_FILES
#define CYC_VINS_SUPPORT_FILES ""   // set by CMakeLists.txt: the support_files folder of the downloaded source
#endif

// ---- The globals of pose_graph_node.cpp (declared in pose_graph/src/parameters.h; RESOLUTION in pose_graph.cpp)
camodocal::CameraPtr m_camera;
Eigen::Vector3d tic;
Eigen::Matrix3d qic;
Eigen::Matrix<double, 3, 1> ti_d;
Eigen::Matrix<double, 3, 3> qi_d;
ros::Publisher pub_match_img;
ros::Publisher pub_match_points;
int VISUALIZATION_SHIFT_X;
int VISUALIZATION_SHIFT_Y;
std::string BRIEF_PATTERN_FILE;
std::string POSE_GRAPH_SAVE_PATH;
int ROW;
int COL;
std::string VINS_RESULT_PATH;
int DEBUG_IMAGE;
int FAST_RELOCALIZATION;
float RESOLUTION;

namespace
{
    typedef std::chrono::steady_clock Clock;

    // pose_graph_node.cpp: the first 10 keyframes are not used (SKIP_FIRST_CNT); skip_cnt and skip_dis are 0 in all
    // of VINS-RGBD's RealSense launch files
    const int       SKIP_FIRST_CNT = 10;
    const int       SKIP_CNT = 0;
    const double    SKIP_DIS = 0.;

    // The optimization thread of the pose graph looks for new loops every 2 s (PoseGraph::optimize4DoF()) and
    // republishes the keyframe paths after each optimization. At the end, the last loop counts as optimized once a
    // path came after it and no other followed within FINISH_QUIET_S: when the last loop was found, the thread may
    // still have been optimizing an earlier one, and the next optimization starts 2 s after that one ended.
    const double    FINISH_QUIET_S = 5.;
    const double    FINISH_TIMEOUT_S = 30.;

    double seconds_since(const Clock::time_point& _t)
    {
        return std::chrono::duration<double>(Clock::now() - _t).count();
    }
}

namespace cyc_vins
{
    // What the topic handlers write. Shared with them: the pose graph is never destroyed, and its optimization
    // thread may still publish after the bridge is gone.
    struct PoseGraphShared
    {
        std::mutex              mutex;
        std::thread::id         worker_id;
        std::deque<ReloMatch>   relo_buf;               // relocalization_callback() of estimator_node.cpp
        int                     num_loops = 0;
        Clock::time_point       last_loop;
        int                     num_path_updates = 0;   // keyframe paths republished by the optimization thread
        Clock::time_point       last_path_update;
    };

    struct CPoseGraphBridge::Impl
    {
        struct Task
        {
            bool            is_keyframe = true;
            KeyframeInput   keyframe;                   // is_keyframe
            int             sequence = 1;
            int             loop_index = -1;            // !is_keyframe: relo_relative_pose_callback()
            double          loop_info[8] = { 0., 0., 0., 0., 0., 0., 0., 0. };
        };

        struct Created
        {
            KeyFrame*   keyframe;
            int         tag;
        };

        bool        enabled = false;
        PoseGraph*  posegraph = nullptr;    // never deleted: its destructor joins a thread that never returns
        std::shared_ptr<PoseGraphShared> shared = std::make_shared<PoseGraphShared>();

        // The file-scope state of pose_graph_node.cpp, in the caller's thread
        int             sequence = 1;
        int             skip_first_cnt = 0;
        int             skip_cnt = 0;
        Eigen::Vector3d last_t = Eigen::Vector3d(-100, -100, -100);

        // The node's processing thread
        std::thread             worker;
        std::mutex              mutex;
        std::condition_variable condition;
        std::deque<Task>        tasks;
        bool                    stop = false;
        int                     frame_index = 0;    // worker
        std::vector<Created>    keyframes;          // worker, then finish() after the join
        std::atomic<int>        num_keyframes{ 0 };

        void run();
        void process(Task& _task);
    };

    void CPoseGraphBridge::Impl::run()
    {
        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            shared->worker_id = std::this_thread::get_id();
        }

        while (true)
        {
            Task task;
            {
                std::unique_lock<std::mutex> lock(mutex);
                condition.wait(lock, [this] { return stop || !tasks.empty(); });
                if (tasks.empty())
                    return;     // stopped, and nothing left to do
                task = std::move(tasks.front());
                tasks.pop_front();
            }
            process(task);
        }
    }

    void CPoseGraphBridge::Impl::process(Task& _task)
    {
        if (!_task.is_keyframe)
        {
            // relo_relative_pose_callback()
            if (posegraph->getKeyFrame(_task.loop_index) == nullptr)
            {
                ROS_WARN("pose graph: relocalization result for an unknown keyframe %d, ignored", _task.loop_index);
                return;
            }
            Eigen::Matrix<double, 8, 1> loop_info;
            for (int i = 0; i < 8; ++i)
                loop_info(i) = _task.loop_info[i];
            posegraph->updateKeyFrameLoop(_task.loop_index, loop_info);
            return;
        }

        KeyframeInput& in = _task.keyframe;

        // extrinsic_callback(): the extrinsic the estimator publishes with every frame, used by the loop's PnP
        tic = in.tic;
        qic = in.ric;

        // process(): the keyframe from the "keyframe_pose" and "keyframe_point" messages and the image
        std::vector<cv::Point3f> point_3d;
        std::vector<cv::Point2f> point_2d_uv;
        std::vector<cv::Point2f> point_2d_normal;
        std::vector<double> point_id;
        std::vector<cv::Point3f> point_3d_depth;    // the dense map is not built (see the top of this file)
        point_3d.reserve(in.points.size());
        point_2d_uv.reserve(in.points.size());
        point_2d_normal.reserve(in.points.size());
        point_id.reserve(in.points.size());
        for (const KeyframePoint& p : in.points)
        {
            point_3d.emplace_back(p.x, p.y, p.z);
            point_2d_normal.emplace_back(p.nx, p.ny);
            point_2d_uv.emplace_back(p.u, p.v);
            point_id.push_back(p.id);
        }

        Eigen::Vector3d T = in.P;
        Eigen::Matrix3d R = in.R;
        KeyFrame* keyframe = new KeyFrame(in.t, frame_index, T, R, in.image, point_3d_depth,
                                          point_3d, point_2d_uv, point_2d_normal, point_id, _task.sequence);
        posegraph->addKeyFrame(keyframe, 1);
        frame_index++;

        keyframes.push_back({ keyframe, in.tag });
        ++num_keyframes;

        // A loop was verified (KeyFrame::findConnection()) and queued for the optimization thread
        if (keyframe->has_loop)
        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            ++shared->num_loops;
            shared->last_loop = Clock::now();
        }
    }

    CPoseGraphBridge::CPoseGraphBridge()
        : m_pImpl(new Impl())
    {
    }

    CPoseGraphBridge::~CPoseGraphBridge()
    {
        Impl& s = *m_pImpl;
        if (s.worker.joinable())
        {
            {
                std::lock_guard<std::mutex> lock(s.mutex);
                s.tasks.clear();
                s.stop = true;
            }
            s.condition.notify_all();
            s.worker.join();
        }
        // s.posegraph and its keyframes are left to the end of the process (see finish())
        delete m_pImpl;
    }

    // main() of pose_graph_node.cpp
    bool CPoseGraphBridge::init(const std::string& _config_file, std::string& _out_error)
    {
        Impl& s = *m_pImpl;

        cv::FileStorage fsSettings(_config_file, cv::FileStorage::READ);
        if (!fsSettings.isOpened())
        {
            _out_error = "cannot open the VINS-RGBD configuration file '" + _config_file + "'";
            return false;
        }

        // Launch file parameters (realsense_color.launch)
        VISUALIZATION_SHIFT_X = 0;
        VISUALIZATION_SHIFT_Y = 0;

        const int loop_closure = fsSettings["loop_closure"];
        if (!loop_closure)
        {
            fsSettings.release();
            s.enabled = false;
            return true;
        }

        ROW = fsSettings["image_height"];
        COL = fsSettings["image_width"];
        RESOLUTION = fsSettings["resolution"];

        const std::string support_files = CYC_VINS_SUPPORT_FILES;
        const std::string vocabulary_file = support_files + "/brief_k10L6.bin";
        BRIEF_PATTERN_FILE = support_files + "/brief_pattern.yml";
        for (const std::string& path : { vocabulary_file, BRIEF_PATTERN_FILE })
        {
            std::ifstream f(path.c_str());
            if (!f.good())
            {
                _out_error = "the loop closure file '" + path + "' of VINS-RGBD was not found";
                return false;
            }
        }

        m_camera = camodocal::CameraFactory::instance()->generateCameraFromYamlFile(_config_file);
        if (!m_camera)
        {
            _out_error = "the camera model of the pose graph could not be read from '" + _config_file + "'";
            return false;
        }

        std::string output_path;
        fsSettings["pose_graph_save_path"] >> POSE_GRAPH_SAVE_PATH;
        fsSettings["output_path"] >> output_path;
        DEBUG_IMAGE = fsSettings["save_image"];

        cv::Mat cv_qid, cv_tid;
        fsSettings["extrinsicRotation"] >> cv_qid;
        fsSettings["extrinsicTranslation"] >> cv_tid;
        if (cv_qid.rows != 3 || cv_qid.cols != 3 || cv_tid.total() != 3)
        {
            _out_error = "the camera extrinsic of the pose graph could not be read from '" + _config_file + "'";
            return false;
        }
        cv::cv2eigen(cv_qid, qi_d);
        cv::cv2eigen(cv_tid, ti_d);

        // Until the first keyframe brings the estimator's extrinsic (upstream: zero until the first "extrinsic")
        tic = ti_d;
        qic = qi_d;

        FAST_RELOCALIZATION = fsSettings["fast_relocalization"];
        const int load_previous_pose_graph = fsSettings["load_previous_pose_graph"];
        fsSettings.release();

        if (load_previous_pose_graph)
        {
            _out_error = "load_previous_pose_graph is not supported by this filter (set it to 0)";
            return false;
        }

        // The keyframe trajectory of the pose graph, as upstream writes it (keyframe poses after each optimization)
        VINS_RESULT_PATH = output_path + "/vins_result_loop.csv";
        std::ofstream fout(VINS_RESULT_PATH.c_str(), std::ios::out);
        fout.close();

        // The pose graph and its optimization thread (started by the constructor)
        s.posegraph = new PoseGraph();

        // The topics the bridge listens to: the keyframe paths, which the optimization thread republishes after each
        // optimization (the worker republishes them with each keyframe), and the matches for the estimator
        ros::NodeHandle n("~");
        const std::shared_ptr<PoseGraphShared> shared = s.shared;
        n.set_handler("base_path", ros::make_handler<nav_msgs::Path>([shared](const nav_msgs::Path&)
        {
            std::lock_guard<std::mutex> lock(shared->mutex);
            if (std::this_thread::get_id() != shared->worker_id)
            {
                ++shared->num_path_updates;
                shared->last_path_update = Clock::now();
            }
        }));
        n.set_handler("match_points", ros::make_handler<sensor_msgs::PointCloud>([shared](const sensor_msgs::PointCloud& _msg)
        {
            ReloMatch match;
            match.t = _msg.header.stamp.toSec();
            match.points.reserve(_msg.points.size());
            for (const geometry_msgs::Point32& p : _msg.points)
                match.points.emplace_back(p.x, p.y, p.z);
            if (!_msg.channels.empty())
                for (size_t i = 0; i < 8 && i < _msg.channels[0].values.size(); ++i)
                    match.channel[i] = _msg.channels[0].values[i];

            std::lock_guard<std::mutex> lock(shared->mutex);
            shared->relo_buf.push_back(match);
        }));
        s.posegraph->registerPub(n);
        pub_match_img = n.advertise<sensor_msgs::Image>("match_image", 1000);
        pub_match_points = n.advertise<sensor_msgs::PointCloud>("match_points", 100);

        // The dense map's octree, empty (see the top of this file)
        s.posegraph->octree = new pcl::octree::OctreePointCloudDensity<pcl::PointXYZ>(RESOLUTION);
        s.posegraph->cloud = pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>());
        s.posegraph->save_cloud = pcl::PointCloud<pcl::PointXYZ>::Ptr(new pcl::PointCloud<pcl::PointXYZ>());
        s.posegraph->octree->setInputCloud(s.posegraph->cloud);
        s.posegraph->octree->addPointsFromInputCloud();
        s.posegraph->octree->defineBoundingBox(-100, -100, -100, 100, 100, 100);

        s.posegraph->loadVocabulary(vocabulary_file);

        s.enabled = true;
        s.worker = std::thread(&Impl::run, &s);
        return true;
    }

    bool CPoseGraphBridge::enabled() const
    {
        return m_pImpl->enabled;
    }

    // process() of pose_graph_node.cpp, up to the keyframe's construction, which the worker does
    void CPoseGraphBridge::add_keyframe(KeyframeInput& _kf)
    {
        Impl& s = *m_pImpl;
        if (!s.enabled)
            return;

        if (s.skip_first_cnt < SKIP_FIRST_CNT)
        {
            s.skip_first_cnt++;
            return;
        }

        if (s.skip_cnt < SKIP_CNT)
        {
            s.skip_cnt++;
            return;
        }
        s.skip_cnt = 0;

        if (!((_kf.P - s.last_t).norm() > SKIP_DIS))
            return;
        s.last_t = _kf.P;

        Impl::Task task;
        task.is_keyframe = true;
        task.sequence = s.sequence;
        task.keyframe = std::move(_kf);
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            s.tasks.push_back(std::move(task));
        }
        s.condition.notify_one();
    }

    void CPoseGraphBridge::update_loop(const int _index, const double _loop_info[8])
    {
        Impl& s = *m_pImpl;
        if (!s.enabled)
            return;

        Impl::Task task;
        task.is_keyframe = false;
        task.loop_index = _index;
        for (int i = 0; i < 8; ++i)
            task.loop_info[i] = _loop_info[i];
        {
            std::lock_guard<std::mutex> lock(s.mutex);
            s.tasks.push_back(std::move(task));
        }
        s.condition.notify_one();
    }

    // new_sequence() of pose_graph_node.cpp: the keyframes not processed yet are dropped (upstream clears the
    // message buffers), the next ones start a new sequence of the pose graph
    void CPoseGraphBridge::new_sequence()
    {
        Impl& s = *m_pImpl;
        if (!s.enabled)
            return;

        ROS_WARN("pose graph: image discontinue! detect a new sequence!");
        if (s.sequence >= 5)
            ROS_ERROR("pose graph: only 5 sequences are supported (upstream stops here); the next keyframes stay in sequence 5");
        else
            s.sequence++;

        std::lock_guard<std::mutex> lock(s.mutex);
        std::deque<Impl::Task> kept;
        for (Impl::Task& task : s.tasks)
            if (!task.is_keyframe)
                kept.push_back(std::move(task));
        s.tasks.swap(kept);
    }

    // The estimator node keeps the newest message of its relocalization buffer
    bool CPoseGraphBridge::take_relo_match(ReloMatch& _out)
    {
        Impl& s = *m_pImpl;
        if (!s.enabled)
            return false;

        std::lock_guard<std::mutex> lock(s.shared->mutex);
        if (s.shared->relo_buf.empty())
            return false;
        _out = s.shared->relo_buf.back();
        s.shared->relo_buf.clear();
        return true;
    }

    // vio_callback() of pose_graph_node.cpp. Read as upstream reads it, without a lock: the worker and the
    // optimization thread may update the correction meanwhile.
    void CPoseGraphBridge::correction(Eigen::Matrix3d& _out_R, Eigen::Vector3d& _out_t) const
    {
        const Impl& s = *m_pImpl;
        if (!s.enabled || s.posegraph == nullptr)
        {
            _out_R.setIdentity();
            _out_t.setZero();
            return;
        }

        const Eigen::Matrix3d w_r_vio = s.posegraph->w_r_vio;
        const Eigen::Vector3d w_t_vio = s.posegraph->w_t_vio;
        const Eigen::Matrix3d r_drift = s.posegraph->r_drift;
        const Eigen::Vector3d t_drift = s.posegraph->t_drift;
        _out_R = r_drift * w_r_vio;
        _out_t = r_drift * w_t_vio + t_drift;
    }

    void CPoseGraphBridge::finish(std::vector<KeyframeResult>& _out_keyframes)
    {
        _out_keyframes.clear();
        Impl& s = *m_pImpl;
        if (!s.enabled)
            return;

        // The keyframes and loop refinements still queued
        if (s.worker.joinable())
        {
            {
                std::lock_guard<std::mutex> lock(s.mutex);
                s.stop = true;
            }
            s.condition.notify_all();
            s.worker.join();
        }

        // The optimization of the last loop
        int num_loops = 0;
        {
            std::lock_guard<std::mutex> lock(s.shared->mutex);
            num_loops = s.shared->num_loops;
        }
        if (num_loops > 0)
        {
            const Clock::time_point start = Clock::now();
            bool bDone = false;
            while (!bDone && seconds_since(start) < FINISH_TIMEOUT_S)
            {
                {
                    std::lock_guard<std::mutex> lock(s.shared->mutex);
                    bDone = s.shared->num_path_updates > 0 && s.shared->last_path_update >= s.shared->last_loop &&
                            seconds_since(s.shared->last_path_update) >= FINISH_QUIET_S;
                }
                if (!bDone)
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
            if (!bDone)
                ROS_WARN("pose graph: the optimization of the last loop did not end within %.0f s: the keyframes keep the poses of the optimization before", FINISH_TIMEOUT_S);
        }

        // The optimization thread is idle now: it only looks at its empty loop queue every 2 s
        _out_keyframes.reserve(s.keyframes.size());
        for (const Impl::Created& c : s.keyframes)
        {
            KeyframeResult r;
            r.t = c.keyframe->time_stamp;
            r.tag = c.tag;
            r.P_vio = c.keyframe->origin_vio_T;
            r.R_vio = c.keyframe->origin_vio_R;
            c.keyframe->getPose(r.P, r.R);
            _out_keyframes.push_back(r);
        }
    }

    int CPoseGraphBridge::num_keyframes() const
    {
        return m_pImpl->num_keyframes.load();
    }

    int CPoseGraphBridge::num_loops() const
    {
        std::lock_guard<std::mutex> lock(m_pImpl->shared->mutex);
        return m_pImpl->shared->num_loops;
    }
}

// ---- utility/CameraPoseVisualization.cpp: the pose graph's RViz markers, not compiled. No-ops.
CameraPoseVisualization::CameraPoseVisualization(float, float, float, float)
    : m_marker_ns("CameraPoseVisualization"), m_scale(0.2), m_line_width(0.01), LOOP_EDGE_NUM(20), tmp_loop_edge_num(0)
{
}

void CameraPoseVisualization::setImageBoundaryColor(float, float, float, float) {}
void CameraPoseVisualization::setOpticalCenterConnectorColor(float, float, float, float) {}
void CameraPoseVisualization::setScale(double s) { m_scale = s; }
void CameraPoseVisualization::setLineWidth(double width) { m_line_width = width; }
void CameraPoseVisualization::add_pose(const Eigen::Vector3d&, const Eigen::Quaterniond&) {}
void CameraPoseVisualization::reset() {}
void CameraPoseVisualization::publish_by(ros::Publisher&, const std_msgs::Header&) {}
void CameraPoseVisualization::add_edge(const Eigen::Vector3d&, const Eigen::Vector3d&) {}
void CameraPoseVisualization::add_loopedge(const Eigen::Vector3d&, const Eigen::Vector3d&) {}
void CameraPoseVisualization::publish_image_by(ros::Publisher&, const std_msgs::Header&) {}
