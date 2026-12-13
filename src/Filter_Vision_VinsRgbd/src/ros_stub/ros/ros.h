// Copyright (c) 2026 CyberCortex Robotics SRL. All rights reserved
// Author: Sorin Mihai Grigorescu

// Stand-in for <ros/ros.h>, so that the estimator, the feature tracker and the pose graph of VINS-RGBD compile without ROS.
//
// Their algorithmic sources (everything but the three *_node.cpp files, visualization.cpp and parameters.cpp, which
// are not compiled) use ROS for logging macros, assertions and the message header that carries a timestamp. The
// pose graph also publishes its results on topics: a Publisher here hands each message to the handler the bridge
// attached to its topic (NodeHandle::set_handler), or drops it. The message types are plain structs, in the
// neighbouring folders, with the fields the algorithm sources fill.

#ifndef CYC_VINS_ROS_STUB_ROS_H_
#define CYC_VINS_ROS_STUB_ROS_H_

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <typeinfo>

#include "BaselineLog.h"    // src/baselines_common: cyc_baselines::log_line(), into the CyC log

namespace ros
{
    class Time
    {
    public:
        Time() : m_Sec(0.) {}
        explicit Time(const double _sec) : m_Sec(_sec) {}

        double toSec() const { return m_Sec; }
        Time&  fromSec(const double _sec) { m_Sec = _sec; return *this; }

        static Time now()
        {
            return Time(std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count());
        }

    private:
        double m_Sec;
    };

    // A topic publisher. publish() calls the handler with the message and its type; without a handler the message
    // is dropped, as a ROS topic nobody subscribes to.
    class Publisher
    {
    public:
        typedef std::function<void(const void* _message, const std::type_info& _type)> Handler;

        Publisher() {}
        explicit Publisher(const Handler& _handler) : m_Handler(_handler) {}

        template <typename M>
        void publish(const M& _message) const
        {
            if (m_Handler)
                m_Handler(&_message, typeid(M));
        }

        // Messages passed by pointer (sensor_msgs::ImagePtr ...)
        template <typename M>
        void publish(const std::shared_ptr<M>& _message) const
        {
            if (m_Handler && _message)
                m_Handler(_message.get(), typeid(M));
        }

        uint32_t getNumSubscribers() const { return m_Handler ? 1 : 0; }

    private:
        Handler m_Handler;
    };

    // A handler for the messages of type M published on a topic; messages of another type are ignored
    template <typename M>
    Publisher::Handler make_handler(const std::function<void(const M&)>& _callback)
    {
        return [_callback](const void* _message, const std::type_info& _type)
        {
            if (_type == typeid(M))
                _callback(*static_cast<const M*>(_message));
        };
    }

    // getParam() is only named in the declaration of readParameters(), which is replaced (see
    // VinsEstimatorParameters.cpp). advertise() gives the publisher of a topic, with the handler set for it.
    class NodeHandle
    {
    public:
        NodeHandle() {}
        explicit NodeHandle(const std::string&) {}

        template <typename T>
        bool getParam(const std::string&, T&) const { return false; }
        void shutdown() {}

        template <typename M>
        Publisher advertise(const std::string& _topic, const uint32_t, const bool = false) const
        {
            const std::map<std::string, Publisher::Handler>::const_iterator it = m_Handlers.find(_topic);
            return (it == m_Handlers.end()) ? Publisher() : Publisher(it->second);
        }

        // Before advertise(): the messages published on _topic go to _handler
        void set_handler(const std::string& _topic, const Publisher::Handler& _handler) { m_Handlers[_topic] = _handler; }

    private:
        std::map<std::string, Publisher::Handler> m_Handlers;
    };
}

// Logging, into the CyC log (ros_log.cpp), one "[VINS-RGBD] ..." line per line of text. Messages below the level
// set here are dropped before their arguments are evaluated, as in ROS. Process-wide; warnings and errors by default.
namespace cyc_vins
{
    // "debug", "info", "warn", "error" or "off". Returns false, and leaves the level as it is, for any other name.
    //   info:  the initialization stages and their failures, failure detection, plus one timing line per estimator frame
    //   debug: also several lines per frame (features, keyframe decision, parallax, solver and tracker timings)
    bool set_log_level(const std::string& _name);

    bool log_enabled(cyc_baselines::LogLevel _level);
    void log_printf(cyc_baselines::LogLevel _level, const char* _format, ...) __attribute__((format(printf, 2, 3)));
    void log_text(cyc_baselines::LogLevel _level, const std::string& _text);
}

#define CYC_VINS_LOG(level, ...) \
    do { if (cyc_vins::log_enabled(level)) cyc_vins::log_printf(level, __VA_ARGS__); } while (0)
#define CYC_VINS_LOG_STREAM(level, args) \
    do { if (cyc_vins::log_enabled(level)) { std::ostringstream cyc_vins_log_stream; cyc_vins_log_stream << args; cyc_vins::log_text(level, cyc_vins_log_stream.str()); } } while (0)

#define ROS_DEBUG(...)              CYC_VINS_LOG(cyc_baselines::LogLevel::Debug, __VA_ARGS__)
#define ROS_DEBUG_STREAM(args)      CYC_VINS_LOG_STREAM(cyc_baselines::LogLevel::Debug, args)
#define ROS_INFO(...)               CYC_VINS_LOG(cyc_baselines::LogLevel::Info, __VA_ARGS__)
#define ROS_INFO_STREAM(args)       CYC_VINS_LOG_STREAM(cyc_baselines::LogLevel::Info, args)
#define ROS_WARN(...)               CYC_VINS_LOG(cyc_baselines::LogLevel::Warn, __VA_ARGS__)
#define ROS_WARN_STREAM(args)       CYC_VINS_LOG_STREAM(cyc_baselines::LogLevel::Warn, args)
#define ROS_ERROR(...)              CYC_VINS_LOG(cyc_baselines::LogLevel::Error, __VA_ARGS__)
#define ROS_ERROR_STREAM(args)      CYC_VINS_LOG_STREAM(cyc_baselines::LogLevel::Error, args)

// As in ROS: assertions are active unless NDEBUG is defined, ROS_BREAK always stops the process
#ifdef NDEBUG
#define ROS_ASSERT(cond)            do {} while (0)
#define ROS_ASSERT_MSG(cond, ...)   do {} while (0)
#else
#define ROS_ASSERT(cond)            do { if (!(cond)) { std::fprintf(stderr, "[VINS-RGBD] assertion failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); std::abort(); } } while (0)
#define ROS_ASSERT_MSG(cond, ...)   do { if (!(cond)) { std::fprintf(stderr, "[VINS-RGBD] assertion failed: %s (%s:%d): ", #cond, __FILE__, __LINE__); std::fprintf(stderr, __VA_ARGS__); std::fprintf(stderr, "\n"); std::abort(); } } while (0)
#endif
#define ROS_BREAK()                 do { std::fprintf(stderr, "[VINS-RGBD] ROS_BREAK at %s:%d\n", __FILE__, __LINE__); std::abort(); } while (0)

#endif // CYC_VINS_ROS_STUB_ROS_H_
