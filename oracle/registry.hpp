#pragma once

#include "protocol.hpp"
#include <opencv2/imgproc.hpp>
#include <functional>
#include <map>
#include <string>
#include <vector>

namespace bcvor {

using OpFn = std::function<void(const std::vector<cv::Mat>& ins,
                               const std::vector<uint8_t>& kinds,
                               const std::vector<Param>& params,
                               std::vector<cv::Mat>& outs,
                               std::vector<double>& scalars_out,
                               std::vector<int64_t>& ints_out)>;

struct RegisteredOp {
    OpFn fn;
    std::vector<ParamSpec> specs;
    OpMeta meta;
};

std::map<std::string, RegisteredOp>& registry();
bool register_op(const std::string& name, OpFn fn, std::vector<ParamSpec> specs, OpMeta meta = {});

struct Registrar {
    Registrar(const std::string& name, OpFn fn, std::vector<ParamSpec> specs, OpMeta meta = {}) {
        register_op(name, fn, std::move(specs), std::move(meta));
    }
};

#define BCV_CONCAT_INNER(a, b) a##b
#define BCV_CONCAT(a, b) BCV_CONCAT_INNER(a, b)
#define REGISTER_OP(NAME, FN, SPECS, META) \
    static ::bcvor::Registrar BCV_CONCAT(_reg_, __LINE__)(NAME, FN, SPECS, META)

// Helpers shared by op translation units.
using OpInputs = std::vector<cv::Mat>;

inline cv::_InputArray ia(const std::vector<cv::Mat>& ins, const std::vector<uint8_t>& kinds, size_t i) {
    if (i >= ins.size()) return cv::noArray();
    if (i < kinds.size() && kinds[i] == 1) return cv::noArray();
    return cv::_InputArray(ins[i]);
}

inline cv::Mat in_mat(const std::vector<cv::Mat>& ins, size_t i) {
    return i < ins.size() ? ins[i] : cv::Mat();
}

inline void ensure_outs(std::vector<cv::Mat>& outs, size_t n) {
    if (outs.size() < n) outs.resize(n);
}

inline void set_outs(std::vector<cv::Mat>& outs, const std::vector<cv::Mat>& vals) {
    outs = vals;
}

inline void put_scalar4(std::vector<double>& s, const cv::Scalar& v) {
    s = {v[0], v[1], v[2], v[3]};
}

inline std::vector<float> to_floats(const std::vector<double>& v) {
    std::vector<float> r(v.size());
    for (size_t i = 0; i < v.size(); ++i) r[i] = static_cast<float>(v[i]);
    return r;
}

inline std::vector<int> to_ints(const std::vector<int64_t>& v) {
    std::vector<int> r(v.size());
    for (size_t i = 0; i < v.size(); ++i) r[i] = static_cast<int>(v[i]);
    return r;
}

inline cv::Scalar morph_border(const std::vector<Param>& params, size_t idx) {
    if (idx >= params.size()) return cv::morphologyDefaultBorderValue();
    return get_scalar(params, idx, cv::morphologyDefaultBorderValue());
}

cv::Mat contour_mat(const std::vector<cv::Point>& pts);
std::vector<cv::Point> mat_to_contour(const cv::Mat& m);
std::vector<std::vector<cv::Point>> mats_to_contours(const std::vector<cv::Mat>& ins, size_t start, size_t end);

} // namespace bcvor
