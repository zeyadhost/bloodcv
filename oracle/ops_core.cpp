#include "registry.hpp"
#include <opencv2/core.hpp>

using namespace bcvor;

static ParamSpec P(const char* n, const char* k, const char* d) { return {n, k, d}; }
static OpMeta M(int slots, bool vec, const char* sc, const char* in, const char* tol = "exact") {
    return OpMeta{slots, vec, sc, in, tol};
}

// Generic arithmetic wrappers (OpenCV signatures verified in core.hpp).
static void op_add(const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1);
    cv::add(ia(ins, kinds, 0), ia(ins, kinds, 1), outs[0], ia(ins, kinds, 2), static_cast<int>(get_i64(p, 0, -1)));
}
static void op_add_scalar(const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1);
    cv::add(ia(ins, kinds, 0), get_scalar(p, 0), outs[0], ia(ins, kinds, 1), static_cast<int>(get_i64(p, 1, -1)));
}
static void op_sub(const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1);
    cv::subtract(ia(ins, kinds, 0), ia(ins, kinds, 1), outs[0], ia(ins, kinds, 2), static_cast<int>(get_i64(p, 0, -1)));
}
static void op_sub_scalar(const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1);
    cv::subtract(ia(ins, kinds, 0), get_scalar(p, 0), outs[0], ia(ins, kinds, 1), static_cast<int>(get_i64(p, 1, -1)));
}
static void op_sub_scalar_rev(const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1);
    cv::subtract(get_scalar(p, 0), ia(ins, kinds, 0), outs[0], ia(ins, kinds, 1), static_cast<int>(get_i64(p, 1, -1)));
}
static void op_mul(const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1);
    cv::multiply(ia(ins, kinds, 0), ia(ins, kinds, 1), outs[0], get_f64(p, 0, 1.0), static_cast<int>(get_i64(p, 1, -1)));
}
static void op_mul_scalar(const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1);
    cv::multiply(ia(ins, kinds, 0), get_scalar(p, 0), outs[0], get_f64(p, 1, 1.0), static_cast<int>(get_i64(p, 2, -1)));
}
static void op_div(const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1);
    cv::divide(ia(ins, kinds, 0), ia(ins, kinds, 1), outs[0], get_f64(p, 0, 1.0), static_cast<int>(get_i64(p, 1, -1)));
}
static void op_div_scalar(const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1);
    cv::divide(ia(ins, kinds, 0), get_scalar(p, 0), outs[0], get_f64(p, 1, 1.0), static_cast<int>(get_i64(p, 2, -1)));
}

REGISTER_OP("core.add", (op_add), std::vector<ParamSpec>({P("dtype", "i64", "-1")}), M(1, false, "", "", "exact"));
REGISTER_OP("core.addScalar", (op_add_scalar), std::vector<ParamSpec>({P("s", "scalar", "[0,0,0,0]"), P("dtype", "i64", "-1")}), M(1, false, "", "", "exact"));
REGISTER_OP("core.subtract", (op_sub), std::vector<ParamSpec>({P("dtype", "i64", "-1")}), M(1, false, "", "", "exact"));
REGISTER_OP("core.subtractScalar", (op_sub_scalar), std::vector<ParamSpec>({P("s", "scalar", "[0,0,0,0]"), P("dtype", "i64", "-1")}), M(1, false, "", "", "exact"));
REGISTER_OP("core.subtractScalarFrom", (op_sub_scalar_rev), std::vector<ParamSpec>({P("s", "scalar", "[0,0,0,0]"), P("dtype", "i64", "-1")}), M(1, false, "", "", "exact"));
REGISTER_OP("core.multiply", (op_mul), std::vector<ParamSpec>({P("scale", "f64", "1.0"), P("dtype", "i64", "-1")}), M(1, false, "", "", "float"));
REGISTER_OP("core.multiplyScalar", (op_mul_scalar), std::vector<ParamSpec>({P("s", "scalar", "[1,1,1,1]"), P("scale", "f64", "1.0"), P("dtype", "i64", "-1")}), M(1, false, "", "", "float"));
REGISTER_OP("core.divide", (op_div), std::vector<ParamSpec>({P("scale", "f64", "1.0"), P("dtype", "i64", "-1")}), M(1, false, "", "", "float"));
REGISTER_OP("core.divideScalar", (op_div_scalar), std::vector<ParamSpec>({P("s", "scalar", "[1,1,1,1]"), P("scale", "f64", "1.0"), P("dtype", "i64", "-1")}), M(1, false, "", "", "float"));

REGISTER_OP("core.scaleAdd", ([](const OpInputs& ins, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1); cv::scaleAdd(ins.at(0), get_f64(p, 0, 1.0), in_mat(ins, 1), outs[0]);
}), std::vector<ParamSpec>({P("scale", "f64", "1.0")}), M(1, false, "", "", "float"));

REGISTER_OP("core.addWeighted", ([](const OpInputs& ins, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1);
    cv::addWeighted(ins.at(0), get_f64(p, 0, 0.5), in_mat(ins, 1), get_f64(p, 1, 0.5), get_f64(p, 2, 0.0), outs[0], static_cast<int>(get_i64(p, 3, -1)));
}), std::vector<ParamSpec>({P("alpha", "f64", "0.5"), P("beta", "f64", "0.5"), P("gamma", "f64", "0.0"), P("dtype", "i64", "-1")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.absdiff", ([](const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>&, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1); cv::absdiff(ia(ins, kinds, 0), ia(ins, kinds, 1), outs[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.absdiffScalar", ([](const OpInputs& ins, const std::vector<uint8_t>& kinds, const std::vector<Param>& p, std::vector<cv::Mat>& outs, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(outs, 1); cv::absdiff(ia(ins, kinds, 0), get_scalar(p, 0), outs[0]);
}), std::vector<ParamSpec>({P("s", "scalar", "[0,0,0,0]")}), M(1, false, "", "", "exact"));

static void bw_op(const OpInputs& ins, const std::vector<uint8_t>& kinds, int which, std::vector<cv::Mat>& outs) {
    ensure_outs(outs, 1);
    if (which == 0) cv::bitwise_and(ia(ins, kinds, 0), ia(ins, kinds, 1), outs[0], ia(ins, kinds, 2));
    else if (which == 1) cv::bitwise_or(ia(ins, kinds, 0), ia(ins, kinds, 1), outs[0], ia(ins, kinds, 2));
    else if (which == 2) cv::bitwise_xor(ia(ins, kinds, 0), ia(ins, kinds, 1), outs[0], ia(ins, kinds, 2));
    else cv::bitwise_not(ia(ins, kinds, 0), outs[0], ia(ins, kinds, 1));
}
REGISTER_OP("core.bitwise_and", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) { bw_op(i, k, 0, o); }), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));
REGISTER_OP("core.bitwise_or", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) { bw_op(i, k, 1, o); }), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));
REGISTER_OP("core.bitwise_xor", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) { bw_op(i, k, 2, o); }), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));
REGISTER_OP("core.bitwise_not", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) { bw_op(i, k, 3, o); }), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.min", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::min(in_mat(i, 0), in_mat(i, 1), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));
REGISTER_OP("core.max", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::max(in_mat(i, 0), in_mat(i, 1), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));
REGISTER_OP("core.minInput", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); static_cast<void (*)(cv::InputArray, cv::InputArray, cv::OutputArray)>(cv::min)(ia(i, k, 0), ia(i, k, 1), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));
REGISTER_OP("core.maxInput", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); static_cast<void (*)(cv::InputArray, cv::InputArray, cv::OutputArray)>(cv::max)(ia(i, k, 0), ia(i, k, 1), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));
REGISTER_OP("core.minScalar", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::min(i.at(0), get_scalar(p, 0), o[0]);
}), std::vector<ParamSpec>({P("s", "scalar", "[0,0,0,0]")}), M(1, false, "", "", "exact"));
REGISTER_OP("core.maxScalar", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::max(i.at(0), get_scalar(p, 0), o[0]);
}), std::vector<ParamSpec>({P("s", "scalar", "[0,0,0,0]")}), M(1, false, "", "", "exact"));
REGISTER_OP("core.compare", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::compare(ia(i, k, 0), ia(i, k, 1), o[0], static_cast<int>(get_i64(p, 0, 0)));
}), std::vector<ParamSpec>({P("cmpop", "i64", "0")}), M(1, false, "", "", "exact"));
REGISTER_OP("core.inRange", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::inRange(i.at(0), get_scalar(p, 0), get_scalar(p, 1), o[0]);
}), std::vector<ParamSpec>({P("lowerb", "scalar", "[0,0,0,0]"), P("upperb", "scalar", "[255,255,255,255]")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.convertScaleAbs", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::convertScaleAbs(ia(i, k, 0), o[0], get_f64(p, 0, 1.0), get_f64(p, 1, 0.0));
}), std::vector<ParamSpec>({P("alpha", "f64", "1.0"), P("beta", "f64", "0.0")}), M(1, false, "", "", "float"));

REGISTER_OP("core.sqrt", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::sqrt(ia(i, k, 0), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "float"));
REGISTER_OP("core.pow", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::pow(ia(i, k, 0), get_f64(p, 0, 2.0), o[0]);
}), std::vector<ParamSpec>({P("power", "f64", "2.0")}), M(1, false, "", "", "float"));
REGISTER_OP("core.exp", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::exp(ia(i, k, 0), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "float"));
REGISTER_OP("core.log", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::log(ia(i, k, 0), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "float"));
REGISTER_OP("core.absMat", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); o[0] = cv::Mat(cv::abs(i.at(0)));
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));
REGISTER_OP("core.patchNaNs", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); o[0] = i.at(0).clone(); cv::patchNaNs(o[0], get_f64(p, 0, 0.0));
}), std::vector<ParamSpec>({P("val", "f64", "0.0")}), M(1, false, "", "", "float"));
