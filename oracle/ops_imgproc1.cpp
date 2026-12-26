#include "registry.hpp"
#include <opencv2/imgproc.hpp>

using namespace bcvor;

static ParamSpec P(const char* n, const char* k, const char* d) { return {n, k, d}; }
static OpMeta M(int slots, bool vec, const char* sc, const char* in, const char* tol = "exact") {
    return OpMeta{slots, vec, sc, in, tol};
}

REGISTER_OP("imgproc.cvtColor", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::cvtColor(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 6)), static_cast<int>(get_i64(p, 1, 0)));
}), std::vector<ParamSpec>({P("code", "i64", "6"), P("dstCn", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.cvtColorTwoPlane", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::cvtColorTwoPlane(i.at(0), i.at(1), o[0], static_cast<int>(get_i64(p, 0, cv::COLOR_YUV2BGR_NV12)),
                         static_cast<cv::AlgorithmHint>(get_i64(p, 1, cv::ALGO_HINT_DEFAULT)));
}), std::vector<ParamSpec>({P("code", "i64", "91"), P("hint", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.threshold", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>& s, std::vector<int64_t>&) {
    ensure_outs(o, 1); s = {cv::threshold(i.at(0), o[0], get_f64(p, 0, 128.0), get_f64(p, 1, 255.0), static_cast<int>(get_i64(p, 2, 0)))};
}), std::vector<ParamSpec>({P("thresh", "f64", "128"), P("maxval", "f64", "255"), P("type", "i64", "0")}), M(1, false, "[threshold_ret]", "", "exact"));

REGISTER_OP("imgproc.adaptiveThreshold", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::adaptiveThreshold(i.at(0), o[0], get_f64(p, 0, 255.0), static_cast<int>(get_i64(p, 1, 0)), static_cast<int>(get_i64(p, 2, 0)), static_cast<int>(get_i64(p, 3, 11)), get_f64(p, 4, 2.0));
}), std::vector<ParamSpec>({P("maxValue", "f64", "255"), P("adaptiveMethod", "i64", "0"), P("thresholdType", "i64", "0"), P("blockSize", "i64", "11"), P("C", "f64", "2.0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.blur", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::blur(i.at(0), o[0], get_size(p, 0, 3, 3), get_point(p, 1, -1, -1), static_cast<int>(get_i64(p, 2, 4)));
}), std::vector<ParamSpec>({P("ksize", "i64vec", "[3,3]"), P("anchor", "i64vec", "[-1,-1]"), P("borderType", "i64", "4")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.boxFilter", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::boxFilter(i.at(0), o[0], static_cast<int>(get_i64(p, 0, -1)), get_size(p, 1, 3, 3), get_point(p, 2, -1, -1), get_i64(p, 3, 1) != 0, static_cast<int>(get_i64(p, 4, 4)));
}), std::vector<ParamSpec>({P("ddepth", "i64", "-1"), P("ksize", "i64vec", "[3,3]"), P("anchor", "i64vec", "[-1,-1]"), P("normalize", "i64", "1"), P("borderType", "i64", "4")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.sqrBoxFilter", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::sqrBoxFilter(i.at(0), o[0], static_cast<int>(get_i64(p, 0, -1)), get_size(p, 1, 3, 3), get_point(p, 2, -1, -1), get_i64(p, 3, 1) != 0, static_cast<int>(get_i64(p, 4, 4)));
}), std::vector<ParamSpec>({P("ddepth", "i64", "-1"), P("ksize", "i64vec", "[3,3]"), P("anchor", "i64vec", "[-1,-1]"), P("normalize", "i64", "1"), P("borderType", "i64", "4")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.GaussianBlur", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::GaussianBlur(i.at(0), o[0], get_size(p, 0, 3, 3), get_f64(p, 1, 0.0), get_f64(p, 2, 0.0), static_cast<int>(get_i64(p, 3, 4)));
}), std::vector<ParamSpec>({P("ksize", "i64vec", "[3,3]"), P("sigmaX", "f64", "0.0"), P("sigmaY", "f64", "0.0"), P("borderType", "i64", "4")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.medianBlur", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::medianBlur(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 3)));
}), std::vector<ParamSpec>({P("ksize", "i64", "3")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.bilateralFilter", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::bilateralFilter(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 5)), get_f64(p, 1, 50.0), get_f64(p, 2, 50.0), static_cast<int>(get_i64(p, 3, 4)));
}), std::vector<ParamSpec>({P("d", "i64", "5"), P("sigmaColor", "f64", "50.0"), P("sigmaSpace", "f64", "50.0"), P("borderType", "i64", "4")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.filter2D", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::filter2D(i.at(0), o[0], static_cast<int>(get_i64(p, 0, -1)), i.at(1), get_point(p, 1, -1, -1), get_f64(p, 2, 0.0), static_cast<int>(get_i64(p, 3, 4)));
}), std::vector<ParamSpec>({P("ddepth", "i64", "-1"), P("anchor", "i64vec", "[-1,-1]"), P("delta", "f64", "0.0"), P("borderType", "i64", "4")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.sepFilter2D", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::sepFilter2D(i.at(0), o[0], static_cast<int>(get_i64(p, 0, -1)), i.at(1), i.at(2), get_point(p, 1, -1, -1), get_f64(p, 2, 0.0), static_cast<int>(get_i64(p, 3, 4)));
}), std::vector<ParamSpec>({P("ddepth", "i64", "-1"), P("anchor", "i64vec", "[-1,-1]"), P("delta", "f64", "0.0"), P("borderType", "i64", "4")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.Sobel", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::Sobel(i.at(0), o[0], static_cast<int>(get_i64(p, 0, -1)), static_cast<int>(get_i64(p, 1, 1)), static_cast<int>(get_i64(p, 2, 0)), static_cast<int>(get_i64(p, 3, 3)), get_f64(p, 4, 1.0), get_f64(p, 5, 0.0), static_cast<int>(get_i64(p, 6, 4)));
}), std::vector<ParamSpec>({P("ddepth", "i64", "-1"), P("dx", "i64", "1"), P("dy", "i64", "0"), P("ksize", "i64", "3"), P("scale", "f64", "1.0"), P("delta", "f64", "0.0"), P("borderType", "i64", "4")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.Scharr", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::Scharr(i.at(0), o[0], static_cast<int>(get_i64(p, 0, -1)), static_cast<int>(get_i64(p, 1, 1)), static_cast<int>(get_i64(p, 2, 0)), get_f64(p, 3, 1.0), get_f64(p, 4, 0.0), static_cast<int>(get_i64(p, 5, 4)));
}), std::vector<ParamSpec>({P("ddepth", "i64", "-1"), P("dx", "i64", "1"), P("dy", "i64", "0"), P("scale", "f64", "1.0"), P("delta", "f64", "0.0"), P("borderType", "i64", "4")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.Laplacian", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::Laplacian(i.at(0), o[0], static_cast<int>(get_i64(p, 0, -1)), static_cast<int>(get_i64(p, 1, 1)), get_f64(p, 2, 1.0), get_f64(p, 3, 0.0), static_cast<int>(get_i64(p, 4, 4)));
}), std::vector<ParamSpec>({P("ddepth", "i64", "-1"), P("ksize", "i64", "1"), P("scale", "f64", "1.0"), P("delta", "f64", "0.0"), P("borderType", "i64", "4")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.erode", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::Mat kern = i.size() > 1 ? i[1] : cv::Mat();
    cv::erode(i.at(0), o[0], kern, get_point(p, 0, -1, -1), static_cast<int>(get_i64(p, 1, 1)), static_cast<int>(get_i64(p, 2, 0)), morph_border(p, 3));
}), std::vector<ParamSpec>({P("anchor", "i64vec", "[-1,-1]"), P("iterations", "i64", "1"), P("borderType", "i64", "0"), P("borderValue", "scalar", "null")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.dilate", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::Mat kern = i.size() > 1 ? i[1] : cv::Mat();
    cv::dilate(i.at(0), o[0], kern, get_point(p, 0, -1, -1), static_cast<int>(get_i64(p, 1, 1)), static_cast<int>(get_i64(p, 2, 0)), morph_border(p, 3));
}), std::vector<ParamSpec>({P("anchor", "i64vec", "[-1,-1]"), P("iterations", "i64", "1"), P("borderType", "i64", "0"), P("borderValue", "scalar", "null")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.morphologyEx", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::Mat kern = i.size() > 1 ? i[1] : cv::Mat();
    cv::morphologyEx(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 2)), kern, get_point(p, 1, -1, -1), static_cast<int>(get_i64(p, 2, 1)), static_cast<int>(get_i64(p, 3, 0)), morph_border(p, 4));
}), std::vector<ParamSpec>({P("op", "i64", "2"), P("anchor", "i64vec", "[-1,-1]"), P("iterations", "i64", "1"), P("borderType", "i64", "0"), P("borderValue", "scalar", "null")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.getStructuringElement", ([](const std::vector<cv::Mat>&, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat m = cv::getStructuringElement(static_cast<int>(get_i64(p, 0, 0)), get_size(p, 1, 3, 3), get_point(p, 2, -1, -1));
    o = {m};
}), std::vector<ParamSpec>({P("shape", "i64", "0"), P("ksize", "i64vec", "[3,3]"), P("anchor", "i64vec", "[-1,-1]")}), M(1, false, "", "", "exact"));
