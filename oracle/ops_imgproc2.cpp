#include "registry.hpp"
#include <opencv2/imgproc.hpp>
#include <climits>

using namespace bcvor;

static ParamSpec P(const char* n, const char* k, const char* d) { return {n, k, d}; }
static OpMeta M(int slots, bool vec, const char* sc, const char* in, const char* tol = "exact") {
    return OpMeta{slots, vec, sc, in, tol};
}

static cv::Point2f p2f_from(const std::vector<double>& v, size_t off) {
    if (off + 1 >= v.size()) return cv::Point2f(0, 0);
    return cv::Point2f(static_cast<float>(v[off]), static_cast<float>(v[off + 1]));
}

REGISTER_OP("imgproc.resize", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::resize(i.at(0), o[0], get_size(p, 0, 0, 0), get_f64(p, 1, 0.0), get_f64(p, 2, 0.0), static_cast<int>(get_i64(p, 3, 1)));
}), std::vector<ParamSpec>({P("dsize", "i64vec", "[0,0]"), P("fx", "f64", "0.0"), P("fy", "f64", "0.0"), P("interpolation", "i64", "1")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.remap", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::Mat m2 = (k.size() > 2 && k[2] == 1) ? cv::Mat() : in_mat(i, 2);
    cv::remap(i.at(0), o[0], i.at(1), m2, static_cast<int>(get_i64(p, 0, 1)), static_cast<int>(get_i64(p, 1, 0)), get_scalar(p, 2));
}), std::vector<ParamSpec>({P("interpolation", "i64", "1"), P("borderMode", "i64", "0"), P("borderValue", "scalar", "[0,0,0,0]")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.warpAffine", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::warpAffine(i.at(0), o[0], i.at(1), get_size(p, 0, 0, 0), static_cast<int>(get_i64(p, 1, 1)), static_cast<int>(get_i64(p, 2, 0)), get_scalar(p, 3));
}), std::vector<ParamSpec>({P("dsize", "i64vec", "[0,0]"), P("flags", "i64", "1"), P("borderMode", "i64", "0"), P("borderValue", "scalar", "[0,0,0,0]")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.warpPerspective", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::warpPerspective(i.at(0), o[0], i.at(1), get_size(p, 0, 0, 0), static_cast<int>(get_i64(p, 1, 1)), static_cast<int>(get_i64(p, 2, 0)), get_scalar(p, 3));
}), std::vector<ParamSpec>({P("dsize", "i64vec", "[0,0]"), P("flags", "i64", "1"), P("borderMode", "i64", "0"), P("borderValue", "scalar", "[0,0,0,0]")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.getRotationMatrix2D", ([](const std::vector<cv::Mat>&, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    auto c = get_f64vec(p, 0, {0, 0});
    cv::Mat m = cv::getRotationMatrix2D(p2f_from(c, 0), get_f64(p, 1, 0.0), get_f64(p, 2, 1.0));
    o = {m};
}), std::vector<ParamSpec>({P("center", "f64vec", "[0,0]"), P("angle", "f64", "0.0"), P("scale", "f64", "1.0")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.getAffineTransform", ([](const std::vector<cv::Mat>&, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    auto s = get_f64vec(p, 0), d = get_f64vec(p, 1);
    if (s.size() < 6 || d.size() < 6) throw cv::Exception(-5, "getAffineTransform needs 6 f64 per point list", "bcvor", __FILE__, __LINE__);
    cv::Point2f sp[3], dp[3];
    for (int k = 0; k < 3; ++k) { sp[k] = p2f_from(s, 2 * k); dp[k] = p2f_from(d, 2 * k); }
    o = {cv::getAffineTransform(sp, dp)};
}), std::vector<ParamSpec>({P("src", "f64vec", "[0,0,1,0,0,1]"), P("dst", "f64vec", "[0,0,1,0,0,1]")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.getPerspectiveTransform", ([](const std::vector<cv::Mat>&, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    auto s = get_f64vec(p, 0), d = get_f64vec(p, 1);
    if (s.size() < 8 || d.size() < 8) throw cv::Exception(-5, "getPerspectiveTransform needs 8 f64 per point list", "bcvor", __FILE__, __LINE__);
    cv::Point2f sp[4], dp[4];
    for (int k = 0; k < 4; ++k) { sp[k] = p2f_from(s, 2 * k); dp[k] = p2f_from(d, 2 * k); }
    o = {p.size() < 3 ? cv::getPerspectiveTransform(sp, dp)
                      : cv::getPerspectiveTransform(sp, dp, static_cast<int>(get_i64(p, 2, cv::DECOMP_LU)))};
}), std::vector<ParamSpec>({P("src", "f64vec", "[0,0,1,0,1,1,0,1]"), P("dst", "f64vec", "[0,0,1,0,1,1,0,1]"), P("solveMethod", "i64", "0")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.getAffineTransformMat", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    o = {cv::getAffineTransform(i.at(0), i.at(1))};
}), std::vector<ParamSpec>({}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.getPerspectiveTransformMat", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    o = {cv::getPerspectiveTransform(i.at(0), i.at(1), static_cast<int>(get_i64(p, 0, cv::DECOMP_LU)))};
}), std::vector<ParamSpec>({P("solveMethod", "i64", "0")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.invertAffineTransform", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::invertAffineTransform(i.at(0), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.integral", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::integral(i.at(0), o[0], static_cast<int>(get_i64(p, 0, -1)));
}), std::vector<ParamSpec>({P("sdepth", "i64", "-1")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.integralSqSum", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat sum, sq; cv::integral(i.at(0), sum, sq, static_cast<int>(get_i64(p, 0, -1)), static_cast<int>(get_i64(p, 1, -1)));
    o = {sum, sq};
}), std::vector<ParamSpec>({P("sdepth", "i64", "-1"), P("sqdepth", "i64", "-1")}), M(2, false, "", "", "exact"));

REGISTER_OP("imgproc.integralTilted", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat sum, sq, tilted;
    cv::integral(i.at(0), sum, sq, tilted, static_cast<int>(get_i64(p, 0, -1)), static_cast<int>(get_i64(p, 1, -1)));
    o = {sum, sq, tilted};
}), std::vector<ParamSpec>({P("sdepth", "i64", "-1"), P("sqdepth", "i64", "-1")}), M(3, false, "", "", "float"));

REGISTER_OP("imgproc.calcHist", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    auto ch = to_ints(get_i64vec(p, 0, {0}));
    auto hs = to_ints(get_i64vec(p, 1, {256}));
    auto rg = to_floats(get_f64vec(p, 2, {0, 256}));
    std::vector<cv::Mat> b{in_mat(i, 0)};
    cv::Mat mask = (k.size() > 1 && k[1] == 1) ? cv::Mat() : in_mat(i, 1);
    // If caller preallocated outs[0], cv::calcHist accumulates/resizes into it via OutputArray.
    cv::calcHist(b, ch, mask, o[0], hs, rg, get_i64(p, 3, 0) != 0);
}), std::vector<ParamSpec>({P("channels", "i64vec", "[0]"), P("histSize", "i64vec", "[256]"), P("ranges", "f64vec", "[0,256]"), P("accumulate", "i64", "0")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.calcBackProject", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    auto ch = to_ints(get_i64vec(p, 0, {0}));
    auto rg = to_floats(get_f64vec(p, 1, {0, 256}));
    std::vector<cv::Mat> b{in_mat(i, 0)};
    cv::calcBackProject(b, ch, i.at(1), o[0], rg, get_f64(p, 2, 1.0));
}), std::vector<ParamSpec>({P("channels", "i64vec", "[0]"), P("ranges", "f64vec", "[0,256]"), P("scale", "f64", "1.0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.compareHist", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    s = {cv::compareHist(i.at(0), i.at(1), static_cast<int>(get_i64(p, 0, 0)))};
}), std::vector<ParamSpec>({P("method", "i64", "0")}), M(0, false, "[score]", "", "float"));

// Vector forms reserve the first input for the mask or histogram. Each remaining
// matrix is a separate source, with channels numbered across the entire vector.
REGISTER_OP("imgproc.calcHistND", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    CV_Assert(i.size() >= 2);
    ensure_outs(o, 1);
    const std::vector<cv::Mat> images(i.begin() + 1, i.end());
    cv::calcHist(images, to_ints(get_i64vec(p, 0, {0})), ia(i, k, 0), o[0],
                 to_ints(get_i64vec(p, 1, {256})), to_floats(get_f64vec(p, 2, {0, 256})),
                 get_i64(p, 3, 0) != 0);
}), std::vector<ParamSpec>({P("channels", "i64vec", "[0]"), P("histSize", "i64vec", "[256]"), P("ranges", "f64vec", "[0,256]"), P("accumulate", "i64", "0")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.calcBackProjectND", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    CV_Assert(i.size() >= 2);
    ensure_outs(o, 1);
    const std::vector<cv::Mat> images(i.begin() + 1, i.end());
    cv::calcBackProject(images, to_ints(get_i64vec(p, 0, {0})), i[0], o[0],
                        to_floats(get_f64vec(p, 1, {0, 256})), get_f64(p, 2, 1.0));
}), std::vector<ParamSpec>({P("channels", "i64vec", "[0]"), P("ranges", "f64vec", "[0,256]"), P("scale", "f64", "1.0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.compareHistND", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    s = {cv::compareHist(i.at(0), i.at(1), static_cast<int>(get_i64(p, 0, 0)))};
}), std::vector<ParamSpec>({P("method", "i64", "0")}), M(0, false, "[score]", "", "float"));

REGISTER_OP("imgproc.equalizeHist", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::equalizeHist(i.at(0), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.matchTemplate", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::matchTemplate(i.at(0), i.at(1), o[0], static_cast<int>(get_i64(p, 0, 5)), ia(i, k, 2));
}), std::vector<ParamSpec>({P("method", "i64", "5")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.Canny", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::Canny(i.at(0), o[0], get_f64(p, 0, 50.0), get_f64(p, 1, 150.0), static_cast<int>(get_i64(p, 2, 3)), get_i64(p, 3, 0) != 0);
}), std::vector<ParamSpec>({P("threshold1", "f64", "50"), P("threshold2", "f64", "150"), P("apertureSize", "i64", "3"), P("L2gradient", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.cornerHarris", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::cornerHarris(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 2)), static_cast<int>(get_i64(p, 1, 3)), get_f64(p, 2, 0.04), static_cast<int>(get_i64(p, 3, 4)));
}), std::vector<ParamSpec>({P("blockSize", "i64", "2"), P("ksize", "i64", "3"), P("k", "f64", "0.04"), P("borderType", "i64", "4")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.cornerMinEigenVal", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::cornerMinEigenVal(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 2)), static_cast<int>(get_i64(p, 1, 3)), static_cast<int>(get_i64(p, 2, 4)));
}), std::vector<ParamSpec>({P("blockSize", "i64", "2"), P("ksize", "i64", "3"), P("borderType", "i64", "4")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.cornerSubPix", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    o[0] = i.at(1).clone();
    cv::cornerSubPix(i.at(0), o[0], get_size(p, 0, 5, 5), get_size(p, 1, -1, -1), get_criteria(p, 2, cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01)));
}), std::vector<ParamSpec>({P("win", "i64vec", "[5,5]"), P("zeroZone", "i64vec", "[-1,-1]"), P("criteria", "i64vec", "[3,30,0]")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.goodFeaturesToTrack", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    std::vector<cv::Point2f> corners;
    using GFT = void(*)(cv::InputArray, cv::OutputArray, int, double, double, cv::InputArray, int, bool, double);
    static_cast<GFT>(&cv::goodFeaturesToTrack)(i.at(0), corners, static_cast<int>(get_i64(p, 0, 100)), get_f64(p, 1, 0.01), get_f64(p, 2, 10.0), ia(i, k, 1), static_cast<int>(get_i64(p, 3, 3)), get_i64(p, 4, 0) != 0, get_f64(p, 5, 0.04));
    cv::Mat m = corners.empty() ? cv::Mat() : cv::Mat(corners);
    o = {m};
}), std::vector<ParamSpec>({P("maxCorners", "i64", "100"), P("qualityLevel", "f64", "0.01"), P("minDistance", "f64", "10.0"), P("blockSize", "i64", "3"), P("useHarrisDetector", "i64", "0"), P("k", "f64", "0.04")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.HoughLines", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    std::vector<cv::Vec2f> lines;
    cv::HoughLines(i.at(0), lines, get_f64(p, 0, 1.0), get_f64(p, 1, CV_PI / 180.0), static_cast<int>(get_i64(p, 2, 80)), get_f64(p, 3, 0.0), get_f64(p, 4, 0.0), get_f64(p, 5, 0.0), get_f64(p, 6, CV_PI));
    o = {lines.empty() ? cv::Mat() : cv::Mat(lines)};
}), std::vector<ParamSpec>({P("rho", "f64", "1.0"), P("theta", "f64", "0.017453292519943295"), P("threshold", "i64", "80"), P("srn", "f64", "0.0"), P("stn", "f64", "0.0"), P("min_theta", "f64", "0.0"), P("max_theta", "f64", "3.141592653589793")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.HoughLinesP", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(i.at(0), lines, get_f64(p, 0, 1.0), get_f64(p, 1, CV_PI / 180.0), static_cast<int>(get_i64(p, 2, 50)), get_f64(p, 3, 50.0), get_f64(p, 4, 10.0));
    o = {lines.empty() ? cv::Mat() : cv::Mat(lines)};
}), std::vector<ParamSpec>({P("rho", "f64", "1.0"), P("theta", "f64", "0.017453292519943295"), P("threshold", "i64", "50"), P("minLineLength", "f64", "50.0"), P("maxLineGap", "f64", "10.0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.HoughCircles", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    std::vector<cv::Vec3f> circles;
    cv::HoughCircles(i.at(0), circles, static_cast<int>(get_i64(p, 0, 3)), get_f64(p, 1, 1.0), get_f64(p, 2, 20.0), get_f64(p, 3, 100.0), get_f64(p, 4, 100.0), static_cast<int>(get_i64(p, 5, 0)), static_cast<int>(get_i64(p, 6, 0)));
    o = {circles.empty() ? cv::Mat() : cv::Mat(circles)};
}), std::vector<ParamSpec>({P("method", "i64", "3"), P("dp", "f64", "1.0"), P("minDist", "f64", "20.0"), P("param1", "f64", "100.0"), P("param2", "f64", "100.0"), P("minRadius", "i64", "0"), P("maxRadius", "i64", "0")}), M(1, false, "", "", "float"));
