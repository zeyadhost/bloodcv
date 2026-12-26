#include "registry.hpp"
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

using namespace bcvor;

static ParamSpec P(const char* n, const char* k, const char* d) { return {n, k, d}; }
static OpMeta M(int slots, bool vec, const char* sc, const char* in, const char* tol = "exact") {
    return OpMeta{slots, vec, sc, in, tol};
}

REGISTER_OP("imgproc.distanceTransform", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::distanceTransform(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 2)), static_cast<int>(get_i64(p, 1, 3)), static_cast<int>(get_i64(p, 2, 5)));
}), std::vector<ParamSpec>({P("distanceType", "i64", "2"), P("maskSize", "i64", "3"), P("dstType", "i64", "5")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.distanceTransformWithLabels", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat dst, labels;
    cv::distanceTransform(i.at(0), dst, labels, static_cast<int>(get_i64(p, 0, 2)), static_cast<int>(get_i64(p, 1, 3)), static_cast<int>(get_i64(p, 2, 0)));
    o = {dst, labels};
}), std::vector<ParamSpec>({P("distanceType", "i64", "2"), P("maskSize", "i64", "3"), P("labelType", "i64", "0")}), M(2, false, "", "", "float"));

REGISTER_OP("imgproc.floodFill", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>& ints) {
    ensure_outs(o, 1);
    o[0] = i.at(0).clone();
    cv::Point seed = get_point(p, 1, 0, 0);
    cv::Scalar nv = get_scalar(p, 2, cv::Scalar(255));
    cv::Scalar lo = get_scalar(p, 3), up = get_scalar(p, 4);
    int flags = static_cast<int>(get_i64(p, 5, 4));
    cv::Rect rect;
    bool um = get_i64(p, 0, 0) != 0;
    if (um) {
        cv::Mat mask;
        if (i.size() > 1 && !i[1].empty()) mask = i[1].clone();
        else mask = cv::Mat(i[0].rows + 2, i[0].cols + 2, CV_8UC1, cv::Scalar(0));
        int r = cv::floodFill(o[0], mask, seed, nv, &rect, lo, up, flags);
        o.resize(2);
        o[1] = mask;
        ints = {r, rect.x, rect.y, rect.width, rect.height};
    } else {
        int r = cv::floodFill(o[0], seed, nv, &rect, lo, up, flags);
        ints = {r, rect.x, rect.y, rect.width, rect.height};
    }
}), std::vector<ParamSpec>({P("use_mask", "i64", "0"), P("seedPoint", "i64vec", "[0,0]"), P("newVal", "scalar", "[255,255,255,255]"), P("loDiff", "scalar", "[0,0,0,0]"), P("upDiff", "scalar", "[0,0,0,0]"), P("flags", "i64", "4")}), M(2, false, "outs[1]=mask iff use_mask=1", "[retval,x,y,w,h]"));

REGISTER_OP("imgproc.connectedComponents", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>& ints) {
    ensure_outs(o, 1);
    cv::Mat labels;
    int n = cv::connectedComponents(i.at(0), labels, static_cast<int>(get_i64(p, 0, 8)), static_cast<int>(get_i64(p, 1, 4)), static_cast<int>(get_i64(p, 2, 0)));
    o = {labels};
    ints = {n};
}), std::vector<ParamSpec>({P("connectivity", "i64", "8"), P("ltype", "i64", "4"), P("ccltype", "i64", "0")}), M(1, false, "", "[count]"));

REGISTER_OP("imgproc.connectedComponentsWithStats", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>& ints) {
    cv::Mat labels, stats, centroids;
    int n = cv::connectedComponentsWithStats(i.at(0), labels, stats, centroids, static_cast<int>(get_i64(p, 0, 8)), static_cast<int>(get_i64(p, 1, 4)), static_cast<int>(get_i64(p, 2, 0)));
    o = {labels, stats, centroids};
    ints = {n};
}), std::vector<ParamSpec>({P("connectivity", "i64", "8"), P("ltype", "i64", "4"), P("ccltype", "i64", "0")}), M(3, false, "", "[count]"));

REGISTER_OP("imgproc.pyrDown", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::pyrDown(i.at(0), o[0], get_size(p, 0, 0, 0), static_cast<int>(get_i64(p, 1, 4)));
}), std::vector<ParamSpec>({P("dstsize", "i64vec", "[0,0]"), P("borderType", "i64", "4")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.pyrUp", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::pyrUp(i.at(0), o[0], get_size(p, 0, 0, 0), static_cast<int>(get_i64(p, 1, 4)));
}), std::vector<ParamSpec>({P("dstsize", "i64vec", "[0,0]"), P("borderType", "i64", "4")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.buildPyramid", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    std::vector<cv::Mat> pyr; cv::buildPyramid(i.at(0), pyr, static_cast<int>(get_i64(p, 0, 2)));
    o = pyr;
}), std::vector<ParamSpec>({P("maxlevel", "i64", "2")}), M(0, true, "", "", "float"));

REGISTER_OP("imgproc.accumulate", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    if (o[0].empty()) o[0] = i.at(1).clone(); // ins = [src, accumulator, mask?]
    cv::accumulate(i.at(0), o[0], ia(i, k, 2));
}), std::vector<ParamSpec>({}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.accumulateSquare", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    if (o[0].empty()) o[0] = i.at(1).clone();
    cv::accumulateSquare(i.at(0), o[0], ia(i, k, 2));
}), std::vector<ParamSpec>({}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.accumulateProduct", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    if (o[0].empty()) o[0] = i.at(2).clone(); // ins = [src1, src2, accumulator]
    cv::accumulateProduct(i.at(0), i.at(1), o[0], ia(i, k, 3));
}), std::vector<ParamSpec>({}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.accumulateWeighted", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    if (o[0].empty()) o[0] = i.at(1).clone(); // ins = [src, accumulator]
    cv::accumulateWeighted(i.at(0), o[0], get_f64(p, 0, 0.5), ia(i, k, 2));
}), std::vector<ParamSpec>({P("alpha", "f64", "0.5")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.createHanningWindow", ([](const std::vector<cv::Mat>&, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::createHanningWindow(o[0], get_size(p, 0, 32, 32), static_cast<int>(get_i64(p, 1, 5)));
}), std::vector<ParamSpec>({P("winSize", "i64vec", "[32,32]"), P("type", "i64", "5")}), M(1, false, "", "", "float"));

REGISTER_OP("imgproc.phaseCorrelate", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    double resp = 0.0;
    cv::Point2d d = cv::phaseCorrelate(i.at(0), i.at(1), ia(i, k, 2), &resp);
    s = {d.x, d.y, resp};
}), std::vector<ParamSpec>({}), M(0, false, "[dx,dy,response]", "", "float"));

REGISTER_OP("imgproc.calcOpticalFlowPyrLK", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    std::vector<cv::Point2f> prev, next;
    cv::Mat srcpts = i.at(2);
    for (int y = 0; y < srcpts.rows; ++y)
        for (int x = 0; x < srcpts.cols; ++x) prev.push_back(srcpts.at<cv::Point2f>(y, x));
    cv::Mat status, err;
    cv::calcOpticalFlowPyrLK(i.at(0), i.at(1), prev, next, status, err, get_size(p, 0, 21, 21), static_cast<int>(get_i64(p, 1, 3)), get_criteria(p, 2, cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01)), static_cast<int>(get_i64(p, 3, 0)), get_f64(p, 4, 1e-4));
    cv::Mat nextm = next.empty() ? cv::Mat() : cv::Mat(next);
    o = {nextm, status, err};
}), std::vector<ParamSpec>({P("winSize", "i64vec", "[21,21]"), P("maxLevel", "i64", "3"), P("criteria", "i64vec", "[3,30,0]"), P("flags", "i64", "0"), P("minEigThreshold", "f64", "0.0001")}), M(3, false, "", "", "float"));

REGISTER_OP("imgproc.calcOpticalFlowFarneback", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    // params: pyr_scale, levels, winsize, iterations, poly_n, poly_sigma, flags
    cv::Mat flow;
    int flags = static_cast<int>(get_i64(p, 6, 0));
    if ((flags & cv::OPTFLOW_USE_INITIAL_FLOW) && i.size() > 2 && !i[2].empty()) flow = i[2].clone();
    cv::calcOpticalFlowFarneback(i.at(0), i.at(1), flow, get_f64(p, 0, 0.5), static_cast<int>(get_i64(p, 1, 3)), static_cast<int>(get_i64(p, 2, 15)), static_cast<int>(get_i64(p, 3, 3)), static_cast<int>(get_i64(p, 4, 5)), get_f64(p, 5, 1.2), flags);
    o = {flow};
}), std::vector<ParamSpec>({P("pyr_scale", "f64", "0.5"), P("levels", "i64", "3"), P("winsize", "i64", "15"), P("iterations", "i64", "3"), P("poly_n", "i64", "5"), P("poly_sigma", "f64", "1.2"), P("flags", "i64", "0")}), M(1, false, "", "", "float"));
