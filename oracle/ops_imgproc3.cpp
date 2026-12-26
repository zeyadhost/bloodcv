#include "registry.hpp"
#include <opencv2/imgproc.hpp>
#include <climits>

using namespace bcvor;

static ParamSpec P(const char* n, const char* k, const char* d) { return {n, k, d}; }
static OpMeta M(int slots, bool vec, const char* sc, const char* in, const char* tol = "exact") {
    return OpMeta{slots, vec, sc, in, tol};
}

static cv::Point2f point2f_param(const std::vector<Param>& p, size_t idx, double dx = 0, double dy = 0) {
    auto v = get_f64vec(p, idx, {dx, dy});
    if (v.size() < 2) return cv::Point2f(static_cast<float>(dx), static_cast<float>(dy));
    return cv::Point2f(static_cast<float>(v[0]), static_cast<float>(v[1]));
}

REGISTER_OP("imgproc.findContours", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>& ints) {
    std::vector<std::vector<cv::Point>> cs;
    std::vector<cv::Vec4i> h;
    cv::findContours(i.at(0), cs, h, static_cast<int>(get_i64(p, 0, 0)), static_cast<int>(get_i64(p, 1, 1)), get_point(p, 2, 0, 0));
    o.clear();
    for (const auto& c : cs) o.push_back(contour_mat(c));
    ints.clear();
    for (const auto& v : h) { ints.push_back(v[0]); ints.push_back(v[1]); ints.push_back(v[2]); ints.push_back(v[3]); }
}), std::vector<ParamSpec>({P("mode", "i64", "0"), P("method", "i64", "1"), P("offset", "i64vec", "[0,0]")}), M(0, true, "", "flattened [next,prev,first_child,parent]*ncontours"));

REGISTER_OP("imgproc.drawContours", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    auto cs = mats_to_contours(i, 1, i.size());
    cv::Mat img = i.at(0).clone();
    cv::drawContours(img, cs, static_cast<int>(get_i64(p, 0, -1)), get_scalar(p, 1, cv::Scalar(255, 255, 255)), static_cast<int>(get_i64(p, 2, 1)), static_cast<int>(get_i64(p, 3, 8)), cv::noArray(), static_cast<int>(get_i64(p, 4, INT_MAX)), get_point(p, 5, 0, 0));
    o = {img};
}), std::vector<ParamSpec>({P("contourIdx", "i64", "-1"), P("color", "scalar", "[255,255,255,0]"), P("thickness", "i64", "1"), P("lineType", "i64", "8"), P("maxLevel", "i64", "2147483647"), P("offset", "i64vec", "[0,0]")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.contourArea", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    auto c = mat_to_contour(i.at(0));
    s = {cv::contourArea(c, get_i64(p, 0, 0) != 0)};
}), std::vector<ParamSpec>({P("oriented", "i64", "0")}), M(0, false, "[area]", "", "float"));

REGISTER_OP("imgproc.arcLength", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    auto c = mat_to_contour(i.at(0));
    s = {cv::arcLength(c, get_i64(p, 0, 1) != 0)};
}), std::vector<ParamSpec>({P("closed", "i64", "1")}), M(0, false, "[length]", "", "float"));

REGISTER_OP("imgproc.boundingRect", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>&, std::vector<int64_t>& ints) {
    auto c = mat_to_contour(i.at(0));
    cv::Rect r = cv::boundingRect(c);
    ints = {r.x, r.y, r.width, r.height};
}), std::vector<ParamSpec>({}), M(0, false, "", "[x,y,w,h]"));

REGISTER_OP("imgproc.minEnclosingCircle", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    auto c = mat_to_contour(i.at(0));
    cv::Point2f center; float radius = 0;
    cv::minEnclosingCircle(c, center, radius);
    s = {center.x, center.y, radius};
}), std::vector<ParamSpec>({}), M(0, false, "[cx,cy,radius]", "", "float"));

REGISTER_OP("imgproc.minAreaRect", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>& s, std::vector<int64_t>&) {
    auto c = mat_to_contour(i.at(0));
    cv::RotatedRect rr = cv::minAreaRect(c);
    s = {rr.center.x, rr.center.y, rr.size.width, rr.size.height, rr.angle};
    cv::Point2f box[4]; rr.points(box);
    o = {cv::Mat(4, 1, CV_32FC2, box).clone()};
}), std::vector<ParamSpec>({}), M(1, false, "[cx,cy,w,h,angle]", "", "float"));

REGISTER_OP("imgproc.convexHull", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat h; cv::convexHull(i.at(0), h, get_i64(p, 0, 0) != 0, get_i64(p, 1, 1) != 0);
    o = {h};
}), std::vector<ParamSpec>({P("clockwise", "i64", "0"), P("returnPoints", "i64", "1")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.convexityDefects", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat d; cv::convexityDefects(i.at(0), i.at(1), d);
    o = {d};
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.approxPolyDP", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    std::vector<cv::Point> approx;
    cv::approxPolyDP(mat_to_contour(i.at(0)), approx, get_f64(p, 0, 1.0), get_i64(p, 1, 1) != 0);
    o = {contour_mat(approx)};
}), std::vector<ParamSpec>({P("epsilon", "f64", "1.0"), P("closed", "i64", "1")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.pointPolygonTest", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    s = {cv::pointPolygonTest(mat_to_contour(i.at(0)), point2f_param(p, 0), get_i64(p, 1, 0) != 0)};
}), std::vector<ParamSpec>({P("pt", "f64vec", "[0,0]"), P("measureDist", "i64", "0")}), M(0, false, "[result]", "", "float"));

REGISTER_OP("imgproc.moments", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    // Pass contour points vector when Nx1 CV_32SC2 so spatial moments match contour path; OpenCV handles Mat directly too.
    cv::Moments m = cv::moments(i.at(0), get_i64(p, 0, 0) != 0);
    s = {m.m00, m.m10, m.m01, m.m20, m.m11, m.m02, m.m30, m.m21, m.m12, m.m03};
}), std::vector<ParamSpec>({P("binaryImage", "i64", "0")}), M(0, false, "[m00,m10,m01,m20,m11,m02,m30,m21,m12,m03]", "", "float"));

REGISTER_OP("imgproc.matchShapes", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    s = {cv::matchShapes(i.at(0), i.at(1), static_cast<int>(get_i64(p, 0, 1)), get_f64(p, 1, 0.0))};
}), std::vector<ParamSpec>({P("method", "i64", "1"), P("parameter", "f64", "0.0")}), M(0, false, "[distance]", "", "float"));

REGISTER_OP("imgproc.isContourConvex", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>&, std::vector<int64_t>& ints) {
    ints = {cv::isContourConvex(mat_to_contour(i.at(0))) ? 1 : 0};
}), std::vector<ParamSpec>({}), M(0, false, "", "[isConvex]"));

REGISTER_OP("imgproc.fitEllipse", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    cv::RotatedRect rr = cv::fitEllipse(mat_to_contour(i.at(0)));
    s = {rr.center.x, rr.center.y, rr.size.width, rr.size.height, rr.angle};
}), std::vector<ParamSpec>({}), M(0, false, "[cx,cy,w,h,angle]", "", "float"));

REGISTER_OP("imgproc.fitLine", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    cv::Mat line;
    cv::fitLine(mat_to_contour(i.at(0)), line, static_cast<int>(get_i64(p, 0, 2)), get_f64(p, 1, 0.0), get_f64(p, 2, 0.01), get_f64(p, 3, 0.01));
    const float* q = line.ptr<float>();
    s = {q[0], q[1], q[2], q[3]};
}), std::vector<ParamSpec>({P("distType", "i64", "2"), P("param", "f64", "0.0"), P("reps", "f64", "0.01"), P("aeps", "f64", "0.01")}), M(0, false, "[vx,vy,x0,y0]", "", "float"));

static cv::Mat canvas(const OpInputs& i) { return i.at(0).clone(); }

REGISTER_OP("imgproc.fillPoly", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    auto polys = mats_to_contours(i, 1, i.size());
    cv::Mat img = canvas(i);
    cv::fillPoly(img, polys, get_scalar(p, 0, cv::Scalar(255)), static_cast<int>(get_i64(p, 1, 8)), static_cast<int>(get_i64(p, 2, 0)), get_point(p, 3, 0, 0));
    o = {img};
}), std::vector<ParamSpec>({P("color", "scalar", "[255,255,255,255]"), P("lineType", "i64", "8"), P("shift", "i64", "0"), P("offset", "i64vec", "[0,0]")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.fillConvexPoly", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    auto poly = mat_to_contour(i.at(1));
    cv::Mat img = canvas(i);
    cv::fillConvexPoly(img, poly, get_scalar(p, 0, cv::Scalar(255)), static_cast<int>(get_i64(p, 1, 8)), static_cast<int>(get_i64(p, 2, 0)));
    o = {img};
}), std::vector<ParamSpec>({P("color", "scalar", "[255,255,255,255]"), P("lineType", "i64", "8"), P("shift", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.polylines", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    auto polys = mats_to_contours(i, 1, i.size());
    cv::Mat img = canvas(i);
    cv::polylines(img, polys, get_i64(p, 0, 1) != 0, get_scalar(p, 1, cv::Scalar(255)), static_cast<int>(get_i64(p, 2, 1)), static_cast<int>(get_i64(p, 3, 8)), static_cast<int>(get_i64(p, 4, 0)));
    o = {img};
}), std::vector<ParamSpec>({P("isClosed", "i64", "1"), P("color", "scalar", "[255,255,255,255]"), P("thickness", "i64", "1"), P("lineType", "i64", "8"), P("shift", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.line", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat img = canvas(i);
    cv::line(img, get_point(p, 0, 0, 0), get_point(p, 1, 1, 1), get_scalar(p, 2, cv::Scalar(255)), static_cast<int>(get_i64(p, 3, 1)), static_cast<int>(get_i64(p, 4, 8)), static_cast<int>(get_i64(p, 5, 0)));
    o = {img};
}), std::vector<ParamSpec>({P("pt1", "i64vec", "[0,0]"), P("pt2", "i64vec", "[10,10]"), P("color", "scalar", "[255,255,255,255]"), P("thickness", "i64", "1"), P("lineType", "i64", "8"), P("shift", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.arrowedLine", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat img = canvas(i);
    cv::arrowedLine(img, get_point(p, 0, 0, 0), get_point(p, 1, 10, 10), get_scalar(p, 2, cv::Scalar(255)), static_cast<int>(get_i64(p, 3, 1)), static_cast<int>(get_i64(p, 4, 8)), static_cast<int>(get_i64(p, 5, 0)), get_f64(p, 6, 0.1));
    o = {img};
}), std::vector<ParamSpec>({P("pt1", "i64vec", "[0,0]"), P("pt2", "i64vec", "[10,10]"), P("color", "scalar", "[255,255,255,255]"), P("thickness", "i64", "1"), P("lineType", "i64", "8"), P("shift", "i64", "0"), P("tipLength", "f64", "0.1")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.rectangle", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat img = canvas(i);
    cv::Rect r;
    auto rec = get_i64vec(p, 0, {0, 0, 10, 10});
    if (rec.size() >= 4) r = cv::Rect(static_cast<int>(rec[0]), static_cast<int>(rec[1]), static_cast<int>(rec[2]), static_cast<int>(rec[3]));
    cv::rectangle(img, r, get_scalar(p, 1, cv::Scalar(255)), static_cast<int>(get_i64(p, 2, 1)), static_cast<int>(get_i64(p, 3, 8)), static_cast<int>(get_i64(p, 4, 0)));
    o = {img};
}), std::vector<ParamSpec>({P("rec", "i64vec", "[0,0,10,10]"), P("color", "scalar", "[255,255,255,255]"), P("thickness", "i64", "1"), P("lineType", "i64", "8"), P("shift", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.circle", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat img = canvas(i);
    cv::circle(img, get_point(p, 0, 5, 5), static_cast<int>(get_i64(p, 1, 3)), get_scalar(p, 2, cv::Scalar(255)), static_cast<int>(get_i64(p, 3, 1)), static_cast<int>(get_i64(p, 4, 8)), static_cast<int>(get_i64(p, 5, 0)));
    o = {img};
}), std::vector<ParamSpec>({P("center", "i64vec", "[5,5]"), P("radius", "i64", "3"), P("color", "scalar", "[255,255,255,255]"), P("thickness", "i64", "1"), P("lineType", "i64", "8"), P("shift", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.ellipse", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat img = canvas(i);
    cv::ellipse(img, get_point(p, 0, 10, 10), get_size(p, 1, 5, 3), get_f64(p, 2, 0.0), get_f64(p, 3, 0.0), get_f64(p, 4, 360.0), get_scalar(p, 5, cv::Scalar(255)), static_cast<int>(get_i64(p, 6, 1)), static_cast<int>(get_i64(p, 7, 8)));
    o = {img};
}), std::vector<ParamSpec>({P("center", "i64vec", "[10,10]"), P("axes", "i64vec", "[5,3]"), P("angle", "f64", "0.0"), P("startAngle", "f64", "0.0"), P("endAngle", "f64", "360.0"), P("color", "scalar", "[255,255,255,255]"), P("thickness", "i64", "1"), P("lineType", "i64", "8")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.putText", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat img = canvas(i);
    cv::putText(img, get_str(p, 0, "A"), get_point(p, 1, 2, 15), static_cast<int>(get_i64(p, 2, 0)), get_f64(p, 3, 0.5), get_scalar(p, 4, cv::Scalar(255)), static_cast<int>(get_i64(p, 5, 1)), static_cast<int>(get_i64(p, 6, 8)), get_i64(p, 7, 0) != 0);
    o = {img};
}), std::vector<ParamSpec>({P("text", "str", "\"A\""), P("org", "i64vec", "[2,15]"), P("fontFace", "i64", "0"), P("fontScale", "f64", "0.5"), P("color", "scalar", "[255,255,255,255]"), P("thickness", "i64", "1"), P("lineType", "i64", "8"), P("bottomLeftOrigin", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("imgproc.getTextSize", ([](const std::vector<cv::Mat>&, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>&, std::vector<int64_t>& ints) {
    int base = 0;
    cv::Size s = cv::getTextSize(get_str(p, 0, "A"), static_cast<int>(get_i64(p, 1, 0)), get_f64(p, 2, 0.5), static_cast<int>(get_i64(p, 3, 1)), &base);
    ints = {s.width, s.height, base};
}), std::vector<ParamSpec>({P("text", "str", "\"A\""), P("fontFace", "i64", "0"), P("fontScale", "f64", "0.5"), P("thickness", "i64", "1")}), M(0, false, "", "[w,h,baseLine]"));

REGISTER_OP("imgproc.clipLine", ([](const std::vector<cv::Mat>&, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>&, std::vector<int64_t>& ints) {
    auto sz = get_i64vec(p, 0, {100, 100});
    auto a = get_i64vec(p, 1, {0, 0}), b = get_i64vec(p, 2, {10, 10});
    cv::Point p1(static_cast<int>(a[0]), static_cast<int>(a[1])), p2(static_cast<int>(b[0]), static_cast<int>(b[1]));
    bool ok = cv::clipLine(cv::Size(static_cast<int>(sz[0]), static_cast<int>(sz[1])), p1, p2);
    ints = {ok ? 1 : 0, p1.x, p1.y, p2.x, p2.y};
}), std::vector<ParamSpec>({P("imgSize", "i64vec", "[100,100]"), P("pt1", "i64vec", "[0,0]"), P("pt2", "i64vec", "[10,10]")}), M(0, false, "", "[inside,x1,y1,x2,y2]"));
