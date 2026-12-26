#include "registry.hpp"
#include <opencv2/core.hpp>
#include <cfloat>

using namespace bcvor;

static ParamSpec P(const char* n, const char* k, const char* d) { return {n, k, d}; }
static OpMeta M(int slots, bool vec, const char* sc, const char* in, const char* tol = "exact") {
    return OpMeta{slots, vec, sc, in, tol};
}

REGISTER_OP("core.sum", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    put_scalar4(s, cv::sum(ia(i, k, 0)));
}), std::vector<ParamSpec>({}), M(0, false, "[s0,s1,s2,s3]", "", "float"));

REGISTER_OP("core.mean", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    put_scalar4(s, cv::mean(ia(i, k, 0), ia(i, k, 1)));
}), std::vector<ParamSpec>({}), M(0, false, "[m0,m1,m2,m3]", "", "float"));

REGISTER_OP("core.meanStdDev", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    cv::Scalar mean, sd;
    cv::meanStdDev(ia(i, k, 0), mean, sd, ia(i, k, 1));
    s = {mean[0], mean[1], mean[2], mean[3], sd[0], sd[1], sd[2], sd[3]};
}), std::vector<ParamSpec>({}), M(0, false, "[mean0..3,std0..3] (8 values)", "", "float"));

REGISTER_OP("core.countNonZero", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>&, std::vector<int64_t>& ints) {
    ints = {cv::countNonZero(ia(i, k, 0))};
}), std::vector<ParamSpec>({}), M(0, false, "", "[countNonZero]"));

REGISTER_OP("core.norm", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    s = {cv::norm(ia(i, k, 0), static_cast<int>(get_i64(p, 0, 4)), ia(i, k, 1))};
}), std::vector<ParamSpec>({P("normType", "i64", "4")}), M(0, false, "[norm]", "", "float"));

REGISTER_OP("core.normDiff", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    s = {cv::norm(ia(i, k, 0), ia(i, k, 1), static_cast<int>(get_i64(p, 0, 4)), ia(i, k, 2))};
}), std::vector<ParamSpec>({P("normType", "i64", "4")}), M(0, false, "[norm]", "", "float"));

REGISTER_OP("core.normalize", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::normalize(ia(i, k, 0), o[0], get_f64(p, 0, 1.0), get_f64(p, 1, 0.0), static_cast<int>(get_i64(p, 2, 4)), static_cast<int>(get_i64(p, 3, -1)), ia(i, k, 1));
}), std::vector<ParamSpec>({P("alpha", "f64", "1.0"), P("beta", "f64", "0.0"), P("normType", "i64", "4"), P("dtype", "i64", "-1")}), M(1, false, "", "", "float"));

REGISTER_OP("core.minMaxLoc", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>& ints) {
    double mn = 0, mx = 0; cv::Point pmin, pmax;
    cv::minMaxLoc(ia(i, k, 0), &mn, &mx, &pmin, &pmax, ia(i, k, 1));
    s = {mn, mx};
    ints = {pmin.x, pmin.y, pmax.x, pmax.y};
}), std::vector<ParamSpec>({}), M(0, false, "[minVal,maxVal]", "[min_x,min_y,max_x,max_y]"));

REGISTER_OP("core.minMaxIdx", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>& ints) {
    double mn = 0, mx = 0; int idx[32] = {0}; int n = i.at(0).dims;
    cv::minMaxIdx(ia(i, k, 0), &mn, &mx, idx, idx + 16, ia(i, k, 1));
    s = {mn, mx};
    for (int d = 0; d < n && d < 16; ++d) ints.push_back(idx[d]);
    for (int d = 0; d < n && d < 16; ++d) ints.push_back(idx[16 + d]);
}), std::vector<ParamSpec>({}), M(0, false, "[minVal,maxVal]", "[min_idx[0..dims-1],max_idx[0..dims-1]]"));

REGISTER_OP("core.reduce", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::reduce(ia(i, k, 0), o[0], static_cast<int>(get_i64(p, 0, 0)), static_cast<int>(get_i64(p, 1, 0)), static_cast<int>(get_i64(p, 2, -1)));
}), std::vector<ParamSpec>({P("dim", "i64", "0"), P("rtype", "i64", "0"), P("dtype", "i64", "-1")}), M(1, false, "", "", "float"));

REGISTER_OP("core.transpose", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::transpose(ia(i, k, 0), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.flip", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::flip(ia(i, k, 0), o[0], static_cast<int>(get_i64(p, 0, 0)));
}), std::vector<ParamSpec>({P("flipCode", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.rotate", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::rotate(ia(i, k, 0), o[0], static_cast<int>(get_i64(p, 0, 0)));
}), std::vector<ParamSpec>({P("rotateCode", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.repeat", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::repeat(ia(i, k, 0), static_cast<int>(get_i64(p, 0, 1)), static_cast<int>(get_i64(p, 1, 1)), o[0]);
}), std::vector<ParamSpec>({P("ny", "i64", "1"), P("nx", "i64", "1")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.copyTo", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); i.at(0).copyTo(o[0], ia(i, k, 1));
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.setTo", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    if (o[0].empty() && i.size() && !i[0].empty()) o[0] = i[0].clone();
    o[0].setTo(get_scalar(p, 0), ia(i, k, 1));
}), std::vector<ParamSpec>({P("value", "scalar", "[0,0,0,0]")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.setIdentity", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    if (o[0].empty() && i.size() && !i[0].empty()) o[0] = i[0].clone();
    cv::setIdentity(o[0], get_scalar(p, 0, cv::Scalar(1, 1, 1, 1)));
}), std::vector<ParamSpec>({P("value", "scalar", "[1,1,1,1]")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.LUT", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::LUT(ia(i, k, 0), ia(i, k, 1), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.merge", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat m; cv::merge(i, m); o = {m};
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.split", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    std::vector<cv::Mat> v; cv::split(i.at(0), v); o = v;
}), std::vector<ParamSpec>({}), M(0, true, "", "", "exact"));

// mixChannels requires the caller to allocate all destinations. Preserve
// every supplied matrix, including bytes in unmapped channels.
REGISTER_OP("core.mixChannels", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    auto ft = to_ints(get_i64vec(p, 0));
    cv::mixChannels(i.data(), i.size(), o.data(), o.size(), ft.data(), ft.size() / 2);
}), std::vector<ParamSpec>({P("fromTo", "i64vec", "[]")}), M(0, true, "", "", "exact"));

REGISTER_OP("core.mixChannelsArray", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    auto ft = to_ints(get_i64vec(p, 0));
    cv::mixChannels(i, o, ft.data(), ft.size() / 2);
}), std::vector<ParamSpec>({P("fromTo", "i64vec", "[]")}), M(0, true, "", "", "exact"));

REGISTER_OP("core.mixChannelsVector", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::mixChannels(i, o, to_ints(get_i64vec(p, 0)));
}), std::vector<ParamSpec>({P("fromTo", "i64vec", "[]")}), M(0, true, "", "", "exact"));

REGISTER_OP("core.extractChannel", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::extractChannel(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)));
}), std::vector<ParamSpec>({P("coi", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.insertChannel", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    if (o[0].empty() && i.size() > 1) o[0] = i[1].clone();
    cv::insertChannel(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)));
}), std::vector<ParamSpec>({P("coi", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.gemm", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::Mat c = (k.size() > 2 && k[2] == 1) ? cv::Mat() : in_mat(i, 2);
    cv::gemm(ia(i, k, 0), ia(i, k, 1), get_f64(p, 0, 1.0), c, get_f64(p, 1, 0.0), o[0], static_cast<int>(get_i64(p, 2, 0)));
}), std::vector<ParamSpec>({P("alpha", "f64", "1.0"), P("beta", "f64", "0.0"), P("flags", "i64", "0")}), M(1, false, "", "", "float"));

REGISTER_OP("core.mulTransposed", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::mulTransposed(ia(i, k, 0), o[0], get_i64(p, 0, 1) != 0, ia(i, k, 1), get_f64(p, 1, 1.0), static_cast<int>(get_i64(p, 2, -1)));
}), std::vector<ParamSpec>({P("aTa", "i64", "1"), P("scale", "f64", "1.0"), P("dtype", "i64", "-1")}), M(1, false, "", "", "float"));

REGISTER_OP("core.determinant", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    s = {cv::determinant(i.at(0))};
}), std::vector<ParamSpec>({}), M(0, false, "[det]", "", "float"));

REGISTER_OP("core.trace", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>&, std::vector<double>& s, std::vector<int64_t>&) {
    put_scalar4(s, cv::trace(i.at(0)));
}), std::vector<ParamSpec>({}), M(0, false, "[tr0,tr1,tr2,tr3] (cv::Scalar)", "", "float"));

REGISTER_OP("core.invert", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>& s, std::vector<int64_t>&) {
    ensure_outs(o, 1); s = {cv::invert(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)))};
}), std::vector<ParamSpec>({P("flags", "i64", "0")}), M(1, false, "[retval]", "", "float"));

REGISTER_OP("core.solve", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>& ints) {
    ensure_outs(o, 1);
    bool ok = cv::solve(i.at(0), i.at(1), o[0], static_cast<int>(get_i64(p, 0, 0)));
    ints = {ok ? 1 : 0};
}), std::vector<ParamSpec>({P("flags", "i64", "0")}), M(1, false, "", "[retval]"));

REGISTER_OP("core.eigen", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>& ints) {
    cv::Mat vals, vecs; bool ok = cv::eigen(i.at(0), vals, vecs);
    o = {vals, vecs}; ints = {ok ? 1 : 0};
}), std::vector<ParamSpec>({}), M(2, false, "", "[retval]", "float"));

REGISTER_OP("core.cartToPolar", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat mag, ang; cv::cartToPolar(i.at(0), i.at(1), mag, ang, get_i64(p, 0, 0) != 0); o = {mag, ang};
}), std::vector<ParamSpec>({P("angleInDegrees", "i64", "0")}), M(2, false, "", "", "float"));

REGISTER_OP("core.polarToCart", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat x, y; cv::polarToCart(i.at(0), i.at(1), x, y, get_i64(p, 0, 0) != 0); o = {x, y};
}), std::vector<ParamSpec>({P("angleInDegrees", "i64", "0")}), M(2, false, "", "", "float"));

REGISTER_OP("core.magnitude", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::magnitude(i.at(0), i.at(1), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "float"));

REGISTER_OP("core.phase", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::phase(i.at(0), i.at(1), o[0], get_i64(p, 0, 0) != 0);
}), std::vector<ParamSpec>({P("angleInDegrees", "i64", "0")}), M(1, false, "", "", "float"));

REGISTER_OP("core.dft", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::dft(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)), static_cast<int>(get_i64(p, 1, 0)));
}), std::vector<ParamSpec>({P("flags", "i64", "0"), P("nonzeroRows", "i64", "0")}), M(1, false, "", "", "float"));

REGISTER_OP("core.idft", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::idft(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)), static_cast<int>(get_i64(p, 1, 0)));
}), std::vector<ParamSpec>({P("flags", "i64", "0"), P("nonzeroRows", "i64", "0")}), M(1, false, "", "", "float"));

REGISTER_OP("core.mulSpectrums", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::mulSpectrums(i.at(0), i.at(1), o[0], static_cast<int>(get_i64(p, 0, 0)), get_i64(p, 1, 0) != 0);
}), std::vector<ParamSpec>({P("flags", "i64", "0"), P("conjB", "i64", "0")}), M(1, false, "", "", "float"));

REGISTER_OP("core.getOptimalDFTSize", ([](const std::vector<cv::Mat>&, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>&, std::vector<int64_t>& ints) {
    ints = {cv::getOptimalDFTSize(static_cast<int>(get_i64(p, 0, 1)))};
}), std::vector<ParamSpec>({P("size", "i64", "1")}), M(0, false, "", "[optimal_size]"));

REGISTER_OP("core.convertTo", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); i.at(0).convertTo(o[0], static_cast<int>(get_i64(p, 0, -1)), get_f64(p, 1, 1.0), get_f64(p, 2, 0.0));
}), std::vector<ParamSpec>({P("rtype", "i64", "-1"), P("alpha", "f64", "1.0"), P("beta", "f64", "0.0")}), M(1, false, "", "", "float"));

REGISTER_OP("core.hconcat", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat m; cv::hconcat(i, m); o = {m};
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.vconcat", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat m; cv::vconcat(i, m); o = {m};
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.hconcatPair", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat m; cv::hconcat(i.at(0), i.at(1), m); o = {m};
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.hconcatArray", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat m; cv::hconcat(i.data(), i.size(), m); o = {m};
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.vconcatPair", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat m; cv::vconcat(i.at(0), i.at(1), m); o = {m};
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.vconcatArray", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat m; cv::vconcat(i.data(), i.size(), m); o = {m};
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

REGISTER_OP("core.sort", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::sort(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)));
}), std::vector<ParamSpec>({P("flags", "i64", "0")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.sortIdx", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1); cv::sortIdx(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)));
}), std::vector<ParamSpec>({P("flags", "i64", "0")}), M(1, false, "", "", "exact"));

static void reset_rng(int64_t seed) {
    cv::theRNG() = cv::RNG(static_cast<uint64_t>(seed));
}

static cv::Mat out_for_rng(const OpInputs& i, std::vector<cv::Mat>& o, const std::vector<Param>& p, size_t shape_param_idx) {
    ensure_outs(o, 1);
    if (o[0].empty()) {
        auto sh = get_i64vec(p, shape_param_idx);
        if (sh.size() >= 3) o[0].create(static_cast<int>(sh[0]), static_cast<int>(sh[1]), static_cast<int>(sh[2]));
        else if (!i.empty() && !i[0].empty()) o[0] = cv::Mat(i[0].rows, i[0].cols, i[0].type());
    }
    return o[0];
}

REGISTER_OP("core.randu", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    // params: low scalar, high scalar, seed i64, shape i64vec [rows, cols, typ]
    cv::Mat dst = out_for_rng(i, o, p, 3);
    reset_rng(get_i64(p, 2, 12345));
    cv::randu(dst, get_scalar(p, 0, cv::Scalar(0, 0, 0, 0)), get_scalar(p, 1, cv::Scalar(255, 255, 255, 255)));
    o[0] = dst;
}), std::vector<ParamSpec>({P("low", "scalar", "[0,0,0,0]"), P("high", "scalar", "[255,255,255,255]"), P("seed", "i64", "12345"), P("shape", "i64vec", "[16,16,0]")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.randn", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    // params: mean scalar, stddev scalar, seed i64, shape i64vec [rows, cols, typ]
    cv::Mat dst = out_for_rng(i, o, p, 3);
    reset_rng(get_i64(p, 2, 12345));
    cv::randn(dst, get_scalar(p, 0, cv::Scalar(0, 0, 0, 0)), get_scalar(p, 1, cv::Scalar(1, 1, 1, 1)));
    o[0] = dst;
}), std::vector<ParamSpec>({P("mean", "scalar", "[0,0,0,0]"), P("stddev", "scalar", "[1,1,1,1]"), P("seed", "i64", "12345"), P("shape", "i64vec", "[16,16,5]")}), M(1, false, "", "", "float"));

REGISTER_OP("core.randShuffle", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    o[0] = i.at(0).clone();
    reset_rng(get_i64(p, 1, 12345));
    cv::RNG& rng = cv::theRNG();
    cv::randShuffle(o[0], get_f64(p, 0, 1.0), &rng);
}), std::vector<ParamSpec>({P("iterFactor", "f64", "1.0"), P("seed", "i64", "12345")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.borderInterpolate", ([](const std::vector<cv::Mat>&, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>&, std::vector<int64_t>& ints) {
    ints = {cv::borderInterpolate(static_cast<int>(get_i64(p, 0, 0)), static_cast<int>(get_i64(p, 1, 10)), static_cast<int>(get_i64(p, 2, 0)))};
}), std::vector<ParamSpec>({P("p", "i64", "0"), P("len", "i64", "10"), P("borderType", "i64", "0")}), M(0, false, "", "[result]"));

REGISTER_OP("core.copyMakeBorder", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::copyMakeBorder(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)), static_cast<int>(get_i64(p, 1, 0)), static_cast<int>(get_i64(p, 2, 0)), static_cast<int>(get_i64(p, 3, 0)), static_cast<int>(get_i64(p, 4, 0)), get_scalar(p, 5));
}), std::vector<ParamSpec>({P("top", "i64", "1"), P("bottom", "i64", "1"), P("left", "i64", "1"), P("right", "i64", "1"), P("borderType", "i64", "0"), P("value", "scalar", "[0,0,0,0]")}), M(1, false, "", "", "exact"));

REGISTER_OP("core.checkRange", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>&, std::vector<double>&, std::vector<int64_t>& ints) {
    cv::Point pos(0, 0);
    bool with_pos = get_i64(p, 3, 1) != 0;
    bool ok = cv::checkRange(i.at(0), get_i64(p, 0, 1) != 0, with_pos ? &pos : nullptr,
                             get_f64(p, 1, -DBL_MAX), get_f64(p, 2, DBL_MAX));
    ints = {ok ? 1 : 0};
    if (with_pos) ints.insert(ints.end(), {pos.x, pos.y});
}), std::vector<ParamSpec>({P("quiet", "i64", "1"), P("minVal", "f64", "-1e308"), P("maxVal", "f64", "1e308"), P("withPos", "i64", "1")}), M(0, false, "", "[ok[,pos_x,pos_y]]"));

REGISTER_OP("core.findNonZero", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat dst; cv::findNonZero(i.at(0), dst); o = {dst};
}), std::vector<ParamSpec>({}), M(1, false, "", "", "exact"));

// Exercise the real parent allocation, including pixels on all four sides of the submatrix.
REGISTER_OP("core.adjustROI", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>& ints) {
    const auto r = get_i64vec(p, 0), d = get_i64vec(p, 1);
    CV_Assert(r.size() == 4 && d.size() == 4);
    cv::Mat roi = i.at(0)(cv::Rect((int)r[0], (int)r[1], (int)r[2], (int)r[3]));
    cv::Size whole;
    cv::Point ofs;
    roi.locateROI(whole, ofs);
    ints = {whole.width, whole.height, ofs.x, ofs.y};
    roi.adjustROI((int)d[0], (int)d[1], (int)d[2], (int)d[3]);
    ints.insert(ints.end(), {roi.rows, roi.cols, roi.isSubmatrix(), roi.isContinuous()});
    o = {roi.clone()};
}), std::vector<ParamSpec>({P("rect", "i64vec", "[]"), P("deltas", "i64vec", "[]")}), M(1, false, "", "[width,height,x,y,rows,cols,sub,continuous]"));

REGISTER_OP("core.SVDecomp", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    cv::Mat w, u, vt;
    cv::SVDecomp(i.at(0), w, u, vt, static_cast<int>(get_i64(p, 0, 0)));
    o = {w, u, vt};
}), std::vector<ParamSpec>({P("flags", "i64", "0")}), M(3, false, "", "", "float"));

REGISTER_OP("core.SVBackSubst", ([](const OpInputs& i, const std::vector<uint8_t>& k, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::SVBackSubst(ia(i, k, 0), ia(i, k, 1), ia(i, k, 2), ia(i, k, 3), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", "", "float"));

REGISTER_OP("core.transposeND", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::transposeND(i.at(0), to_ints(get_i64vec(p, 0)), o[0]);
}), std::vector<ParamSpec>({P("order", "i64vec", "[]")}), M(1, false, "", ""));

REGISTER_OP("core.flipND", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::flipND(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)));
}), std::vector<ParamSpec>({P("axis", "i64", "0")}), M(1, false, "", ""));

REGISTER_OP("core.broadcast", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>&, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::broadcast(i.at(0), i.at(1), o[0]);
}), std::vector<ParamSpec>({}), M(1, false, "", ""));

REGISTER_OP("core.completeSymm", ([](const OpInputs&, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::completeSymm(o[0], get_i64(p, 0, 0) != 0);
}), std::vector<ParamSpec>({P("lowerToUpper", "i64", "0")}), M(1, false, "", ""));

REGISTER_OP("core.reduceArgMin", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::reduceArgMin(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)), get_i64(p, 1, 0) != 0);
}), std::vector<ParamSpec>({P("axis", "i64", "0"), P("lastIndex", "i64", "0")}), M(1, false, "", ""));

REGISTER_OP("core.reduceArgMax", ([](const OpInputs& i, const std::vector<uint8_t>&, const std::vector<Param>& p, std::vector<cv::Mat>& o, std::vector<double>&, std::vector<int64_t>&) {
    ensure_outs(o, 1);
    cv::reduceArgMax(i.at(0), o[0], static_cast<int>(get_i64(p, 0, 0)), get_i64(p, 1, 0) != 0);
}), std::vector<ParamSpec>({P("axis", "i64", "0"), P("lastIndex", "i64", "0")}), M(1, false, "", ""));
