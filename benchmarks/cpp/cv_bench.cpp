// Native C++ OpenCV microbenchmark harness (pure C++ OpenCV, never Python).
// Build: g++ -O3 -DNDEBUG -std=c++17 cv_bench.cpp ... -lopencv_imgproc -lopencv_core

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <vector>

extern "C" {
void bcv_alloc_stats_reset(void) __attribute__((weak));
void bcv_alloc_stats_write(void) __attribute__((weak));
}

using MPtr = std::shared_ptr<cv::Mat>;

struct Workload {
    std::string name;
    std::string group; // "core" or "imgproc"
    std::string type_name;
    int type_code = 0;
    int rows = 0, cols = 0;
    std::function<void()> run;
    std::function<uint64_t()> checksum;
};

static uint64_t fnv1a_bytes(const uint8_t* p, size_t n, uint64_t h) {
    for (size_t i = 0; i < n; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

static uint64_t hash_mat(const cv::Mat& m) {
    uint64_t h = 1469598103934665603ULL;
    if (m.empty() || m.dims < 1) return h;
    size_t elem = m.elemSize();
    if (m.dims <= 2) {
        size_t rb = static_cast<size_t>(m.cols) * elem;
        for (int r = 0; r < m.rows; ++r) h = fnv1a_bytes(m.ptr(r), rb, h);
    } else if (m.isContinuous()) {
        h = fnv1a_bytes(m.ptr(), m.total() * elem, h);
    }
    return h;
}

static std::string type_str(int t) {
    int d = CV_MAT_DEPTH(t), cn = CV_MAT_CN(t);
    static const char* dn[] = {"8U", "8S", "16U", "16S", "32S", "32F", "64F", "16F"};
    std::string s = std::string("CV_") + (d >= 0 && d < 8 ? dn[d] : "?");
    if (cn > 1) s += "C" + std::to_string(cn);
    return s;
}

static long read_peak_rss_kb(bool paired) {
    long vmhwm = 0;
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            std::istringstream ss(line.substr(6));
            ss >> vmhwm;
            break;
        }
    }
    // Match std.perf.peak_rss_bytes() on Linux. ru_maxrss can include
    // the Python driver's pre-exec peak, especially for small fixtures.
    if (paired && vmhwm > 0) return vmhwm;
    struct rusage ru {};
    getrusage(RUSAGE_SELF, &ru);
    return std::max(vmhwm, static_cast<long>(ru.ru_maxrss));
}

static double percentile_sorted(const std::vector<double>& s, double q) {
    if (s.empty()) return 0.0;
    double pos = q * static_cast<double>(s.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(pos));
    size_t hi = std::min(s.size() - 1, lo + 1);
    double f = pos - static_cast<double>(lo);
    return s[lo] * (1.0 - f) + s[hi] * f;
}

static void fill_rng(cv::Mat& m, uint32_t seed = 12345) {
    cv::RNG rng(seed);
    double hi = (m.depth() == CV_8U || m.depth() == CV_16U) ? 255.0 : 100.0;
    rng.fill(m, cv::RNG::UNIFORM, 0.0, hi);
}

static MPtr mk(int r, int c, int t, uint32_t seed = 12345) {
    auto m = std::make_shared<cv::Mat>(r, c, t);
    fill_rng(*m, seed);
    return m;
}

static MPtr zeros(int r, int c, int t) {
    return std::make_shared<cv::Mat>(cv::Mat::zeros(r, c, t));
}

struct Opts {
    std::string suite = "all";
    int threads = 1;
    int trials = 5;
    int iters = 20;
    int warmup = 3;
    std::string out = "";
    std::vector<std::string> workloads;
    bool paired = false;
    bool cold = false;
    bool small = false;
    int W = 1920, H = 1080;
};

static Opts parse_args(int argc, char** argv) {
    Opts o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--suite") o.suite = next();
        else if (a == "--threads") o.threads = std::stoi(next());
        else if (a == "--trials") o.trials = std::stoi(next());
        else if (a == "--iters") o.iters = std::stoi(next());
        else if (a == "--warmup") o.warmup = std::stoi(next());
        else if (a == "--out") o.out = next();
        else if (a == "--paired") o.paired = true;
        else if (a == "--cold") o.cold = true;
        else if (a == "--small") { o.small = true; o.W = 512; o.H = 512; }
        else if (a == "--size") {
            std::string s = next();
            size_t x = s.find('x');
            if (x != std::string::npos) { o.W = std::stoi(s.substr(0, x)); o.H = std::stoi(s.substr(x + 1)); }
            else { o.W = std::stoi(s); o.H = o.W; }
        } else if (a == "--workload") {
            std::string v = next();
            size_t start = 0;
            for (;;) {
                size_t c = v.find(',', start);
                o.workloads.push_back(v.substr(start, c == std::string::npos ? std::string::npos : c - start));
                if (c == std::string::npos) break;
                start = c + 1;
            }
        }
    }
    if (o.small && o.W == 1920 && o.H == 1080) { o.W = 512; o.H = 512; }
    return o;
}

static std::vector<Workload> build_workloads(int W, int H, std::vector<uint64_t>* input_hashes) {
    std::vector<Workload> ws;
    auto add = [&](const std::string& name, const std::string& group, int typ, int r, int c,
                   std::function<void()> fn, std::function<uint64_t()> ck) {
        Workload w;
        w.name = name; w.group = group; w.type_code = typ; w.type_name = type_str(typ);
        w.rows = r; w.cols = c; w.run = std::move(fn); w.checksum = std::move(ck);
        ws.push_back(std::move(w));
    };

    MPtr a8 = mk(H, W, CV_8U, 11), b8 = mk(H, W, CV_8U, 12);
    MPtr a3 = mk(H, W, CV_8UC3, 13), b3 = mk(H, W, CV_8UC3, 14);
    MPtr a32 = mk(H, W, CV_32F, 15), b32 = mk(H, W, CV_32F, 16);
    MPtr d8 = zeros(H, W, CV_8U), d3 = zeros(H, W, CV_8UC3), d32 = zeros(H, W, CV_32F);
    add("add_8u", "core", CV_8U, H, W, [a8, b8, d8] { cv::add(*a8, *b8, *d8); }, [d8] { return hash_mat(*d8); });
    add("add_8uc3", "core", CV_8UC3, H, W, [a3, b3, d3] { cv::add(*a3, *b3, *d3); }, [d3] { return hash_mat(*d3); });
    add("add_32f", "core", CV_32F, H, W, [a32, b32, d32] { cv::add(*a32, *b32, *d32); }, [d32] { return hash_mat(*d32); });
    add("sub_8u", "core", CV_8U, H, W, [a8, b8, d8] { cv::subtract(*a8, *b8, *d8); }, [d8] { return hash_mat(*d8); });
    add("mul_8u", "core", CV_8U, H, W, [a8, b8, d8] { cv::multiply(*a8, *b8, *d8); }, [d8] { return hash_mat(*d8); });
    add("mul_32f", "core", CV_32F, H, W, [a32, b32, d32] { cv::multiply(*a32, *b32, *d32); }, [d32] { return hash_mat(*d32); });
    add("addWeighted_8uc3", "core", CV_8UC3, H, W, [a3, b3, d3] { cv::addWeighted(*a3, 0.6, *b3, 0.4, 3.0, *d3); }, [d3] { return hash_mat(*d3); });
    MPtr d8to32 = zeros(H, W, CV_32F), d32to8 = zeros(H, W, CV_8U);
    add("convertTo_8u_to_32f", "core", CV_8U, H, W, [a8, d8to32] { a8->convertTo(*d8to32, CV_32F); }, [d8to32] { return hash_mat(*d8to32); });
    add("convertTo_32f_to_8u", "core", CV_32F, H, W, [a32, d32to8] { a32->convertTo(*d32to8, CV_8U, 0.5); }, [d32to8] { return hash_mat(*d32to8); });

    MPtr dt32 = zeros(W, H, CV_32F);
    MPtr dt8 = zeros(W, H, CV_8U);
    add("transpose_8u", "core", CV_8U, H, W, [a8, dt8] { cv::transpose(*a8, *dt8); }, [dt8] { return hash_mat(*dt8); });
    add("transpose_32f", "core", CV_32F, H, W, [a32, dt32] { cv::transpose(*a32, *dt32); }, [dt32] { return hash_mat(*dt32); });
    add("flip_h_8uc3", "core", CV_8UC3, H, W, [a3, d3] { cv::flip(*a3, *d3, 1); }, [d3] { return hash_mat(*d3); });
    add("flip_v_8uc3", "core", CV_8UC3, H, W, [a3, d3] { cv::flip(*a3, *d3, 0); }, [d3] { return hash_mat(*d3); });

    add("threshold_otsu", "imgproc", CV_8U, H, W, [a8, d8] {
        cv::threshold(*a8, *d8, 0, 255, cv::THRESH_BINARY | cv::THRESH_OTSU);
    }, [d8] { return hash_mat(*d8); });
    add("threshold_8u", "imgproc", CV_8U, H, W, [a8, d8] { cv::threshold(*a8, *d8, 127, 255, cv::THRESH_BINARY); }, [d8] { return hash_mat(*d8); });

    add("equalizeHist_8u", "imgproc", CV_8U, H, W, [a8, d8] { cv::equalizeHist(*a8, *d8); }, [d8] { return hash_mat(*d8); });
    MPtr hist = zeros(256, 1, CV_32F);
    add("calcHist_8u", "imgproc", CV_8U, H, W, [a8, hist] {
        int chans = 0, hsize = 256;
        float range[] = {0, 256};
        const float* ranges[] = {range};
        cv::calcHist(a8.get(), 1, &chans, cv::noArray(), *hist, 1, &hsize, ranges, true, false);
    }, [hist] { return hash_mat(*hist); });

    // Paired runs allocate exactly the same matrix fixtures on both sides.
    // In particular, do not construct unrelated GEMM, DFT and resize buffers.
    if (input_hashes) {
        for (const auto& src : {a8, b8, a3, b3, a32, b32}) input_hashes->push_back(hash_mat(*src));
        return ws;
    }

    MPtr mask = zeros(H, W, CV_8U), mask3 = zeros(H, W, CV_8UC1);
    for (int y = 0; y < H; ++y) {
        uint8_t* p = mask->ptr<uint8_t>(y);
        for (int x = 0; x < W; ++x) p[x] = ((x + y) % 3 == 0) ? 255 : 0;
    }

    for (int n : {256, 512, 1024}) {
        MPtr ga = mk(n, n, CV_32F, 100 + n), gb = mk(n, n, CV_32F, 200 + n), gd = zeros(n, n, CV_32F);
        add("gemm_32f_" + std::to_string(n), "core", CV_32F, n, n,
            [ga, gb, gd] { cv::gemm(*ga, *gb, 1.0, cv::noArray(), 0.0, *gd); }, [gd] { return hash_mat(*gd); });
    }
    {
        MPtr ga = mk(512, 512, CV_64F, 301), gb = mk(512, 512, CV_64F, 302), gd = zeros(512, 512, CV_64F);
        add("gemm_64f_512", "core", CV_64F, 512, 512,
            [ga, gb, gd] { cv::gemm(*ga, *gb, 1.0, cv::noArray(), 0.0, *gd); }, [gd] { return hash_mat(*gd); });
    }
    auto ch = std::make_shared<std::vector<cv::Mat>>(3);
    for (int k = 0; k < 3; ++k) (*ch)[k].create(H, W, CV_8U);
    add("split_8uc3", "core", CV_8UC3, H, W, [a3, ch] { cv::split(*a3, *ch); }, [ch] {
        uint64_t h = 1469598103934665603ULL;
        for (auto& m : *ch) h ^= hash_mat(m);
        return h;
    });
    auto m3 = std::make_shared<std::vector<cv::Mat>>(std::vector<cv::Mat>{*a8, *b8, *mask});
    add("merge_3_8u", "core", CV_8U, H, W, [m3, d3] { cv::merge(*m3, *d3); }, [d3] { return hash_mat(*d3); });
    MPtr lut = std::make_shared<cv::Mat>(1, 256, CV_8UC3);
    fill_rng(*lut, 99);
    add("LUT_8uc3", "core", CV_8UC3, H, W, [a3, lut, d3] { cv::LUT(*a3, *lut, *d3); }, [d3] { return hash_mat(*d3); });
    MPtr scalar = zeros(1, 4, CV_64F);
    double mn = 0, mx = 0; cv::Point pmin, pmax; (void)mn; (void)mx; (void)pmin; (void)pmax;
    auto minv = std::make_shared<double>(0), maxv = std::make_shared<double>(0);
    auto ptmin = std::make_shared<cv::Point>(), ptmax = std::make_shared<cv::Point>();
    add("minMaxLoc_8u", "core", CV_8U, H, W,
        [a8, minv, maxv, ptmin, ptmax] { cv::minMaxLoc(*a8, minv.get(), maxv.get(), ptmin.get(), ptmax.get()); },
        [scalar, minv, maxv, ptmin, ptmax] {
            double v[4] = {*minv, *maxv, static_cast<double>(ptmin->x), static_cast<double>(ptmax->x)};
            std::memcpy(scalar->ptr<double>(), v, 32);
            return hash_mat(*scalar);
        });
    add("minMaxLoc_32f", "core", CV_32F, H, W,
        [a32, minv, maxv, ptmin, ptmax] { cv::minMaxLoc(*a32, minv.get(), maxv.get(), ptmin.get(), ptmax.get()); },
        [scalar, minv, maxv, ptmin, ptmax] {
            double v[4] = {*minv, *maxv, static_cast<double>(ptmin->y), static_cast<double>(ptmax->y)};
            std::memcpy(scalar->ptr<double>(), v, 32);
            return hash_mat(*scalar);
        });
    add("mean_8uc3", "core", CV_8UC3, H, W,
        [a3, scalar] {
            cv::Scalar s = cv::mean(*a3);
            double v[4] = {s[0], s[1], s[2], s[3]};
            std::memcpy(scalar->ptr<double>(), v, 32);
        }, [scalar] { return hash_mat(*scalar); });
    add("norm_l2_32f", "core", CV_32F, H, W,
        [a32, scalar] { scalar->at<double>(0) = cv::norm(*a32, cv::NORM_L2); }, [scalar] { return hash_mat(*scalar); });
    add("norm_l1_8u", "core", CV_8U, H, W,
        [a8, scalar] { scalar->at<double>(0) = cv::norm(*a8, cv::NORM_L1); }, [scalar] { return hash_mat(*scalar); });
    add("countNonZero_8u", "core", CV_8U, H, W,
        [a8, scalar] { scalar->at<double>(0) = static_cast<double>(cv::countNonZero(*a8)); }, [scalar] { return hash_mat(*scalar); });
    add("sum_32f", "core", CV_32F, H, W,
        [a32, scalar] { cv::Scalar s = cv::sum(*a32); double v[4] = {s[0], s[1], s[2], s[3]}; std::memcpy(scalar->ptr<double>(), v, 32); },
        [scalar] { return hash_mat(*scalar); });
    add("sum_8uc3", "core", CV_8UC3, H, W,
        [a3, scalar] { cv::Scalar s = cv::sum(*a3); double v[4] = {s[0], s[1], s[2], s[3]}; std::memcpy(scalar->ptr<double>(), v, 32); },
        [scalar] { return hash_mat(*scalar); });
    MPtr redst = zeros(1, W, CV_32F);
    add("reduce_sum_32f", "core", CV_32F, H, W, [a32, redst] { cv::reduce(*a32, *redst, 0, cv::REDUCE_SUM, CV_32F); }, [redst] { return hash_mat(*redst); });
    MPtr dftsrc = mk(512, 512, CV_32F, 777), dftdst = zeros(512, 512, CV_32FC2);
    add("dft_32f_512", "core", CV_32F, 512, 512, [dftsrc, dftdst] { cv::dft(*dftsrc, *dftdst, cv::DFT_COMPLEX_OUTPUT); }, [dftdst] { return hash_mat(*dftdst); });
    add("setTo_mask_8u", "core", CV_8U, H, W, [a8, mask, d8] { a8->copyTo(*d8); d8->setTo(77, *mask); }, [d8] { return hash_mat(*d8); });
    add("copyTo_mask_8uc3", "core", CV_8UC3, H, W, [a3, mask, d3] { a3->copyTo(*d3, *mask); }, [d3] { return hash_mat(*d3); });

    // --- Imgproc workloads ---
    MPtr gray = zeros(H, W, CV_8U), gray2 = zeros(H, W, CV_8U), hsv = zeros(H, W, CV_8UC3), bgr = zeros(H, W, CV_8UC3);
    add("cvtColor_bgr2gray", "imgproc", CV_8UC3, H, W, [a3, gray] { cv::cvtColor(*a3, *gray, cv::COLOR_BGR2GRAY); }, [gray] { return hash_mat(*gray); });
    add("cvtColor_rgb2gray", "imgproc", CV_8UC3, H, W, [a3, gray] { cv::cvtColor(*a3, *gray, cv::COLOR_RGB2GRAY); }, [gray] { return hash_mat(*gray); });
    add("cvtColor_bgr2hsv", "imgproc", CV_8UC3, H, W, [a3, hsv] { cv::cvtColor(*a3, *hsv, cv::COLOR_BGR2HSV); }, [hsv] { return hash_mat(*hsv); });
    add("cvtColor_gray2bgr", "imgproc", CV_8U, H, W, [a8, bgr] { cv::cvtColor(*a8, *bgr, cv::COLOR_GRAY2BGR); }, [bgr] { return hash_mat(*bgr); });
    for (int k : {3, 5, 9}) {
        std::string nm = "GaussianBlur_" + std::to_string(k) + "x" + std::to_string(k) + "_8uc3";
        add(nm, "imgproc", CV_8UC3, H, W, [a3, d3, k] { cv::GaussianBlur(*a3, *d3, cv::Size(k, k), 0, 0); }, [d3] { return hash_mat(*d3); });
    }
    MPtr d3_32 = zeros(H, W, CV_32FC3), a3_32 = mk(H, W, CV_32FC3, 21);
    add("GaussianBlur_5x5_32f", "imgproc", CV_32FC3, H, W, [a3_32, d3_32] { cv::GaussianBlur(*a3_32, *d3_32, cv::Size(5, 5), 0, 0); }, [d3_32] { return hash_mat(*d3_32); });
    add("blur_5x5_8uc3", "imgproc", CV_8UC3, H, W, [a3, d3] { cv::blur(*a3, *d3, cv::Size(5, 5)); }, [d3] { return hash_mat(*d3); });
    add("boxFilter_5x5", "imgproc", CV_8UC3, H, W, [a3, d3] { cv::boxFilter(*a3, *d3, -1, cv::Size(5, 5)); }, [d3] { return hash_mat(*d3); });
    MPtr d16 = zeros(H, W, CV_16S), d32s = zeros(H, W, CV_32F);
    add("Sobel_3x3_8u_16s", "imgproc", CV_8U, H, W, [a8, d16] { cv::Sobel(*a8, *d16, CV_16S, 1, 0, 3); }, [d16] { return hash_mat(*d16); });
    add("Sobel_3x3_32f", "imgproc", CV_32F, H, W, [a32, d32] { cv::Sobel(*a32, *d32, CV_32F, 1, 0, 3); }, [d32] { return hash_mat(*d32); });
    add("Scharr_8u_16s", "imgproc", CV_8U, H, W, [a8, d16] { cv::Scharr(*a8, *d16, CV_16S, 1, 0); }, [d16] { return hash_mat(*d16); });
    add("Laplacian_3x3_8u", "imgproc", CV_8U, H, W, [a8, d8] { cv::Laplacian(*a8, *d8, -1, 3); }, [d8] { return hash_mat(*d8); });
    MPtr kern3 = std::make_shared<cv::Mat>(3, 3, CV_32F, cv::Scalar(0));
    kern3->at<float>(1, 1) = 5.0f; kern3->at<float>(0, 1) = -1.0f; kern3->at<float>(2, 1) = -1.0f;
    kern3->at<float>(1, 0) = -1.0f; kern3->at<float>(1, 2) = -1.0f;
    add("filter2D_3x3_32f", "imgproc", CV_32F, H, W, [a32, kern3, d32] { cv::filter2D(*a32, *d32, CV_32F, *kern3); }, [d32] { return hash_mat(*d32); });
    add("medianBlur_3_8u", "imgproc", CV_8U, H, W, [a8, d8] { cv::medianBlur(*a8, *d8, 3); }, [d8] { return hash_mat(*d8); });
    add("medianBlur_5_8u", "imgproc", CV_8U, H, W, [a8, d8] { cv::medianBlur(*a8, *d8, 5); }, [d8] { return hash_mat(*d8); });
    add("bilateralFilter_8uc3", "imgproc", CV_8UC3, H, W, [a3, d3] { cv::bilateralFilter(*a3, *d3, 5, 40, 40); }, [d3] { return hash_mat(*d3); });
    MPtr el3 = std::make_shared<cv::Mat>(cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3)));
    MPtr el5 = std::make_shared<cv::Mat>(cv::getStructuringElement(cv::MORPH_RECT, cv::Size(5, 5)));
    add("erode_3x3_8uc3", "imgproc", CV_8UC3, H, W, [a3, el3, d3] { cv::erode(*a3, *d3, *el3); }, [d3] { return hash_mat(*d3); });
    add("dilate_3x3_8uc3", "imgproc", CV_8UC3, H, W, [a3, el3, d3] { cv::dilate(*a3, *d3, *el3); }, [d3] { return hash_mat(*d3); });
    add("morphOpen_5x5", "imgproc", CV_8UC3, H, W, [a3, el5, d3] { cv::morphologyEx(*a3, *d3, cv::MORPH_OPEN, *el5); }, [d3] { return hash_mat(*d3); });
    auto add_resize = [&](const std::string& nm, int dw, int dh, int interp) {
        MPtr dr = zeros(dh, dw, CV_8UC3);
        add(nm, "imgproc", CV_8UC3, H, W, [a3, dr, dw, dh, interp] { cv::resize(*a3, *dr, cv::Size(dw, dh), 0, 0, interp); }, [dr] { return hash_mat(*dr); });
    };
    add_resize("resize_half_linear", W / 2, H / 2, cv::INTER_LINEAR);
    add_resize("resize_half_area", W / 2, H / 2, cv::INTER_AREA);
    add_resize("resize_2x_linear", 2 * W, 2 * H, cv::INTER_LINEAR);
    add_resize("resize_1p7x_cubic", static_cast<int>(std::lround(W * 1.7)), static_cast<int>(std::lround(H * 1.7)), cv::INTER_CUBIC);
    add_resize("resize_lanczos4", W / 2, H / 2, cv::INTER_LANCZOS4);

    MPtr Maff = std::make_shared<cv::Mat>(cv::getRotationMatrix2D(cv::Point2f(W * 0.5f, H * 0.5f), 12.0, 1.02));
    add("warpAffine_linear_8uc3", "imgproc", CV_8UC3, H, W, [a3, Maff, d3, W, H] { cv::warpAffine(*a3, *d3, *Maff, cv::Size(W, H), cv::INTER_LINEAR); }, [d3] { return hash_mat(*d3); });
    MPtr mapx = zeros(H, W, CV_32F), mapy = zeros(H, W, CV_32F);
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            mapx->at<float>(y, x) = static_cast<float>(x) + 0.25f;
            mapy->at<float>(y, x) = static_cast<float>(y) - 0.5f;
        }
    }
    add("remap_linear_8uc3", "imgproc", CV_8UC3, H, W, [a3, mapx, mapy, d3] { cv::remap(*a3, *d3, *mapx, *mapy, cv::INTER_LINEAR); }, [d3] { return hash_mat(*d3); });
    add("Canny_8u", "imgproc", CV_8U, H, W, [a8, d8] { cv::Canny(*a8, *d8, 60, 160, 3, false); }, [d8] { return hash_mat(*d8); });
    MPtr templ = std::make_shared<cv::Mat>(a3->rowRange(40, 104).colRange(40, 104).clone());
    MPtr mt_dst = zeros(H - 64 + 1, W - 64 + 1, CV_32F);
    add("matchTemplate_ccoeff", "imgproc", CV_8UC3, H, W, [a3, templ, mt_dst] { cv::matchTemplate(*a3, *templ, *mt_dst, cv::TM_CCOEFF); }, [mt_dst] { return hash_mat(*mt_dst); });
    MPtr integ = zeros(H + 1, W + 1, CV_32S);
    add("integral_8u", "imgproc", CV_8U, H, W, [a8, integ] { cv::integral(*a8, *integ, CV_32S); }, [integ] { return hash_mat(*integ); });
    (void)gray2; (void)mask3; (void)scalar;
    return ws;
}

static std::string json_num(double v) {
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(6) << v;
    return ss.str();
}

int main(int argc, char** argv) {
    Opts o = parse_args(argc, argv);
    if (o.cold) {
        cv::Mat m = cv::Mat::zeros(1920, 1080, CV_8UC3);
        volatile unsigned char sink = m.at<unsigned char>(0, 0);
        (void)sink;
        return 0;
    }

    cv::setNumThreads(o.threads);
    std::vector<uint64_t> inputs;
    std::vector<Workload> ws = build_workloads(o.W, o.H, o.paired ? &inputs : nullptr);

    std::vector<Workload*> sel;
    for (auto& w : ws) {
        if (o.suite != "all" && w.group != o.suite) continue;
        if (!o.workloads.empty()) {
            bool hit = false;
            for (const auto& q : o.workloads) if (q == w.name) hit = true;
            if (!hit) continue;
        }
        sel.push_back(&w);
    }
    if (sel.empty()) {
        std::cerr << "No workloads matched selection\n";
        return 2;
    }

    const long initial_peak = o.paired ? 0 : read_peak_rss_kb(false);
    std::vector<std::string> records;
    records.reserve(sel.size());

    // Paired allocation profiles cover each complete process, including setup.
    if (!o.paired && bcv_alloc_stats_reset) bcv_alloc_stats_reset();

    for (Workload* wp : sel) {
        Workload& w = *wp;
        for (int i = 0; i < o.warmup; ++i) w.run();

        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<size_t>(std::max(1, o.trials * o.iters)));
        bool stable = true;
        uint64_t first_ck = 0;
        for (int t = 0; t < o.trials; ++t) {
            for (int k = 0; k < o.iters; ++k) {
                auto t0 = std::chrono::steady_clock::now();
                w.run();
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                samples_ms.push_back(ms);
            }
            uint64_t ck = w.checksum();
            if (!o.paired) ck &= 0x7FFFFFFFFFFFFFFFULL;
            if (t == 0) first_ck = ck;
            else if (ck != first_ck) stable = false;
        }

        std::vector<double> sorted = samples_ms;
        std::sort(sorted.begin(), sorted.end());
        double n = static_cast<double>(samples_ms.size());
        double mean = std::accumulate(samples_ms.begin(), samples_ms.end(), 0.0) / n;
        double var = 0.0;
        for (double x : samples_ms) var += (x - mean) * (x - mean);
        double sd = std::sqrt(var / n);
        double med = percentile_sorted(sorted, 0.50);
        double p95 = percentile_sorted(sorted, 0.95);
        double p99 = percentile_sorted(sorted, 0.99);
        double minv = sorted.empty() ? 0.0 : sorted.front();
        double mpix = (static_cast<double>(w.rows) * static_cast<double>(w.cols)) / 1e6;
        double thr_mpix = med > 0 ? mpix / (med / 1000.0) : 0.0;
        double thr_ops = med > 0 ? 1000.0 / med : 0.0;

        std::ostringstream ss;
        ss << std::fixed << std::setprecision(6);
        ss << "{\"impl\":\"opencv_cpp\",\"version\":\"" << cv::getVersionString() << "\","
           << "\"op\":\"" << w.name << "\",\"rows\":" << w.rows << ",\"cols\":" << w.cols
           << ",\"type_name\":\"" << w.type_name << "\",\"type_code\":" << w.type_code
           << ",\"threads\":" << o.threads << ",\"warmup\":" << o.warmup
           << ",\"iters_per_trial\":" << o.iters << ",\"trials\":" << o.trials
           << ",\"mean_ms\":" << mean << ",\"median_ms\":" << med
           << ",\"p95_ms\":" << p95 << ",\"p99_ms\":" << p99 << ",\"min_ms\":" << minv
           << ",\"stddev_ms\":" << sd
           << ",\"throughput_mpix_s\":" << thr_mpix << ",\"throughput_ops_s\":" << thr_ops
           << ",\"checksum\":" << std::to_string(first_ck)
           << ",\"checksum_stable\":" << (stable ? "true" : "false")
           << ",\"peak_rss_kb\":" << (o.paired ? read_peak_rss_kb(true) : initial_peak);
        if (o.paired) {
            ss << ",\"input_checksums\":[";
            for (size_t i = 0; i < inputs.size(); ++i) ss << (i ? "," : "") << inputs[i];
            ss << "],\"samples_ns\":[";
            for (size_t i = 0; i < samples_ms.size(); ++i)
                ss << (i ? "," : "") << std::llround(samples_ms[i] * 1e6);
            ss << "]";
        }
        ss << "}";
        records.push_back(ss.str());
    }

    if (!o.paired && bcv_alloc_stats_write) bcv_alloc_stats_write();

    std::ostringstream out;
    out << "[\n";
    for (size_t i = 0; i < records.size(); ++i) {
        out << "  " << records[i] << (i + 1 < records.size() ? ",\n" : "\n");
    }
    out << "]\n";

    if (o.out.empty() || o.out == "-") std::cout << out.str();
    else {
        std::ofstream f(o.out);
        if (!f) { std::cerr << "cannot write " << o.out << "\n"; return 3; }
        f << out.str();
    }
    return 0;
}
