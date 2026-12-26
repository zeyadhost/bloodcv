#include <opencv2/core.hpp>
#include <cstdio>
int main() {
    cv::Mat src(0, 5, CV_16SC1);                  // empty Mat (0 rows, 5 cols), data == nullptr
    cv::Mat mask(1, 5, CV_8UC1, cv::Scalar(255)); // non-empty mismatched mask
    std::printf("src.empty()=%d mask.empty()=%d\n", (int)src.empty(), (int)mask.empty());
    std::fflush(stdout);
    double mn = 0, mx = 0;
    cv::Point pmin, pmax;
    cv::minMaxLoc(src, &mn, &mx, &pmin, &pmax, mask); // upstream 4.14.0 SIGSEGV in minMaxIdx_simd_
    std::printf("minMaxLoc=[%g,%g]\n", mn, mx);
    return 0;
}
