#include <opencv2/core.hpp>
#include <cstdio>
int main() {
    cv::Mat src(0, 5, CV_8UC1);              // empty Mat with size (0, 5), data == nullptr
    cv::Mat mask(1, 5, CV_8UC1, cv::Scalar(255)); // non-empty mismatched mask
    std::printf("src.empty()=%d mask.empty()=%d\n", (int)src.empty(), (int)mask.empty());
    std::fflush(stdout);
    cv::Scalar m = cv::mean(src, mask);       // upstream OpenCV 4.14.0 segfaults in sum16u
    std::printf("mean=%g\n", m[0]);
    return 0;
}
