#include <opencv2/core.hpp>
#include <climits>
#include <cstdio>
int main() {
    cv::Mat src(4, 4, CV_32S, cv::Scalar(INT_MIN)), dst;
    cv::pow(src, -1.0, dst);
    std::printf("survived: %d\n", dst.at<int>(0,0));
    return 0;
}
