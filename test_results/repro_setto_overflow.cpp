#include <opencv2/core.hpp>
#include <cstdio>
#include <cstring>

int main(int argc, char** argv) {
    int mode = argc > 1 ? std::atoi(argv[1]) : 0;
    if (mode == 0) {
        cv::Mat dst(100, 100, CV_8UC1, cv::Scalar(7)); // cn=1, 10,000 bytes
        cv::Mat mask(0, 5, CV_8UC3);                    // empty, mcn=3
        dst.setTo(cv::Scalar(1), mask);
        std::printf("mode0 survived: sum[0]=%d\n", (int)dst.ptr()[0]);
    } else if (mode == 1) {
        // Exact small case with external-data Mat header (same construction as protocol.cpp decode_mat).
        std::vector<uint8_t> dbuf(64, 0x7b);
        int sizes[2] = {2, 3};
        size_t steps[2] = {12, 2};
        cv::Mat dst(2, sizes, CV_16UC2, dbuf.data(), steps);
        dst.datastart = dst.data;
        dst.datalimit = dst.dataend = dst.data + 24;
        cv::Mat mask(2, sizes /* overwritten below */, CV_8UC3);
        int msizes[2] = {0, 5};
        cv::Mat m2(2, msizes, CV_8UC3);
        dst.setTo(cv::Scalar(1, 2, 3, 4), m2);
        std::printf("mode1 survived: first=%d last_row0=%d\n", (int)dst.ptr()[0], (int)dst.ptr(0)[11]);
    } else if (mode == 2) {
        cv::Mat dst(2, 3, CV_16UC2, cv::Scalar(9, 9));
        int msizes[2] = {0, 5};
        cv::Mat m2(2, msizes, CV_8UC3);
        dst.setTo(cv::Scalar(1, 2, 3, 4), m2);
        std::printf("mode2 survived\n");
    } else if (mode == 3) {
        // cn=3 dst, empty mcn=2 mask: does it write 2*total bytes or 3*total?
        cv::Mat dst(8, 8, CV_8UC3, cv::Scalar(77, 77, 77));
        int msizes[2] = {0, 0};
        cv::Mat m2(2, msizes, CV_8UC2);
        dst.setTo(cv::Scalar(10, 20, 30), m2);
        // Print first 30 pixels' channel values to see how many pixels were set
        int count_set = 0;
        for (int i = 0; i < 8*8; ++i) {
            cv::Vec3b v = dst.at<cv::Vec3b>(i / 8, i % 8);
            if (v[0] == 10 && v[1] == 20 && v[2] == 30) count_set++;
        }
        std::printf("mode3 pixels fully set = %d out of %d (partial written bytes check: first byte at idx32 = %d)\n",
                    count_set, 64, (int)dst.ptr()[32*3]);
    }
    std::fflush(stdout);
    return 0;
}
