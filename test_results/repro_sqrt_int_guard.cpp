#include <opencv2/core.hpp>
#include <sys/mman.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>
int main() {
    // Allocate external dst with an unmapped PROT_NONE guard page immediately after N bytes.
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    // dst is 128x128 CV_8U = 16384 bytes = 4 pages.
    size_t data_bytes = 4 * page;
    uint8_t* base = (uint8_t*)mmap(nullptr, data_bytes + page, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    mprotect(base + data_bytes, page, PROT_NONE); // guard page at exact end of dst data
    cv::Mat dst(128, 128, CV_8U, base);           // external dst, tight row step, u = nullptr
    cv::Mat src(128, 128, CV_8U, cv::Scalar(16));
    // Use preallocated dst pointer directly with pow -> _dst.create on preallocated external Mat of same type reuses data!
    std::printf("calling cv::pow(src_8U, 0.5, external dst ending at guard page)...\n");
    std::fflush(stdout);
    cv::pow(src, 0.5, dst);
    std::printf("survived pow (unexpected if store crossed guard page)\n");
    return 0;
}
