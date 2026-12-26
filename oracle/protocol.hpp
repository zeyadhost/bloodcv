#pragma once

#include <opencv2/core.hpp>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace bcvor {

constexpr uint32_t REQ_MAGIC = 0x42435631u;
constexpr uint32_t RESP_MAGIC = 0x52435631u;

struct Param {
    uint8_t kind = 0;
    double f = 0.0;
    int64_t i = 0;
    cv::Scalar s = cv::Scalar();
    std::string str;
    std::vector<int64_t> iv;
    std::vector<double> dv;
};

struct ParamSpec {
    std::string name;
    std::string kind;         // f64 | i64 | str | scalar | i64vec | f64vec
    std::string default_json; // valid JSON literal
};

struct OpMeta {
    int out_slots = 1;
    bool vector_outs = false;
    std::string scalars_out;
    std::string ints_out;
    std::string tolerance_mode = "exact"; // exact | float
};

struct OpEntry {
    std::string name;
    std::vector<ParamSpec> specs;
    OpMeta meta;
    // function is stored in registry.hpp via OpFn
};

class Reader {
public:
    const uint8_t* p;
    size_t n;
    size_t pos = 0;
    Reader(const uint8_t* data, size_t len) : p(data), n(len) {}
    void need(size_t k) const {
        if (k > n - pos) throw cv::Exception(-2, "truncated BCV1 frame body", "bcvor", __FILE__, __LINE__);
    }
    uint8_t u8() { need(1); return p[pos++]; }
    uint32_t u32() { need(4); uint32_t v; std::memcpy(&v, p + pos, 4); pos += 4; return v; }
    uint64_t u64() { need(8); uint64_t v; std::memcpy(&v, p + pos, 8); pos += 8; return v; }
    int32_t i32() { return static_cast<int32_t>(u32()); }
    int64_t i64() { return static_cast<int64_t>(u64()); }
    double f64() { uint64_t b = u64(); double d; std::memcpy(&d, &b, 8); return d; }
    void bytes(uint8_t* dst, size_t k) { need(k); if (k) std::memcpy(dst, p + pos, k); pos += k; }
    std::string str() { uint32_t l = u32(); need(l); std::string s(reinterpret_cast<const char*>(p + pos), l); pos += l; return s; }
};

class Writer {
public:
    std::vector<uint8_t> b;
    void u8(uint8_t v) { b.push_back(v); }
    void u32(uint32_t v) { const uint8_t* q = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), q, q + 4); }
    void u64(uint64_t v) { const uint8_t* q = reinterpret_cast<const uint8_t*>(&v); b.insert(b.end(), q, q + 8); }
    void i32(int32_t v) { u32(static_cast<uint32_t>(v)); }
    void i64(int64_t v) { u64(static_cast<uint64_t>(v)); }
    void f64(double v) { uint64_t u; std::memcpy(&u, &v, 8); u64(u); }
    void raw(const void* src, size_t k) { const uint8_t* q = static_cast<const uint8_t*>(src); b.insert(b.end(), q, q + k); }
    void str(const std::string& s) { u32(static_cast<uint32_t>(s.size())); raw(s.data(), s.size()); }
};

// Keeps all external buffers / parent allocations alive for the whole frame.
struct FrameKeepAlive {
    std::vector<std::vector<uint8_t>> data_bufs;
    std::vector<std::vector<uint8_t>> parent_bufs;
    std::vector<cv::Mat> parents;
};

std::pair<cv::Mat, uint8_t> decode_mat(Reader& r, FrameKeepAlive& ka);
void encode_mat(Writer& w, const cv::Mat& m);
Param decode_param(Reader& r);
Param read_param(const std::vector<Param>& params, size_t idx, uint8_t expected_kind);

int64_t get_i64(const std::vector<Param>& params, size_t idx, int64_t def);
double get_f64(const std::vector<Param>& params, size_t idx, double def);
cv::Scalar get_scalar(const std::vector<Param>& params, size_t idx, cv::Scalar def = cv::Scalar());
std::vector<int64_t> get_i64vec(const std::vector<Param>& params, size_t idx, std::vector<int64_t> def = {});
std::vector<double> get_f64vec(const std::vector<Param>& params, size_t idx, std::vector<double> def = {});
std::string get_str(const std::vector<Param>& params, size_t idx, std::string def = "");
cv::Size get_size(const std::vector<Param>& params, size_t idx, int dw = 0, int dh = 0);
cv::Point get_point(const std::vector<Param>& params, size_t idx, int dx = -1, int dy = -1);
cv::TermCriteria get_criteria(const std::vector<Param>& params, size_t idx, cv::TermCriteria def = cv::TermCriteria());

} // namespace bcvor
