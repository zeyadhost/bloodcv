#include "registry.hpp"
#include "protocol.hpp"

#include <opencv2/imgproc.hpp>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace bcvor {

std::map<std::string, RegisteredOp>& registry() {
    static std::map<std::string, RegisteredOp> r;
    return r;
}

bool register_op(const std::string& name, OpFn fn, std::vector<ParamSpec> specs, OpMeta meta) {
    registry()[name] = RegisteredOp{std::move(fn), std::move(specs), std::move(meta)};
    return true;
}

cv::Mat contour_mat(const std::vector<cv::Point>& pts) {
    if (pts.empty()) return cv::Mat();
    cv::Mat m(static_cast<int>(pts.size()), 1, CV_32SC2);
    for (size_t i = 0; i < pts.size(); ++i) m.at<cv::Point>(static_cast<int>(i)) = pts[i];
    return m;
}

std::vector<cv::Point> mat_to_contour(const cv::Mat& m) {
    std::vector<cv::Point> out;
    if (m.empty()) return out;
    if (m.type() == CV_32SC2) {
        for (int y = 0; y < m.rows; ++y)
            for (int x = 0; x < m.cols; ++x) out.push_back(m.at<cv::Point>(y, x));
    } else if (m.type() == CV_32S && (m.cols == 2 || m.rows == 2 || m.cols == 1)) {
        if (m.cols == 2) {
            out.resize(m.rows);
            for (int i = 0; i < m.rows; ++i) out[i] = cv::Point(m.at<int>(i, 0), m.at<int>(i, 1));
        } else if (m.cols == 1) {
            out.resize(m.rows);
            for (int i = 0; i < m.rows; ++i) out[i] = cv::Point(m.at<int>(i, 0), 0);
        }
    } else if (m.type() == CV_32FC2) {
        for (int y = 0; y < m.rows; ++y)
            for (int x = 0; x < m.cols; ++x) {
                cv::Point2f p = m.at<cv::Point2f>(y, x);
                out.emplace_back(static_cast<int>(p.x), static_cast<int>(p.y));
            }
    }
    return out;
}

std::vector<std::vector<cv::Point>> mats_to_contours(const std::vector<cv::Mat>& ins, size_t start, size_t end) {
    std::vector<std::vector<cv::Point>> out;
    end = std::min(end, ins.size());
    for (size_t i = start; i < end; ++i) out.push_back(mat_to_contour(ins[i]));
    return out;
}

static std::string jesc(const std::string& s) {
    std::string o = "\"";
    for (char c : s) {
        if (c == '"' || c == '\\') { o += '\\'; o += c; }
        else if (c == '\n') o += "\\n";
        else if (c == '\r') o += "\\r";
        else if (c == '\t') o += "\\t";
        else o += c;
    }
    o += "\"";
    return o;
}

static std::string dump_specs_json() {
    std::ostringstream ss;
    ss << "{\n  \"ops\": {\n";
    bool first = true;
    for (const auto& kv : registry()) {
        if (!first) ss << ",\n";
        first = false;
        const RegisteredOp& ro = kv.second;
        ss << "    " << jesc(kv.first) << ": {\"params\": [";
        for (size_t i = 0; i < ro.specs.size(); ++i) {
            if (i) ss << ", ";
            const auto& p = ro.specs[i];
            ss << "{\"name\": " << jesc(p.name) << ", \"kind\": " << jesc(p.kind)
               << ", \"default\": " << (p.default_json.empty() ? "null" : p.default_json) << "}";
        }
        ss << "], \"out_slots\": " << ro.meta.out_slots
           << ", \"vector_outs\": " << (ro.meta.vector_outs ? "true" : "false")
           << ", \"scalars_out\": " << jesc(ro.meta.scalars_out)
           << ", \"ints_out\": " << jesc(ro.meta.ints_out)
           << ", \"tolerance_mode\": " << jesc(ro.meta.tolerance_mode) << "}";
    }
    ss << "\n  }\n}\n";
    return ss.str();
}

static bool read_exact(FILE* f, uint8_t* dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        size_t r = std::fread(dst + got, 1, n - got, f);
        if (r == 0) return false;
        got += r;
    }
    return true;
}

static void write_all(FILE* f, const uint8_t* src, size_t n) {
    size_t off = 0;
    while (off < n) {
        size_t w = std::fwrite(src + off, 1, n - off, f);
        if (w == 0) throw std::runtime_error("stdout write failed");
        off += w;
    }
}

static std::vector<uint8_t> handle_frame(const std::vector<uint8_t>& body) {
    Reader r(body.data(), body.size());
    uint64_t req_id = 0;
    int32_t status = 0;
    std::string msg;
    std::vector<cv::Mat> outs;
    std::vector<double> scalars_out;
    std::vector<int64_t> ints_out;
    FrameKeepAlive ka; // lives through serialization

    try {
        req_id = r.u64();
        std::string op = r.str();
        uint32_t nparams = r.u32();
        std::vector<Param> params;
        params.reserve(nparams);
        for (uint32_t i = 0; i < nparams; ++i) params.push_back(decode_param(r));

        uint32_t nins = r.u32();
        std::vector<cv::Mat> ins;
        std::vector<uint8_t> kinds;
        ins.reserve(nins);
        kinds.reserve(nins);
        for (uint32_t i = 0; i < nins; ++i) {
            auto pr = decode_mat(r, ka);
            ins.push_back(std::move(pr.first));
            kinds.push_back(pr.second);
        }

        uint32_t npre = r.u32();
        for (uint32_t i = 0; i < npre; ++i) {
            auto pr = decode_mat(r, ka);
            outs.push_back(std::move(pr.first));
        }

        auto it = registry().find(op);
        if (it == registry().end()) {
            status = -212; // StsParseError: unknown op name
            msg = "unknown op: " + op;
        } else {
            it->second.fn(ins, kinds, params, outs, scalars_out, ints_out);
        }
    } catch (const cv::Exception& e) {
        status = e.code;
        msg = e.what();
        outs.clear();
        scalars_out.clear();
        ints_out.clear();
    } catch (const std::exception& e) {
        status = -2;
        msg = e.what();
        outs.clear();
        scalars_out.clear();
        ints_out.clear();
    } catch (...) {
        status = -2;
        msg = "unknown C++ exception";
        outs.clear();
        scalars_out.clear();
        ints_out.clear();
    }

    Writer w;
    w.u32(RESP_MAGIC);
    size_t len_pos = w.b.size();
    w.u32(0); // body_len placeholder
    size_t body_begin = w.b.size();
    w.u64(req_id);
    w.i32(status);
    w.str(status == 0 ? std::string() : msg);
    w.u32(static_cast<uint32_t>(outs.size()));
    for (const auto& m : outs) encode_mat(w, m);
    w.u32(static_cast<uint32_t>(scalars_out.size()));
    for (double d : scalars_out) w.f64(d);
    w.u32(static_cast<uint32_t>(ints_out.size()));
    for (int64_t v : ints_out) w.i64(v);
    uint32_t blen = static_cast<uint32_t>(w.b.size() - body_begin);
    std::memcpy(w.b.data() + len_pos, &blen, 4);
    return w.b;
}

static int selftest() {
    std::vector<uint8_t> frame;
    Writer body;
    body.u64(42);
    std::string op = "core.add";
    body.str(op);
    body.u32(0); // no params
    body.u32(2);
    for (int k = 0; k < 2; ++k) {
        body.u8(0); body.u32(2); body.i32(CV_8UC1);
        body.i32(2); body.i32(3);
        body.u64(3); body.u64(1);
        body.u64(6);
        for (int i = 0; i < 6; ++i) body.u8(static_cast<uint8_t>(k * 10 + i));
        body.u8(0);
    }
    body.u32(0);
    Writer hdr;
    hdr.u32(REQ_MAGIC);
    hdr.u32(static_cast<uint32_t>(body.b.size()));
    frame = hdr.b;
    frame.insert(frame.end(), body.b.begin(), body.b.end());
    auto resp = handle_frame(body.b);
    std::printf("selftest: registry ops=%zu response_bytes=%zu status_bytes_ok=%d\n",
                registry().size(), resp.size(), resp[0] == '1' ? 1 : 0);
    return (registry().size() >= 100 && resp.size() > 40) ? 0 : 1;
}

} // namespace bcvor

int main(int argc, char** argv) {
    std::setvbuf(stdin, nullptr, _IOFBF, 1 << 20);
    std::setvbuf(stdout, nullptr, _IOFBF, 1 << 16);
    if (argc > 1) {
        std::string a = argv[1];
        if (a == "--list-ops") {
            for (const auto& kv : bcvor::registry()) std::printf("%s\n", kv.first.c_str());
            return 0;
        }
        if (a == "--dump-specs") {
            std::fputs(bcvor::dump_specs_json().c_str(), stdout);
            return 0;
        }
        if (a == "--selftest") return bcvor::selftest();
    }
    for (;;) {
        uint8_t hdr[8];
        size_t first = std::fread(hdr, 1, 4, stdin);
        if (first == 0) break;
        if (first < 4 || !bcvor::read_exact(stdin, hdr + 4, 4)) break;
        uint32_t magic, blen;
        std::memcpy(&magic, hdr, 4);
        std::memcpy(&blen, hdr + 4, 4);
        if (magic != bcvor::REQ_MAGIC || blen > (512u << 20)) {
            std::fprintf(stderr, "bcv_oracle: bad frame magic=0x%x blen=%u\n", magic, blen);
            return 2;
        }
        std::vector<uint8_t> body(blen);
        if (blen && !bcvor::read_exact(stdin, body.data(), blen)) break;
        auto resp = bcvor::handle_frame(body);
        bcvor::write_all(stdout, resp.data(), resp.size());
        std::fflush(stdout);
    }
    return 0;
}
