#include "protocol.hpp"

#include <algorithm>
#include <cmath>

namespace bcvor {

Param decode_param(Reader& r) {
    Param p;
    p.kind = r.u8();
    switch (p.kind) {
        case 0: p.f = r.f64(); p.i = static_cast<int64_t>(p.f); break;
        case 1: p.i = r.i64(); p.f = static_cast<double>(p.i); break;
        case 2: p.str = r.str(); break;
        case 3:
        {
            double v0 = r.f64(), v1 = r.f64(), v2 = r.f64(), v3 = r.f64();
            p.s = cv::Scalar(v0, v1, v2, v3);
            p.f = p.s[0];
        }
            break;
        case 4: {
            uint32_t n = r.u32();
            p.iv.reserve(n);
            for (uint32_t k = 0; k < n; ++k) p.iv.push_back(r.i64());
            break;
        }
        case 5: {
            uint32_t n = r.u32();
            p.dv.reserve(n);
            for (uint32_t k = 0; k < n; ++k) p.dv.push_back(r.f64());
            break;
        }
        default:
            throw cv::Exception(-2, "unknown BCV1 param kind", "bcvor", __FILE__, __LINE__);
    }
    return p;
}

std::pair<cv::Mat, uint8_t> decode_mat(Reader& r, FrameKeepAlive& ka) {
    uint8_t kind = r.u8();
    uint32_t ndims_u = r.u32();
    int32_t typ = r.i32();
    if (ndims_u > 32) throw cv::Exception(-201, "unsupported ndims", "bcvor", __FILE__, __LINE__);
    int ndims = static_cast<int>(ndims_u);
    std::vector<int> sizes(ndims);
    std::vector<size_t> steps(ndims);
    for (int i = 0; i < ndims; ++i) sizes[i] = r.i32();
    for (int i = 0; i < ndims; ++i) steps[i] = static_cast<size_t>(r.u64());
    uint64_t data_len_u = r.u64();
    size_t data_len = static_cast<size_t>(data_len_u);
    size_t data_start = r.pos;
    r.need(data_len);
    r.pos += data_len;
    uint8_t roi_parent = r.u8();

    if (kind == 1 || ndims == 0 || typ < 0) {
        return {cv::Mat(), kind};
    }

    const size_t elem = CV_ELEM_SIZE(typ);
    std::vector<size_t> eff(ndims, elem);
    size_t cont = elem;
    for (int i = ndims - 1; i >= 0; --i) {
        eff[i] = steps[i] ? steps[i] : cont;
        if (sizes[i] > 0) cont = eff[i] * static_cast<size_t>(sizes[i]);
    }

    bool nonpos = false;
    for (int i = 0; i < ndims; ++i) if (sizes[i] <= 0) nonpos = true;
    if (nonpos) {
        return {cv::Mat(ndims, sizes.data(), typ), kind};
    }

    // Required byte span for last element end.
    uint64_t span = static_cast<uint64_t>(elem);
    for (int i = 0; i < ndims; ++i) {
        span += static_cast<uint64_t>(sizes[i] - 1) * static_cast<uint64_t>(eff[i]);
    }

    ka.data_bufs.emplace_back();
    std::vector<uint8_t>& dbuf = ka.data_bufs.back();
    size_t alloc_n = std::max(static_cast<size_t>(span), data_len);
    dbuf.resize(alloc_n, 0);
    if (data_len) std::memcpy(dbuf.data(), r.p + data_start, data_len);

    if (roi_parent == 1) {
        // Owning padded parent with identical step[0] stride and a genuine submatrix header.
        std::vector<size_t> psteps = eff;
        std::vector<int> psizes = sizes;
        psteps[0] = eff[0];
        size_t parent_first_dim = static_cast<size_t>(sizes[0]) + 4;
        size_t parent_bytes = parent_first_dim * psteps[0] + 128;
        ka.parent_bufs.emplace_back(parent_bytes, 0xCD);
        std::vector<uint8_t>& pbuf = ka.parent_bufs.back();
        // Parent logical sizes match step geometry where possible; header fields of ROI are set explicitly
        // so roi.step[0] == steps[0], SUBMATRIX_FLAG is set, and datastart != data for any valid step[0].
        ka.parents.emplace_back(ndims, psizes.data(), typ, pbuf.data(), psteps.data());
        cv::Mat& P = ka.parents.back();

        size_t xbyte = (ndims == 2 && psteps[0] >= static_cast<size_t>(sizes[1]) * elem + elem)
                           ? (psteps[0] - static_cast<size_t>(sizes[1]) * elem) / 2 : 0;
        xbyte -= xbyte % elem;
        uint8_t* rptr = P.data + 2 * psteps[0] + xbyte;
        cv::Mat roi(ndims, sizes.data(), typ, rptr, psteps.data()); // external data: never deallocates rptr
        roi.datastart = P.datastart;
        roi.datalimit = P.datastart + parent_bytes;
        roi.dataend = rptr + static_cast<size_t>((sizes[0] - 1) * static_cast<uint64_t>(psteps[0])) + static_cast<size_t>(sizes[1]) * elem;
        roi.flags |= cv::Mat::SUBMATRIX_FLAG;
        for (int rr = 0; rr < sizes[0]; ++rr) {
            size_t row_copy = static_cast<size_t>(sizes[1]) * elem;
            if (static_cast<size_t>(rr) * eff[0] + row_copy > data_len) {
                if (static_cast<size_t>(rr) * eff[0] < data_len) row_copy = data_len - static_cast<size_t>(rr) * eff[0];
                else row_copy = 0;
            }
            if (row_copy) std::memcpy(roi.ptr(rr), dbuf.data() + static_cast<size_t>(rr) * eff[0], row_copy);
        }
        return {roi, kind};
    }

    cv::Mat m(ndims, sizes.data(), typ, dbuf.data(), eff.data());
    m.datastart = m.data;
    m.dataend = m.data + alloc_n;
    m.datalimit = m.dataend;
    return {m, kind};
}

void encode_mat(Writer& w, const cv::Mat& m) {
    int ndims = (m.dims > 0) ? m.dims : 0;
    w.u32(static_cast<uint32_t>(ndims));
    w.i32(m.type());
    bool ok = (ndims >= 1);
    uint64_t total_elems = 1;
    for (int i = 0; i < ndims; ++i) {
        int sz = m.size[i];
        w.i32(sz);
        if (sz <= 0) ok = false;
        else total_elems *= static_cast<uint64_t>(sz);
    }
    for (int i = 0; i < ndims; ++i) w.u64(static_cast<uint64_t>(m.step[i]));
    size_t elem = CV_ELEM_SIZE(m.type());
    uint64_t data_len = ok ? total_elems * static_cast<uint64_t>(elem) : 0;
    w.u64(data_len);
    if (data_len == 0) return;

    if (m.isContinuous()) {
        w.raw(m.ptr(), static_cast<size_t>(data_len));
        return;
    }
    if (ndims == 2) {
        size_t row_bytes = static_cast<size_t>(m.cols) * elem;
        for (int r = 0; r < m.rows; ++r) w.raw(m.ptr(r), row_bytes);
        return;
    }
    // General n-D strided extraction.
    std::vector<int> idx(ndims, 0);
    for (uint64_t k = 0; k < total_elems; ++k) {
        size_t off = 0;
        for (int d = 0; d < ndims; ++d) off += static_cast<size_t>(idx[d]) * m.step[d];
        w.raw(m.data + off, elem);
        for (int d = ndims - 1; d >= 0; --d) {
            if (++idx[d] < m.size[d]) break;
            idx[d] = 0;
        }
    }
}

int64_t get_i64(const std::vector<Param>& params, size_t idx, int64_t def) {
    if (idx >= params.size()) return def;
    const Param& p = params[idx];
    if (p.kind == 1) return p.i;
    if (p.kind == 0) return static_cast<int64_t>(p.f);
    return def;
}

double get_f64(const std::vector<Param>& params, size_t idx, double def) {
    if (idx >= params.size()) return def;
    const Param& p = params[idx];
    if (p.kind == 0) return p.f;
    if (p.kind == 1) return static_cast<double>(p.i);
    if (p.kind == 3) return p.s[0];
    return def;
}

cv::Scalar get_scalar(const std::vector<Param>& params, size_t idx, cv::Scalar def) {
    if (idx >= params.size()) return def;
    const Param& p = params[idx];
    if (p.kind == 3) return p.s;
    if (p.kind == 0) return cv::Scalar(p.f, p.f, p.f, p.f);
    if (p.kind == 1) return cv::Scalar(static_cast<double>(p.i), static_cast<double>(p.i), static_cast<double>(p.i), static_cast<double>(p.i));
    if (p.kind == 5 && !p.dv.empty()) {
        cv::Scalar s = def;
        for (int k = 0; k < 4 && k < static_cast<int>(p.dv.size()); ++k) s[k] = p.dv[k];
        return s;
    }
    return def;
}

std::vector<int64_t> get_i64vec(const std::vector<Param>& params, size_t idx, std::vector<int64_t> def) {
    if (idx >= params.size()) return def;
    const Param& p = params[idx];
    if (p.kind == 4) return p.iv;
    if (p.kind == 1) return {p.i};
    return def;
}

std::vector<double> get_f64vec(const std::vector<Param>& params, size_t idx, std::vector<double> def) {
    if (idx >= params.size()) return def;
    const Param& p = params[idx];
    if (p.kind == 5) return p.dv;
    if (p.kind == 4) { std::vector<double> r; for (int64_t v : p.iv) r.push_back(static_cast<double>(v)); return r; }
    return def;
}

std::string get_str(const std::vector<Param>& params, size_t idx, std::string def) {
    if (idx >= params.size()) return def;
    return params[idx].kind == 2 ? params[idx].str : def;
}

cv::Size get_size(const std::vector<Param>& params, size_t idx, int dw, int dh) {
    auto v = get_i64vec(params, idx);
    if (v.size() >= 2) return cv::Size(static_cast<int>(v[0]), static_cast<int>(v[1]));
    return cv::Size(dw, dh);
}

cv::Point get_point(const std::vector<Param>& params, size_t idx, int dx, int dy) {
    auto v = get_i64vec(params, idx);
    if (v.size() >= 2) return cv::Point(static_cast<int>(v[0]), static_cast<int>(v[1]));
    return cv::Point(dx, dy);
}

cv::TermCriteria get_criteria(const std::vector<Param>& params, size_t idx, cv::TermCriteria def) {
    if (idx >= params.size()) return def;
    if (params[idx].kind == 5 && params[idx].dv.size() >= 3) {
        return cv::TermCriteria(static_cast<int>(params[idx].dv[0]), static_cast<int>(params[idx].dv[1]), params[idx].dv[2]);
    }
    if (params[idx].kind == 4 && params[idx].iv.size() >= 3) {
        return cv::TermCriteria(static_cast<int>(params[idx].iv[0]), static_cast<int>(params[idx].iv[1]), static_cast<double>(params[idx].iv[2]));
    }
    return def;
}

} // namespace bcvor
