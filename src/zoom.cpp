#include "resize/zoom.hpp"
#include "detail.hpp"

#include <opencv2/core/utility.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace izs {

namespace detail {

cv::Mat sampleNearest(const cv::Mat& src, cv::Size dstSize)
{
    const int cn = src.channels();
    cv::Mat dst(dstSize, src.type());

    const double sx = static_cast<double>(src.cols) / dst.cols;
    const double sy = static_cast<double>(src.rows) / dst.rows;

    std::vector<int> xOfs(dst.cols);
    for (int x = 0; x < dst.cols; ++x)
        xOfs[x] = std::min(static_cast<int>((x + 0.5) * sx), src.cols - 1) * cn;

    cv::parallel_for_(cv::Range(0, dst.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const int sy0 = std::min(static_cast<int>((y + 0.5) * sy), src.rows - 1);
            const uchar* s = src.ptr<uchar>(sy0);
            uchar* d = dst.ptr<uchar>(y);
            for (int x = 0; x < dst.cols; ++x, d += cn) {
                const uchar* p = s + xOfs[x];
                for (int c = 0; c < cn; ++c)
                    d[c] = p[c];
            }
        }
    });
    return dst;
}

} // namespace detail

namespace {

// Maps a destination coordinate to the source grid, aligning pixel centers.
inline double toSource(int i, double ratio)
{
    return (i + 0.5) * ratio - 0.5;
}

// Catmull-Rom kernel (a = -0.5).
inline float cubicWeight(float t)
{
    constexpr float a = -0.5f;
    t = std::abs(t);
    if (t <= 1.0f)
        return ((a + 2.0f) * t - (a + 3.0f)) * t * t + 1.0f;
    if (t < 2.0f)
        return ((a * t - 5.0f * a) * t + 8.0f * a) * t - 4.0f * a;
    return 0.0f;
}

// Source indices and weights contributing to one destination coordinate.
template <int K>
struct Taps {
    std::array<int, K> idx;
    std::array<float, K> w;
};

Taps<2> linearTaps(int i, double ratio, int size)
{
    const double pos = std::max(0.0, toSource(i, ratio));
    const int i0 = std::min(static_cast<int>(pos), size - 1);
    const float frac = static_cast<float>(pos - i0);
    return { { i0, std::min(i0 + 1, size - 1) }, { 1.0f - frac, frac } };
}

Taps<4> cubicTaps(int i, double ratio, int size)
{
    const double pos = toSource(i, ratio);
    const int base = static_cast<int>(std::floor(pos));
    const float frac = static_cast<float>(pos - base);

    Taps<4> t{};
    for (int k = 0; k < 4; ++k) {
        t.idx[k] = std::clamp(base - 1 + k, 0, size - 1);
        t.w[k] = cubicWeight(frac - static_cast<float>(k - 1));
    }
    return t;
}

// Horizontal pass: every source row is resampled to the destination width (float buffer).
template <int K, int CN>
void horizontalPass(const cv::Mat& src, const std::vector<Taps<K>>& xTaps, cv::Mat& tmp)
{
    const int cn = CN > 0 ? CN : src.channels();
    cv::parallel_for_(cv::Range(0, src.rows), [&](const cv::Range& rows) {
        for (int y = rows.start; y < rows.end; ++y) {
            const uchar* s = src.ptr<uchar>(y);
            float* d = tmp.ptr<float>(y);
            for (const Taps<K>& t : xTaps) {
                for (int c = 0; c < cn; ++c) {
                    float sum = 0.0f;
                    for (int k = 0; k < K; ++k)
                        sum += t.w[k] * s[t.idx[k] + c];
                    d[c] = sum;
                }
                d += cn;
            }
        }
    });
}

// Separable resampling: horizontal pass into a float buffer, then a vertical pass per output row.
template <int K, typename TapFn>
cv::Mat resampleSeparable(const cv::Mat& src, cv::Size dstSize, TapFn makeTaps)
{
    const int cn = src.channels();
    const double rx = static_cast<double>(src.cols) / dstSize.width;
    const double ry = static_cast<double>(src.rows) / dstSize.height;

    std::vector<Taps<K>> xTaps(dstSize.width);
    for (int x = 0; x < dstSize.width; ++x) {
        xTaps[x] = makeTaps(x, rx, src.cols);
        for (int& i : xTaps[x].idx)
            i *= cn;
    }

    cv::Mat tmp(src.rows, dstSize.width * cn, CV_32F);
    switch (cn) {
    case 1:  horizontalPass<K, 1>(src, xTaps, tmp); break;
    case 3:  horizontalPass<K, 3>(src, xTaps, tmp); break;
    case 4:  horizontalPass<K, 4>(src, xTaps, tmp); break;
    default: horizontalPass<K, 0>(src, xTaps, tmp); break;
    }

    cv::Mat dst(dstSize, src.type());
    const int width = dstSize.width * cn;
    cv::parallel_for_(cv::Range(0, dst.rows), [&](const cv::Range& rows) {
        std::vector<float> acc(width);
        for (int y = rows.start; y < rows.end; ++y) {
            const Taps<K> t = makeTaps(y, ry, src.rows);
            std::fill(acc.begin(), acc.end(), 0.0f);
            for (int k = 0; k < K; ++k) {
                const float* r = tmp.ptr<float>(t.idx[k]);
                const float w = t.w[k];
                for (int i = 0; i < width; ++i)
                    acc[i] += w * r[i];
            }
            uchar* d = dst.ptr<uchar>(y);
            for (int i = 0; i < width; ++i)
                d[i] = cv::saturate_cast<uchar>(acc[i]);
        }
    });
    return dst;
}

} // namespace

cv::Mat zoomNearestNeighbor(const cv::Mat& src, double scale)
{
    detail::validate(src, scale, detail::Range::Zoom, "zoomNearestNeighbor");
    return detail::sampleNearest(src, detail::targetSize(src.size(), scale));
}

cv::Mat zoomBilinear(const cv::Mat& src, double scale)
{
    detail::validate(src, scale, detail::Range::Zoom, "zoomBilinear");
    return resampleSeparable<2>(src, detail::targetSize(src.size(), scale), linearTaps);
}

cv::Mat zoomBicubic(const cv::Mat& src, double scale)
{
    detail::validate(src, scale, detail::Range::Zoom, "zoomBicubic");
    return resampleSeparable<4>(src, detail::targetSize(src.size(), scale), cubicTaps);
}

} // namespace izs