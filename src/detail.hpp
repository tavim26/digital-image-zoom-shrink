#pragma once

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

namespace izs::detail {

enum class Range { Zoom, Shrink };

inline void validate(const cv::Mat& src, double scale, Range range, const char* fn)
{
    const std::string name(fn);
    if (src.empty())
        throw std::invalid_argument(name + ": source image is empty");
    if (src.depth() != CV_8U)
        throw std::invalid_argument(name + ": only 8-bit images are supported");
    if (!std::isfinite(scale))
        throw std::invalid_argument(name + ": scale must be a finite number");
    if (range == Range::Zoom && scale <= 1.0)
        throw std::invalid_argument(name + ": zoom scale must be > 1.0");
    if (range == Range::Shrink && (scale <= 0.0 || scale >= 1.0))
        throw std::invalid_argument(name + ": shrink scale must be in (0, 1)");
}

inline cv::Size targetSize(cv::Size src, double scale)
{
    const double w = std::round(src.width * scale);
    const double h = std::round(src.height * scale);
    if (w > 32767.0 || h > 32767.0)
        throw std::invalid_argument("target image is too large");
    return { std::max(1, static_cast<int>(w)), std::max(1, static_cast<int>(h)) };
}

// Picks, for every destination pixel, the source pixel whose area contains its center.
// Shared by nearest-neighbor zoom and plain subsampling.
cv::Mat sampleNearest(const cv::Mat& src, cv::Size dstSize);

} // namespace izs::detail