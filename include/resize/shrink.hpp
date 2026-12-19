#pragma once

#include <opencv2/core.hpp>

namespace izs {

// All functions accept 8-bit images with any number of channels (gray, BGR, BGRA).
// scale must be in (0, 1). Throws std::invalid_argument on bad input.

cv::Mat shrinkSubsampling(const cv::Mat& src, double scale);
cv::Mat shrinkGaussianSubsampling(const cv::Mat& src, double scale);

} // namespace izs