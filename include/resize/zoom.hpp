#pragma once

#include <opencv2/core.hpp>

namespace izs {

// All functions accept 8-bit images with any number of channels (gray, BGR, BGRA).
// scale must be > 1.0. Throws std::invalid_argument on bad input.

cv::Mat zoomNearestNeighbor(const cv::Mat& src, double scale);
cv::Mat zoomBilinear(const cv::Mat& src, double scale);
cv::Mat zoomBicubic(const cv::Mat& src, double scale);

} // namespace izs