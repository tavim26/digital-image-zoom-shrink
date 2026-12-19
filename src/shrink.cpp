#include "resize/shrink.hpp"
#include "detail.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>

namespace izs {

cv::Mat shrinkSubsampling(const cv::Mat& src, double scale)
{
    detail::validate(src, scale, detail::Range::Shrink, "shrinkSubsampling");
    return detail::sampleNearest(src, detail::targetSize(src.size(), scale));
}

cv::Mat shrinkGaussianSubsampling(const cv::Mat& src, double scale)
{
    detail::validate(src, scale, detail::Range::Shrink, "shrinkGaussianSubsampling");

    // Anti-aliasing filter: sigma grows with the reduction factor (same rule as scikit-image).
    const double sigma = std::max(0.5, (1.0 / scale - 1.0) / 2.0);
    const int ksize = 2 * static_cast<int>(std::ceil(3.0 * sigma)) + 1;

    cv::Mat blurred;
    cv::GaussianBlur(src, blurred, cv::Size(ksize, ksize), sigma, sigma, cv::BORDER_REFLECT_101);

    return detail::sampleNearest(blurred, detail::targetSize(src.size(), scale));
}

} // namespace izs