#pragma once

#include <opencv2/core.hpp>

#include <string_view>
#include <vector>

namespace izs {

enum class Kind { Zoom, Shrink };

using ResizeFn = cv::Mat (*)(const cv::Mat&, double);

struct Method {
    std::string_view id;
    std::string_view label;
    Kind kind;
    ResizeFn fn;
};

const std::vector<Method>& allMethods();
const Method* findMethod(std::string_view id);

} // namespace izs