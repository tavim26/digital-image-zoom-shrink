#include "resize/methods.hpp"
#include "resize/shrink.hpp"
#include "resize/zoom.hpp"

namespace izs {

const std::vector<Method>& allMethods()
{
    static const std::vector<Method> methods = {
        { "nearest",   "Zoom - Nearest Neighbor",         Kind::Zoom,   zoomNearestNeighbor },
        { "bilinear",  "Zoom - Bilinear",                 Kind::Zoom,   zoomBilinear },
        { "bicubic",   "Zoom - Bicubic",                  Kind::Zoom,   zoomBicubic },
        { "subsample", "Shrink - Subsampling",            Kind::Shrink, shrinkSubsampling },
        { "gaussian",  "Shrink - Gaussian + Subsampling", Kind::Shrink, shrinkGaussianSubsampling },
    };
    return methods;
}

const Method* findMethod(std::string_view id)
{
    for (const Method& m : allMethods())
        if (m.id == id)
            return &m;
    return nullptr;
}

} // namespace izs