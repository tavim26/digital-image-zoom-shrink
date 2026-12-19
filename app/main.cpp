#include "resize/methods.hpp"

#include <opencv2/core/utils/logger.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>

#include <chrono>
#include <exception>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include <algorithm>

namespace {

struct Options {
    std::string imagePath;
    std::string method;
    std::optional<double> scale;
    bool gray = false;
};

void printUsage(const char* prog)
{
    std::cout << "Usage:\n"
              << "  " << prog << " [IMAGE] [--gray]                         interactive menu\n"
              << "  " << prog << " IMAGE -m METHOD -s SCALE [--gray]        run one method\n\n"
              << "Methods: nearest, bilinear, bicubic, subsample, gaussian,\n"
              << "         zoom (all zoom methods), shrink (all shrink methods)\n";
}

std::optional<Options> parseArgs(int argc, char** argv)
{
    Options opt;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help")
            return std::nullopt;
        if (arg == "--gray")
            opt.gray = true;
        else if ((arg == "-m" || arg == "--method") && i + 1 < argc)
            opt.method = argv[++i];
        else if ((arg == "-s" || arg == "--scale") && i + 1 < argc)
            opt.scale = std::stod(argv[++i]);
        else if (!arg.empty() && arg[0] != '-' && opt.imagePath.empty())
            opt.imagePath = arg;
        else
            throw std::invalid_argument("unknown argument: " + arg);
    }
    return opt;
}

std::optional<std::string> readLine(const std::string& prompt)
{
    std::cout << prompt << std::flush;
    std::string line;
    if (!std::getline(std::cin, line))
        return std::nullopt;
    return line;
}

std::optional<double> readNumber(const std::string& prompt)
{
    while (true) {
        const auto line = readLine(prompt);
        if (!line)
            return std::nullopt;
        try {
            size_t used = 0;
            const double value = std::stod(*line, &used);
            if (line->find_first_not_of(" \t", used) == std::string::npos)
                return value;
        } catch (const std::exception&) {
        }
        std::cout << "Invalid number, try again.\n";
    }
}

cv::Mat loadImage(const std::string& path, bool gray)
{
    cv::Mat img = cv::imread(path, gray ? cv::IMREAD_GRAYSCALE : cv::IMREAD_UNCHANGED);
    if (img.empty())
        throw std::runtime_error("cannot open image: " + path);
    if (img.depth() != CV_8U)
        img.convertTo(img, CV_8U, 255.0 / 65535.0);
    return img;
}

std::vector<const izs::Method*> selectMethods(const std::string& id)
{
    std::vector<const izs::Method*> selected;
    for (const izs::Method& m : izs::allMethods()) {
        const bool all = (id == "zoom" && m.kind == izs::Kind::Zoom)
                      || (id == "shrink" && m.kind == izs::Kind::Shrink);
        if (all || m.id == id)
            selected.push_back(&m);
    }
    if (selected.empty())
        throw std::invalid_argument("unknown method: " + id);
    return selected;
}

// Opens a resizable window no larger than the limits below and places windows side by side.
// With the Qt backend the mouse wheel zooms inside the window.
void showFitted(const std::string& name, const cv::Mat& img, int& x)
{
    constexpr int maxWidth = 900;
    constexpr int maxHeight = 700;
    const double fit = std::min({ 1.0, static_cast<double>(maxWidth) / img.cols,
                                  static_cast<double>(maxHeight) / img.rows });
    const int w = std::max(1, static_cast<int>(img.cols * fit));
    const int h = std::max(1, static_cast<int>(img.rows * fit));

    cv::namedWindow(name, cv::WINDOW_NORMAL | cv::WINDOW_KEEPRATIO);
    cv::imshow(name, img);
    cv::resizeWindow(name, w, h);
    cv::moveWindow(name, x, 0);
    x += std::min(w, 400) + 20;
}

void runAndShow(const cv::Mat& src, const std::vector<const izs::Method*>& methods, double scale)
{
    std::vector<std::pair<const izs::Method*, cv::Mat>> results;
    for (const izs::Method* m : methods) {
        const auto t0 = std::chrono::steady_clock::now();
        cv::Mat dst = m->fn(src, scale);
        const std::chrono::duration<double, std::milli> ms = std::chrono::steady_clock::now() - t0;

        std::cout << "  " << m->label << ": " << src.cols << "x" << src.rows << " -> "
                  << dst.cols << "x" << dst.rows << " in " << ms.count() << " ms\n";
        results.emplace_back(m, std::move(dst));
    }

    int x = 0;
    showFitted("Original", src, x);
    for (const auto& [m, dst] : results)
        showFitted(std::string(m->label), dst, x);

    std::cout << "Press any key in an image window to continue.\n";
    cv::waitKey(0);
    cv::destroyAllWindows();
}

void interactive(Options opt)
{
    cv::Mat src;
    while (src.empty()) {
        if (opt.imagePath.empty()) {
            const auto path = readLine("Image path: ");
            if (!path)
                return;
            opt.imagePath = *path;
        }
        try {
            src = loadImage(opt.imagePath, opt.gray);
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << "\n";
            opt.imagePath.clear();
        }
    }

    while (true) {
        std::cout << "\nImage: " << opt.imagePath << " (" << src.cols << "x" << src.rows
                  << ", " << src.channels() << " channel(s))\n\n"
                  << "Zoom:\n"
                  << " 1 - Nearest Neighbor\n 2 - Bilinear\n 3 - Bicubic\n 4 - Compare zoom methods\n\n"
                  << "Shrink:\n"
                  << " 5 - Subsampling\n 6 - Gaussian + Subsampling\n 7 - Compare shrink methods\n\n"
                  << " 8 - Load another image\n"
                  << " 9 - Toggle grayscale (now: " << (opt.gray ? "on" : "off") << ")\n"
                  << " 0 - Exit\n\n";

        const auto choice = readNumber("Option: ");
        if (!choice || *choice == 0)
            return;

        static const char* ids[] = { "", "nearest", "bilinear", "bicubic", "zoom",
                                     "subsample", "gaussian", "shrink" };
        const int op = (*choice >= 1 && *choice <= 9) ? static_cast<int>(*choice) : -1;

        try {
            if (op >= 1 && op <= 7) {
                const bool zoom = op <= 4;
                const auto scale = readNumber(zoom ? "Scale factor (> 1.0): " : "Scale factor (0..1): ");
                if (!scale)
                    return;
                runAndShow(src, selectMethods(ids[op]), *scale);
            } else if (op == 8) {
                const auto path = readLine("Image path: ");
                if (!path)
                    return;
                src = loadImage(*path, opt.gray);
                opt.imagePath = *path;
            } else if (op == 9) {
                opt.gray = !opt.gray;
                src = loadImage(opt.imagePath, opt.gray);
            } else {
                std::cout << "Unknown option.\n";
            }
        } catch (const std::exception& e) {
            std::cerr << "Error: " << e.what() << "\n";
        }
    }
}

} // namespace

int main(int argc, char** argv)
{
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);

    try {
        const auto opt = parseArgs(argc, argv);
        if (!opt) {
            printUsage(argv[0]);
            return 0;
        }

        if (opt->method.empty()) {
            interactive(*opt);
            return 0;
        }

        if (opt->imagePath.empty() || !opt->scale)
            throw std::invalid_argument("--method needs an image and --scale");

        runAndShow(loadImage(opt->imagePath, opt->gray), selectMethods(opt->method), *opt->scale);
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n\n";
        printUsage(argv[0]);
        return 1;
    }
    return 0;
}