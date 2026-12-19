#include "resize/methods.hpp"

#include <opencv2/core/utility.hpp>
#include <opencv2/core/utils/logger.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

struct Config {
    std::string imagePath;
    cv::Size synthetic{ 1920, 1080 };
    bool gray = false;
    int iterations = 20;
    int threads = -1;
    double zoom = 2.0;
    double shrink = 0.5;
};

struct Stats {
    double mean, median, min;
};

void printUsage(const char* prog)
{
    std::cout << "Usage: " << prog << " [image] [options]\n\n"
              << "  -n, --iterations N   timed runs per method (default 20)\n"
              << "  -t, --threads N      worker threads, 1 = sequential (default: OpenCV default)\n"
              << "  -z, --zoom S         zoom scale (default 2.0)\n"
              << "  -s, --shrink S       shrink scale (default 0.5)\n"
              << "      --gray           load / generate a grayscale image\n"
              << "      --size WxH       synthetic image size when no image is given (default 1920x1080)\n";
}

Config parseArgs(int argc, char** argv)
{
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool hasValue = i + 1 < argc;
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            std::exit(0);
        } else if (arg == "--gray") {
            cfg.gray = true;
        } else if ((arg == "-n" || arg == "--iterations") && hasValue) {
            cfg.iterations = std::max(1, std::stoi(argv[++i]));
        } else if ((arg == "-t" || arg == "--threads") && hasValue) {
            cfg.threads = std::stoi(argv[++i]);
        } else if ((arg == "-z" || arg == "--zoom") && hasValue) {
            cfg.zoom = std::stod(argv[++i]);
        } else if ((arg == "-s" || arg == "--shrink") && hasValue) {
            cfg.shrink = std::stod(argv[++i]);
        } else if (arg == "--size" && hasValue) {
            if (std::sscanf(argv[++i], "%dx%d", &cfg.synthetic.width, &cfg.synthetic.height) != 2)
                throw std::invalid_argument("--size expects WxH");
        } else if (!arg.empty() && arg[0] != '-' && cfg.imagePath.empty()) {
            cfg.imagePath = arg;
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    return cfg;
}

cv::Mat makeInput(const Config& cfg)
{
    if (!cfg.imagePath.empty()) {
        cv::Mat img = cv::imread(cfg.imagePath, cfg.gray ? cv::IMREAD_GRAYSCALE : cv::IMREAD_COLOR);
        if (img.empty())
            throw std::runtime_error("cannot open image: " + cfg.imagePath);
        return img;
    }
    cv::Mat img(cfg.synthetic, cfg.gray ? CV_8UC1 : CV_8UC3);
    cv::randu(img, 0, 256);
    cv::GaussianBlur(img, img, cv::Size(0, 0), 2.0);
    return img;
}

Stats measure(const std::function<cv::Mat()>& run, int iterations)
{
    run();
    std::vector<double> ms(iterations);
    for (double& t : ms) {
        const auto t0 = std::chrono::steady_clock::now();
        const cv::Mat out = run();
        t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    std::sort(ms.begin(), ms.end());
    const double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / iterations;
    return { mean, ms[iterations / 2], ms.front() };
}

void printRow(const std::string& name, const Stats& s, double baseline)
{
    std::printf("  %-34s %9.2f %9.2f %9.2f", name.c_str(), s.mean, s.median, s.min);
    if (baseline > 0.0)
        std::printf("  %6.2fx", s.median / baseline);
    std::printf("\n");
}

int openCvFlag(std::string_view id)
{
    if (id == "nearest" || id == "subsample") return cv::INTER_NEAREST;
    if (id == "bilinear") return cv::INTER_LINEAR;
    if (id == "bicubic") return cv::INTER_CUBIC;
    return cv::INTER_AREA;
}

} // namespace

int main(int argc, char** argv)
{
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_ERROR);

    try {
        const Config cfg = parseArgs(argc, argv);
        if (cfg.threads > 0)
            cv::setNumThreads(cfg.threads);

        const cv::Mat src = makeInput(cfg);
        std::printf("Input: %s, %dx%d, %d channel(s) | threads: %d | iterations: %d\n",
                    cfg.imagePath.empty() ? "synthetic" : cfg.imagePath.c_str(),
                    src.cols, src.rows, src.channels(), cv::getNumThreads(), cfg.iterations);
        std::printf("\n  %-34s %9s %9s %9s  %7s\n", "method (ms)", "mean", "median", "min", "vs cv");

        for (izs::Kind kind : { izs::Kind::Zoom, izs::Kind::Shrink }) {
            const double scale = kind == izs::Kind::Zoom ? cfg.zoom : cfg.shrink;
            std::printf("\n  %s x%.3g\n", kind == izs::Kind::Zoom ? "ZOOM" : "SHRINK", scale);

            for (const izs::Method& m : izs::allMethods()) {
                if (m.kind != kind)
                    continue;

                const int flag = openCvFlag(m.id);
                const Stats ref = measure([&] {
                    cv::Mat out;
                    cv::resize(src, out, cv::Size(), scale, scale, flag);
                    return out;
                }, cfg.iterations);
                const Stats own = measure([&] { return m.fn(src, scale); }, cfg.iterations);

                printRow(std::string(m.label), own, ref.median);
                printRow("  cv::resize reference", ref, 0.0);
            }
        }
        std::printf("\n'vs cv' = own median / cv::resize median (lower is better).\n");
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        printUsage(argv[0]);
        return 1;
    }
    return 0;
}