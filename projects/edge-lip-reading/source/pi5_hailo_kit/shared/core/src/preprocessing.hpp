#pragma once

#include "input_shape.hpp"
#include <opencv2/opencv.hpp>
#include <cstdint>
#include <vector>

struct PreprocessOutput {
    std::vector<float> input;
    std::vector<std::uint8_t> pixels;
    std::vector<cv::Mat> sampled;
};

PreprocessOutput makeModelInput(const std::vector<cv::Mat>& recorded_frames,
                                int num_frames = 24);

enum class SamplingPolicy { Reference, Legacy };
std::vector<int> sampleIndices(std::size_t length, int frames, SamplingPolicy policy);
void normalizeClipPixels(std::vector<std::uint8_t>& pixels);
class Preprocessor {
public:
    const std::vector<cv::Mat>& sampledGray() const { return selected_; }
    const PreprocessOutput& prepare(const std::vector<cv::Mat>& frames, InputShape shape,
        bool optimized, SamplingPolicy policy=SamplingPolicy::Reference, bool retain_sampled=false,
        bool normalize_clip=false, std::uint8_t* packed_target=nullptr);
private:
    PreprocessOutput out_;
    std::vector<cv::Mat> selected_, resized_;
};
