#pragma once

#include "preprocessing.hpp"
#include <filesystem>

enum class VideoDecode { Reference, Selected, Luma };

struct DecodedClip {
    std::vector<cv::Mat> frames;
    int decoded = 0;
    int converted = 0;
    bool fallback = false;
    double duration_seconds = 0;
};

bool lumaDecodeAvailable();
DecodedClip decodeMouthVideo(const std::filesystem::path& path, InputShape shape,
                            SamplingPolicy sampling, VideoDecode method, int decoder_threads);
