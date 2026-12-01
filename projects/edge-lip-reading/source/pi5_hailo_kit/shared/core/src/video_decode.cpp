#include "video_decode.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

#ifdef MIDTERM_HAVE_LIBAV
extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/error.h>
}
#include <memory>
#endif

namespace {

double durationFromFps(int decoded, double fps) {
    return std::isfinite(fps) && fps > 0 ? decoded / fps : 0;
}

cv::Mat resizeGray(const cv::Mat& gray, InputShape shape) {
    if (gray.rows == shape.height && gray.cols == shape.width) return gray;
    cv::Mat resized;
    cv::resize(gray, resized, cv::Size(shape.width, shape.height), 0, 0, cv::INTER_AREA);
    return resized;
}

cv::Mat fromBgr(const cv::Mat& bgr, InputShape shape) {
    cv::Mat gray;
    cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
    return resizeGray(gray, shape);
}

DecodedClip referenceDecode(cv::VideoCapture& cap, const std::filesystem::path& path, InputShape shape) {
    DecodedClip clip;
    const double fps = cap.get(cv::CAP_PROP_FPS);
    cv::Mat bgr;
    while (cap.read(bgr)) clip.frames.push_back(fromBgr(bgr, shape));
    if (clip.frames.empty()) throw std::runtime_error("Empty clip: " + path.string());
    clip.decoded = static_cast<int>(clip.frames.size());
    clip.converted = clip.decoded;
    clip.duration_seconds = durationFromFps(clip.decoded, fps);
    return clip;
}

DecodedClip selectedDecode(cv::VideoCapture& cap, InputShape shape, SamplingPolicy sampling) {
    DecodedClip clip;
    const double fps = cap.get(cv::CAP_PROP_FPS);
    const double count = cap.get(cv::CAP_PROP_FRAME_COUNT);
    if (!std::isfinite(count) || count < 1 || count >= std::numeric_limits<int>::max()
        || std::floor(count) != count) return clip;

    const auto indices = sampleIndices(static_cast<int>(count), shape.frames, sampling);
    std::size_t next = 0;
    cv::Mat bgr;
    while (cap.grab()) {
        const int index = clip.decoded++;
        if (clip.decoded > count) return {};
        if (next == indices.size() || index != indices[next]) continue;
        if (!cap.retrieve(bgr) || bgr.empty()) return {};
        const cv::Mat image = fromBgr(bgr, shape);
        ++clip.converted;
        do {
            clip.frames.push_back(image);
            ++next;
        } while (next < indices.size() && indices[next] == index);
    }
    if (clip.decoded != count || next != indices.size()) return {};
    clip.duration_seconds = durationFromFps(clip.decoded, fps);
    // There is exactly one entry per model timestep, including repeated indices.
    return clip;
}

#ifdef MIDTERM_HAVE_LIBAV
struct FormatCloser { void operator()(AVFormatContext* f) const { avformat_close_input(&f); } };
struct CodecCloser { void operator()(AVCodecContext* c) const { avcodec_free_context(&c); } };
struct FrameCloser { void operator()(AVFrame* f) const { av_frame_free(&f); } };
struct PacketCloser { void operator()(AVPacket* p) const { av_packet_free(&p); } };

bool lumaFormat(int format) {
    return format == AV_PIX_FMT_YUV420P || format == AV_PIX_FMT_YUVJ420P ||
           format == AV_PIX_FMT_NV12 || format == AV_PIX_FMT_GRAY8;
}

DecodedClip lumaDecode(const std::filesystem::path& path, InputShape shape, int threads) {
    AVFormatContext* raw_format = nullptr;
    if (avformat_open_input(&raw_format, path.string().c_str(), nullptr, nullptr) < 0) return {};
    std::unique_ptr<AVFormatContext, FormatCloser> format(raw_format);
    if (avformat_find_stream_info(format.get(), nullptr) < 0) return {};
    const int stream = av_find_best_stream(format.get(), AVMEDIA_TYPE_VIDEO, -1, -1, nullptr, 0);
    if (stream < 0) return {};
    auto* video = format->streams[stream];
    // Rotation may be stored on the stream even when it is absent on AVFrame.
    if (av_dict_get(video->metadata, "rotate", nullptr, 0)) return {};
#if LIBAVCODEC_VERSION_MAJOR >= 61
    if (av_packet_side_data_get(video->codecpar->coded_side_data, video->codecpar->nb_coded_side_data,
                                AV_PKT_DATA_DISPLAYMATRIX)) return {};
#else
    if (av_stream_get_side_data(video, AV_PKT_DATA_DISPLAYMATRIX, nullptr)) return {};
#endif
    const auto* parameters = video->codecpar;
    auto* decoder = avcodec_find_decoder(parameters->codec_id);
    if (!decoder) return {};
    std::unique_ptr<AVCodecContext, CodecCloser> codec(avcodec_alloc_context3(decoder));
    if (!codec || avcodec_parameters_to_context(codec.get(), parameters) < 0) return {};
    codec->thread_count = threads;
    if (avcodec_open2(codec.get(), decoder, nullptr) < 0) return {};
    std::unique_ptr<AVPacket, PacketCloser> packet(av_packet_alloc());
    std::unique_ptr<AVFrame, FrameCloser> frame(av_frame_alloc());
    if (!packet || !frame) return {};

    DecodedClip output;
    int frame_status;
    auto receive = [&] {
        while ((frame_status = avcodec_receive_frame(codec.get(), frame.get())) == 0) {
            if (!lumaFormat(frame->format) || !frame->data[0] || frame->width <= 0 || frame->height <= 0 ||
                frame->linesize[0] < frame->width || frame->crop_top || frame->crop_bottom ||
                frame->crop_left || frame->crop_right) return false;
            const cv::Mat luma(frame->height, frame->width, CV_8UC1, frame->data[0], frame->linesize[0]);
            cv::Mat owned;
            const bool full = frame->color_range == AVCOL_RANGE_JPEG ||
                              frame->format == AV_PIX_FMT_YUVJ420P || frame->format == AV_PIX_FMT_GRAY8;
            if (full) luma.copyTo(owned);
            else luma.convertTo(owned, CV_8UC1, 255.0 / 219.0, -16.0 * 255.0 / 219.0);
            output.frames.push_back(resizeGray(owned, shape));
            ++output.decoded;
        }
        return frame_status == AVERROR(EAGAIN) || frame_status == AVERROR_EOF;
    };

    int status;
    while ((status = av_read_frame(format.get(), packet.get())) >= 0) {
        if (packet->stream_index == stream && (avcodec_send_packet(codec.get(), packet.get()) < 0 || !receive()))
            return {};
        av_packet_unref(packet.get());
    }
    if (status != AVERROR_EOF || avcodec_send_packet(codec.get(), nullptr) < 0 || !receive() ||
        frame_status != AVERROR_EOF) return {};
    output.converted = output.decoded;
    // OpenCV's FFmpeg backend reports avg_frame_rate first. Use the frames
    // actually received, since a container may count an undecodable final frame.
    const AVRational rate = (video->avg_frame_rate.num > 0 && video->avg_frame_rate.den > 0)
        ? video->avg_frame_rate : av_guess_frame_rate(format.get(), video, nullptr);
    output.duration_seconds = durationFromFps(output.decoded, av_q2d(rate));
    return output;
}
#endif

}  // namespace

bool lumaDecodeAvailable() {
#ifdef MIDTERM_HAVE_LIBAV
    return true;
#else
    return false;
#endif
}

DecodedClip decodeMouthVideo(const std::filesystem::path& path, InputShape shape,
                            SamplingPolicy sampling, VideoDecode method, int decoder_threads) {
    if (method == VideoDecode::Luma) {
#ifdef MIDTERM_HAVE_LIBAV
        auto clip = lumaDecode(path, shape, decoder_threads);
        if (!clip.frames.empty()) return clip;
#else
        (void)decoder_threads;
        throw std::runtime_error("Luma decoder needs FFmpeg development libraries at build time");
#endif
    }

    cv::VideoCapture cap(path.string());
    if (!cap.isOpened()) throw std::runtime_error("Cannot decode " + path.string());
    if (method == VideoDecode::Selected) {
        auto clip = selectedDecode(cap, shape, sampling);
        if (!clip.frames.empty()) return clip;
        cap.release();
        if (!cap.open(path.string())) throw std::runtime_error("Cannot reopen clip: " + path.string());
    }
    auto clip = referenceDecode(cap, path, shape);
    clip.fallback = method != VideoDecode::Reference;
    return clip;
}
