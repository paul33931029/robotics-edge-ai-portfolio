#include "fast_decode.hpp"

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/display.h>
#include <libswscale/swscale.h>
}

#include <cstring>
#include <memory>

namespace {
constexpr InputShape courseShape{96, 96, 24};
struct CloseInput { void operator()(AVFormatContext* f) const { avformat_close_input(&f); } };
struct CloseCodec { void operator()(AVCodecContext* c) const { avcodec_free_context(&c); } };
struct ClosePacket { void operator()(AVPacket* p) const { av_packet_free(&p); } };
struct CloseFrame { void operator()(AVFrame* f) const { av_frame_free(&f); } };

// The course supplies short MP4s with track headers. OpenCV's gray reference uses a BGR intermediate.
// Unknown metadata, rotation, other pixel layouts and damaged packets use the regular decoder.
DecodedClip readTrack(const std::filesystem::path& path) {
    AVFormatContext* raw = nullptr;
    if (avformat_open_input(&raw, path.c_str(), nullptr, nullptr) < 0) return {};
    std::unique_ptr<AVFormatContext, CloseInput> file(raw);
    if (!file->iformat || !std::strstr(file->iformat->name, "mov") || file->nb_streams != 1) return {};
    const auto* track = file->streams[0];
    const auto* info = track->codecpar;
    if (info->codec_type != AVMEDIA_TYPE_VIDEO || info->width != 96 || info->height != 96 ||
        track->avg_frame_rate.num <= 0 || track->avg_frame_rate.den <= 0 ||
        av_dict_get(track->metadata, "rotate", nullptr, 0)) return {};
#if LIBAVCODEC_VERSION_MAJOR >= 61
    if (av_packet_side_data_get(info->coded_side_data, info->nb_coded_side_data, AV_PKT_DATA_DISPLAYMATRIX)) return {};
#else
    if (av_stream_get_side_data(track, AV_PKT_DATA_DISPLAYMATRIX, nullptr)) return {};
#endif
    const auto* decoder = avcodec_find_decoder(info->codec_id);
    if (!decoder) return {};
    std::unique_ptr<AVCodecContext, CloseCodec> codec(avcodec_alloc_context3(decoder));
    if (!codec || avcodec_parameters_to_context(codec.get(), info) < 0) return {};
    codec->thread_count = 1;
    if (avcodec_open2(codec.get(), decoder, nullptr) < 0) return {};
    std::unique_ptr<AVFrame, CloseFrame> frame(av_frame_alloc());
    std::unique_ptr<AVPacket, ClosePacket> packet(av_packet_alloc());
    std::unique_ptr<SwsContext, decltype(&sws_freeContext)> convert(nullptr, sws_freeContext);
    if (!frame || !packet) return {};
    cv::Mat bgr(96, 96, CV_8UC3);
    unsigned char* dest[] = {bgr.data, nullptr, nullptr, nullptr};
    int strides[] = {static_cast<int>(bgr.step), 0, 0, 0};
    DecodedClip clip;
    auto receive = [&]() {
        int rc;
        while ((rc = avcodec_receive_frame(codec.get(), frame.get())) == 0) {
            if (frame->format != AV_PIX_FMT_YUV420P || frame->width != 96 || frame->height != 96 ||
                frame->crop_left || frame->crop_top || frame->crop_right || frame->crop_bottom ||
                frame->decode_error_flags) return AVERROR_INVALIDDATA;
            if (!convert) {
                convert.reset(sws_getContext(96, 96, AV_PIX_FMT_YUV420P, 96, 96, AV_PIX_FMT_BGR24,
                                             SWS_BICUBIC, nullptr, nullptr, nullptr));
                if (!convert) return AVERROR(ENOMEM);
            }
            if (sws_scale(convert.get(), frame->data, frame->linesize, 0, 96, dest, strides) != 96)
                return AVERROR_INVALIDDATA;
            cv::Mat gray;
            cv::cvtColor(bgr, gray, cv::COLOR_BGR2GRAY);
            clip.frames.push_back(std::move(gray));
        }
        return rc;
    };
    int rc;
    while ((rc = av_read_frame(file.get(), packet.get())) >= 0) {
        if (packet->stream_index == 0 && (avcodec_send_packet(codec.get(), packet.get()) < 0 ||
            receive() != AVERROR(EAGAIN))) return {};
        av_packet_unref(packet.get());
    }
    if (rc != AVERROR_EOF || avcodec_send_packet(codec.get(), nullptr) < 0 || receive() != AVERROR_EOF ||
        clip.frames.empty()) return {};
    clip.decoded = clip.converted = static_cast<int>(clip.frames.size());
    clip.duration_seconds = clip.decoded / av_q2d(track->avg_frame_rate);
    // Downstream takes the original 24 time samples and uses the original duration.
    return clip;
}
}

DecodedClip decodeMouthFast(const std::filesystem::path& path) {
    auto clip = readTrack(path);
    if (!clip.frames.empty()) return clip;
    clip = decodeMouthVideo(path, courseShape, SamplingPolicy::Reference, VideoDecode::Selected, 1);
    clip.fallback = true;
    return clip;
}
