#include <arm_neon.h>
#include <opencv2/core.hpp>
#include <vector>

namespace {
struct FourPlanes { uint32x4_t first, last; };

inline FourPlanes transpose4(const unsigned char* const* plane, int x) {
    const auto ab = vzip_u8(vld1_u8(plane[0]+x),vld1_u8(plane[1]+x));
    const auto cd = vzip_u8(vld1_u8(plane[2]+x),vld1_u8(plane[3]+x));
    const auto half=[](uint8x8_t a,uint8x8_t b) {
        auto mixed=vzip_u16(vreinterpret_u16_u8(a),vreinterpret_u16_u8(b));
        return vcombine_u32(vreinterpret_u32_u16(mixed.val[0]),vreinterpret_u32_u16(mixed.val[1]));
    };
    return {half(ab.val[0],cd.val[0]),half(ab.val[1],cd.val[1])};
}

template<int N>
void packPlanes(const std::vector<cv::Mat>& frames,cv::Mat& target) {
    for (int y=0;y<target.rows;++y) {
        const unsigned char* plane[N];
        for (int c=0;c<N;++c) plane[c]=frames[c].ptr<unsigned char>(y);
        unsigned char* dest=target.ptr<unsigned char>(y);
        for (int x=0;x<target.cols;x+=8) {
            if constexpr (N==12) {
                auto a=transpose4(plane,x),b=transpose4(plane+4,x),c=transpose4(plane+8,x);
                uint32x4x3_t lo={{a.first,b.first,c.first}}, hi={{a.last,b.last,c.last}};
                vst3q_u32(reinterpret_cast<uint32_t*>(dest),lo);
                vst3q_u32(reinterpret_cast<uint32_t*>(dest+48),hi);
            } else {
                uint64x2_t pairs[N/8][4];
                for (int g=0;g<N/8;++g) {
                    auto a=transpose4(plane+g*8,x), b=transpose4(plane+g*8+4,x);
                    auto lo=vzipq_u32(a.first,b.first), hi=vzipq_u32(a.last,b.last);
                    pairs[g][0]=vreinterpretq_u64_u32(lo.val[0]);
                    pairs[g][1]=vreinterpretq_u64_u32(lo.val[1]);
                    pairs[g][2]=vreinterpretq_u64_u32(hi.val[0]);
                    pairs[g][3]=vreinterpretq_u64_u32(hi.val[1]);
                }
                for (int k=0;k<4;++k) {
                    auto* output=reinterpret_cast<uint64_t*>(dest+2*k*N);
                    if constexpr (N==24) {
                        uint64x2x3_t v={{pairs[0][k],pairs[1][k],pairs[2][k]}};
                        vst3q_u64(output,v);
                    } else if constexpr (N==16) {
                        uint64x2x2_t v={{pairs[0][k],pairs[1][k]}};
                        vst2q_u64(output,v);
                    } else {
                        vst1q_u64(output,pairs[0][k]);
                    }
                }
            }
            dest+=8*N;
        }
    }
}

void latencyPack(const std::vector<cv::Mat>& frames,cv::Mat& target) {
    if (target.cols%8==0) {
        switch(frames.size()) {
            case 8: return packPlanes<8>(frames,target);
            case 12: return packPlanes<12>(frames,target);
            case 16: return packPlanes<16>(frames,target);
            case 24: return packPlanes<24>(frames,target);
        }
    }
    cv::merge(frames,target);
}
}

#include "preprocessing.hpp"

#include <cmath>
#include <stdexcept>
#include <limits>
#include <algorithm>
#include <array>

PreprocessOutput makeModelInput(const std::vector<cv::Mat>& recorded_frames,
                                int num_frames) {
    if (recorded_frames.empty()) {
        throw std::runtime_error("No recorded mouth frames.");
    }
    if (num_frames <= 0) {
        throw std::runtime_error("num_frames must be positive.");
    }

    PreprocessOutput out;
    out.sampled.reserve(num_frames);
    out.input.resize(96 * 96 * num_frames);


    for (int t = 0; t < num_frames; ++t) {
        const double pos = (num_frames == 1)
            ? 0.0
            : t * (recorded_frames.size() - 1.0) / (num_frames - 1.0);
        const int idx = static_cast<int>(std::lround(pos));

        cv::Mat gray;
        if (recorded_frames[idx].channels() == 1) {
            gray = recorded_frames[idx];
        } else {
            cv::cvtColor(recorded_frames[idx], gray, cv::COLOR_BGR2GRAY);
        }

        cv::Mat resized;
        if (gray.cols != 96 || gray.rows != 96) {
            cv::resize(gray, resized, cv::Size(96, 96), 0, 0, cv::INTER_AREA);
        } else {
            resized = gray;
        }

        out.sampled.push_back(resized.clone());


        for (int y = 0; y < 96; ++y) {
            const uint8_t* row = resized.ptr<uint8_t>(y);
            for (int x = 0; x < 96; ++x) {
                const size_t offset = (y * 96 + x) * num_frames + t;
                out.input[offset] = row[x] / 255.0f;
            }
        }
    }

    return out;
}

std::vector<int> sampleIndices(std::size_t length,int frames,SamplingPolicy policy) {
    if(!length || length>static_cast<std::size_t>(std::numeric_limits<int>::max()) || frames<1)
        throw std::runtime_error("Invalid clip length/frame count");
    std::vector<int> result(frames);
    for(int t=0;t<frames;++t) {
        double pos=frames==1?0.0:t*(length-1.0)/(frames-1.0);
        if(policy==SamplingPolicy::Legacy)result[t]=static_cast<int>(std::lround(pos));
        else {
            // Notebook np.linspace(dtype=float32), np.round(ties-to-even).
            pos=static_cast<float>(pos);
            int lo=static_cast<int>(std::floor(pos));double fraction=pos-lo;
            result[t]=lo+(fraction>.5 || (fraction==.5 && (lo&1))?1:0);
        }
    }
    return result;
}

static void normalizePackedPixels(std::uint8_t* pixels, std::size_t count) {
    if(!count)throw std::runtime_error("Cannot normalize empty clip");
    std::uint64_t sum=0,square=0;
    for(std::size_t i=0;i<count;++i){const auto p=pixels[i];sum+=p;square+=static_cast<std::uint64_t>(p)*p;}
    const double mean=static_cast<double>(sum)/count;
    const double variance=std::max(0.,static_cast<double>(square)/count-mean*mean);
    const double gain=40./std::max(std::sqrt(variance),8.),offset=128.-mean*gain;
    std::array<std::uint8_t,256> lut{};
    for(int p=0;p<256;++p)lut[p]=static_cast<std::uint8_t>(std::clamp(std::floor(p*gain+offset+.5),0.,255.));
    for(std::size_t i=0;i<count;++i)pixels[i]=lut[pixels[i]];
}

void normalizeClipPixels(std::vector<std::uint8_t>& pixels) {
    normalizePackedPixels(pixels.data(), pixels.size());
}

const PreprocessOutput& Preprocessor::prepare(const std::vector<cv::Mat>& frames,
    InputShape shape,bool optimized,SamplingPolicy policy,bool retain_sampled,bool normalize_clip,
    std::uint8_t* packed_target) {
    // Keep the full course-sampled sequence for the frozen motion and duration correction.
    if (!optimized || normalize_clip || retain_sampled || !packed_target || policy!=SamplingPolicy::Reference)
        throw std::runtime_error("Compact latency benchmark requires the audited direct uint8 input path");
    const auto motion_indices=sampleIndices(frames.size(),24,policy);
    selected_.resize(24);
    for (int i=0;i<24;++i) {
        const auto& frame=frames.at(motion_indices[i]);
        if (frame.type()!=CV_8UC1 || frame.size()!=cv::Size(96,96))
            throw std::runtime_error("Expected 96x96 decoded gray source");
        selected_[i]=frame;
    }
    const auto anchors=sampleIndices(24,shape.frames,policy);
    resized_.resize(shape.frames);
    for (int i=0;i<shape.frames;++i) {
        const auto& reference=selected_[anchors[i]];
        if (shape.width==96 && shape.height==96) {
            resized_[i]=reference;
        } else if (i && reference.data==selected_[anchors[i-1]].data) {
            // An input video shorter than 24 frames can repeat legitimate sampled frames.
            resized_[i]=resized_[i-1];
        } else {
            cv::Mat reduced;
            cv::resize(reference,reduced,cv::Size(shape.width,shape.height),0,0,cv::INTER_AREA);
            resized_[i]=std::move(reduced);
        }
    }
    cv::Mat input(shape.height,shape.width,CV_MAKETYPE(CV_8U,shape.frames),packed_target);
    latencyPack(resized_,input);
    return out_;

}
