#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

// Detect a saturating one-step correction only when it reproduces every one of
// the actual HEF's 256 input codes. Wider quantization corrections use the table.
class PixelLut {
    std::array<uint8_t,256> values_{};
    int step_=0,threshold_=256;
    bool single_=true;
public:
    void initialize(const std::array<uint8_t,256>& values) {
        values_=values;step_=0;threshold_=256;single_=true;
        for(int x=0;x<256;++x) if(values[x]!=x) {
            threshold_=x;step_=int(values[x])-x;break;
        }
        if(threshold_!=256) {
            single_=std::abs(step_)==1;
            for(int x=threshold_;x<256&&single_;++x)
                single_=int(values[x])==std::clamp(x+step_,0,255);
        }
        std::array<uint8_t,273> probe{};
        for(size_t i=0;i<probe.size();++i)probe[i]=uint8_t(i);
        apply(probe.data(),probe.size());
        for(size_t i=0;i<probe.size();++i)if(probe[i]!=values_[uint8_t(i)])
            throw std::runtime_error("Accelerated pixel quantization mismatch");
    }
    void apply(uint8_t* dst,size_t n) const {
        if(threshold_==256)return;
        size_t i=0;
#if defined(__aarch64__)
        if(single_) {
            auto threshold=vdupq_n_u8(static_cast<uint8_t>(threshold_));
            for(;i+16<=n;i+=16) {
                auto x=vld1q_u8(dst+i);
                auto adjust=vandq_u8(vcgeq_u8(x,threshold),vdupq_n_u8(1));
                vst1q_u8(dst+i,step_>0?vqaddq_u8(x,adjust):vqsubq_u8(x,adjust));
            }
        } else {
            uint8x16x4_t tables[4];
            for(int k=0;k<4;++k)for(int j=0;j<4;++j)
                tables[k].val[j]=vld1q_u8(values_.data()+64*k+16*j);
            for(;i+16<=n;i+=16) {
                auto x=vld1q_u8(dst+i),y=vqtbl4q_u8(tables[0],x);
                for(int k=1;k<4;++k) {
                    x=vsubq_u8(x,vdupq_n_u8(64));
                    y=vorrq_u8(y,vqtbl4q_u8(tables[k],x));
                }
                vst1q_u8(dst+i,y);
            }
        }
#endif
        for(;i<n;++i)dst[i]=values_[dst[i]];
    }
};
