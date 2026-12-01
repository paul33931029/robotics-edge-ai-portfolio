#pragma once
#include <hailo/hailort.h>
#include "input_shape.hpp"
#include "pixel_lut.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

inline void checkHailo(hailo_status status, const char* what) {
    if (status != HAILO_SUCCESS)
        throw std::runtime_error(std::string(what) + ": " + hailo_get_status_message(status));
}

class PageBuffer {
    using Ptr = std::unique_ptr<uint8_t, decltype(&std::free)>;
    Ptr ptr_{nullptr, &std::free};
public:
    void allocate(size_t bytes) {
        void* memory = nullptr;
        if (posix_memalign(&memory,sysconf(_SC_PAGESIZE),bytes)!=0) throw std::bad_alloc();
        ptr_.reset(static_cast<uint8_t*>(memory));
        std::memset(ptr_.get(),0,bytes);
    }
    uint8_t* data() { return ptr_.get(); }
};

class HailoDevice {
    hailo_vdevice target_{};
    hailo_device physical_{};
    hailo_hef hef_{};
    hailo_configured_network_group group_{};
    hailo_activated_network_group active_{};
    hailo_input_vstream in_{};
    hailo_output_vstream out_{};
    hailo_quant_info_t oq_{};
    size_t bytes_{};
    PageBuffer pixels_, output_;
    std::array<uint8_t,256> lut_{};
    PixelLut pixel_lut_;
    bool identity_=true;
public:
    HailoDevice()=default;
    HailoDevice(const HailoDevice&)=delete;
    ~HailoDevice() {
        if(active_) hailo_deactivate_network_group(active_);
        if(out_) hailo_release_output_vstreams(&out_,1);
        if(in_) hailo_release_input_vstreams(&in_,1);
        if(hef_) hailo_release_hef(hef_);
        if(target_) hailo_release_vdevice(target_);
    }
    double temperature() {
        hailo_chip_temperature_info_t info{};
        checkHailo(hailo_get_chip_temperature(physical_,&info),"Hailo chip temperature");
        double high=std::max(info.ts0_temperature,info.ts1_temperature);
        if(!std::isfinite(high) || high<=0 || high>=78)
            throw std::runtime_error("Hailo thermal guard, sensor C="+std::to_string(high));
        return high;
    }
    void open(const std::string& filename, InputShape expected, bool unit) {
        hailo_vdevice_params_t p{};
        checkHailo(hailo_init_vdevice_params(&p),"vdevice defaults");
        p.device_count=1;
        p.scheduling_algorithm=HAILO_SCHEDULING_ALGORITHM_NONE;
        checkHailo(hailo_create_vdevice(&p,&target_),"open physical vdevice");
        size_t devices=1;
        checkHailo(hailo_get_physical_devices(target_,&physical_,&devices),"physical device");
        hailo_device_identity_t id{};
        checkHailo(hailo_identify(physical_,&id),"identify");
        if(devices!=1 || id.device_architecture!=HAILO_ARCH_HAILO8)
            throw std::runtime_error("A physical Hailo-8 is required");
        for(int tries=0;temperature()>68;++tries) {
            if(tries>=300) throw std::runtime_error("Hailo temperature did not reach 68 C");
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
        checkHailo(hailo_create_hef_file(&hef_,filename.c_str()),"load HEF");
        auto config=std::make_unique<hailo_configure_params_t>();
        checkHailo(hailo_init_configure_params_by_vdevice(hef_,target_,config.get()),"configure defaults");
        if(config->network_group_params_count!=1) throw std::runtime_error("HEF needs one network group");
        config->network_group_params[0].batch_size=1;
        size_t groups=1;
        checkHailo(hailo_configure_vdevice(target_,hef_,config.get(),&group_,&groups),"configure HEF");
        size_t a=1,b=1;
        hailo_input_vstream_params_by_name_t ip{};
        hailo_output_vstream_params_by_name_t op{};
        checkHailo(hailo_make_input_vstream_params(group_,false,HAILO_FORMAT_TYPE_UINT8,&ip,&a),"input params");
        checkHailo(hailo_make_output_vstream_params(group_,false,HAILO_FORMAT_TYPE_UINT8,&op,&b),"output params");
        if(a!=1 || b!=1) throw std::runtime_error("HEF must have one mouth tensor and eight scores");
        ip.params.user_buffer_format.order=HAILO_FORMAT_ORDER_NHWC;
        checkHailo(hailo_create_input_vstreams(group_,&ip,1,&in_),"create input");
        checkHailo(hailo_create_output_vstreams(group_,&op,1,&out_),"create output");
        hailo_vstream_info_t i{},o{};
        checkHailo(hailo_get_input_vstream_info(in_,&i),"input info");
        checkHailo(hailo_get_output_vstream_info(out_,&o),"output info");
        hailo_format_t input_host{}, output_host{};
        checkHailo(hailo_get_input_vstream_user_format(in_,&input_host),"input user format");
        checkHailo(hailo_get_output_vstream_user_format(out_,&output_host),"output user format");
        size_t osize=0;
        checkHailo(hailo_get_input_vstream_frame_size(in_,&bytes_),"input bytes");
        checkHailo(hailo_get_output_vstream_frame_size(out_,&osize),"output bytes");
        if(input_host.type!=HAILO_FORMAT_TYPE_UINT8 || input_host.order!=HAILO_FORMAT_ORDER_NHWC ||
           i.format.type!=HAILO_FORMAT_TYPE_UINT8 || o.format.type!=HAILO_FORMAT_TYPE_UINT8 ||
           output_host.type!=HAILO_FORMAT_TYPE_UINT8 || osize!=8 || bytes_!=expected.count() ||
           i.shape.height!=unsigned(expected.height) || i.shape.width!=unsigned(expected.width) ||
           i.shape.features!=unsigned(expected.frames))
            throw std::runtime_error("HEF logical layout, type or size differs from the model package");
        oq_=o.quant_info;
        if(!std::isfinite(i.quant_info.qp_scale) || i.quant_info.qp_scale<=0 || !std::isfinite(oq_.qp_scale) ||
           oq_.qp_scale<=0 || !std::isfinite(oq_.qp_zp) || !std::isfinite(i.quant_info.qp_zp))
            throw std::runtime_error("Unsupported input/output quantization");
        for(int x=0;x<256;++x) {
            double real=unit?x/255.0:x;
            lut_[x]=static_cast<uint8_t>(std::clamp(std::nearbyint(real/i.quant_info.qp_scale+i.quant_info.qp_zp),0.,255.));
            identity_ &= lut_[x]==x;
        }
        pixel_lut_.initialize(lut_);
        pixels_.allocate(bytes_);output_.allocate(8);
        checkHailo(hailo_activate_network_group(group_,nullptr,&active_),"activate network");
        hailo_stream_info_t hw{};size_t count=0;
        checkHailo(hailo_network_group_get_input_stream_infos(group_,&hw,1,&count),"hardware input layout");
        std::cerr<<"backend=physical_hailo8 batch=1 host_input=UINT8_NHWC host_output=UINT8"
                 <<" input_bytes="<<bytes_<<" input_qscale="<<i.quant_info.qp_scale
                 <<" input_zp="<<i.quant_info.qp_zp<<" output_qscale="<<oq_.qp_scale<<" output_zp="<<oq_.qp_zp
                 <<" identity_pixel_lut="<<identity_<<" hef_input_order="<<int(i.format.order)
                 <<" host_input_order="<<int(input_host.order)<<" hardware_input_order="<<int(hw.format.order)
                 <<" hardware_frame_bytes="<<hw.hw_frame_size<<" runtime=libhailort_native_vstreams\n";
    }
    uint8_t* data() { return pixels_.data(); }
    void quantize() {
        pixel_lut_.apply(data(),bytes_);
    }
    void infer(std::vector<float>& scores) {
        checkHailo(hailo_vstream_write_raw_buffer(in_,data(),bytes_),"write one frame");
        checkHailo(hailo_vstream_read_raw_buffer(out_,output_.data(),8),"read one prediction");
        for(size_t k=0;k<8;++k) scores[k]=(output_.data()[k]-oq_.qp_zp)*oq_.qp_scale;
    }
};
