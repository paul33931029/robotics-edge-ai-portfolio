#pragma once
#include <vector>
#include "device.hpp"

// Direct single-frame physical streams. The SDK reports padding and layout and applies
// the needed transforms within the measured infer() call, including output depadding.
class HailoDeviceRaw {
    hailo_device device_{};
    hailo_hef hef_{};
    hailo_configured_network_group group_{};
    hailo_activated_network_group active_{};
    hailo_input_stream input_{};
    hailo_output_stream output_{};
    hailo_input_transform_context to_device_{};
    hailo_output_transform_context from_device_{};
    PageBuffer pixels_, wire_in_, wire_out_, values_;
    size_t bytes_{}, input_bytes_{}, output_bytes_{};
    hailo_quant_info_t out_q_{};
    std::array<uint8_t,256> lut_{};
    bool direct_=true;
    PixelLut pixel_lut_;
public:
    HailoDeviceRaw()=default;
    HailoDeviceRaw(const HailoDeviceRaw&)=delete;
    ~HailoDeviceRaw() {
        if (active_) hailo_deactivate_network_group(active_);
        if (from_device_) hailo_release_output_transform_context(from_device_);
        if (to_device_) hailo_release_input_transform_context(to_device_);
        if (hef_) hailo_release_hef(hef_);
        if (device_) hailo_release_device(device_);
    }
    double temperature() {
        hailo_chip_temperature_info_t t{};
        checkHailo(hailo_get_chip_temperature(device_,&t),"raw chip temperature");
        if (!std::isfinite(t.ts0_temperature) || !std::isfinite(t.ts1_temperature) ||
            std::min(t.ts0_temperature,t.ts1_temperature)<=0 || std::max(t.ts0_temperature,t.ts1_temperature)>=78)
            throw std::runtime_error("Hailo temperature protection");
        return std::max(t.ts0_temperature,t.ts1_temperature);
    }
    void open(const std::string& file,InputShape expected,bool unit) {
        checkHailo(hailo_create_pcie_device(nullptr,&device_),"open PCIe");
        hailo_device_identity_t id{};
        checkHailo(hailo_identify(device_,&id),"identify PCIe");
        if (id.device_architecture!=HAILO_ARCH_HAILO8) throw std::runtime_error("Hailo-8 required");
        for (int i=0;temperature()>68;++i) {
            if (i==300) throw std::runtime_error("Hailo cooldown timed out");
            std::this_thread::sleep_for(std::chrono::seconds(2));
        }
        checkHailo(hailo_create_hef_file(&hef_,file.c_str()),"raw HEF");
        auto config=std::make_unique<hailo_configure_params_t>();
        checkHailo(hailo_init_configure_params_by_device(hef_,device_,config.get()),"physical stream defaults");
        if (config->network_group_params_count!=1) throw std::runtime_error("Expected single network group");
        config->network_group_params[0].batch_size=1;
        size_t count=1;
        checkHailo(hailo_configure_device(device_,hef_,config.get(),&group_,&count),"configure physical streams");
        hailo_stream_info_t in{},out{};
        checkHailo(hailo_network_group_get_input_stream_infos(group_,&in,1,&count),"physical input info");
        if (count!=1) throw std::runtime_error("Expected one physical input");
        checkHailo(hailo_network_group_get_output_stream_infos(group_,&out,1,&count),"physical output info");
        if (count!=1 || in.is_mux || out.is_mux || in.shape.height!=unsigned(expected.height) ||
            in.shape.width!=unsigned(expected.width) || in.shape.features!=unsigned(expected.frames) ||
            out.shape.height*out.shape.width*out.shape.features!=8 || in.format.type!=HAILO_FORMAT_TYPE_UINT8 ||
            out.format.type!=HAILO_FORMAT_TYPE_UINT8) throw std::runtime_error("Unsupported raw tensor layout");
        checkHailo(hailo_get_input_stream(group_,in.name,&input_),"get raw input");
        checkHailo(hailo_get_output_stream(group_,out.name,&output_),"get raw output");
        hailo_quant_info_t qi{};
        count=1;
        checkHailo(hailo_get_input_stream_quant_infos(input_,&qi,&count),"physical input scale");
        if(count!=1) throw std::runtime_error("Requires one input quantizer");
        count=1;
        checkHailo(hailo_get_output_stream_quant_infos(output_,&out_q_,&count),"physical output scale");
        if(count!=1 || !std::isfinite(qi.qp_scale) || qi.qp_scale<=0 || !std::isfinite(qi.qp_zp) ||
           !std::isfinite(out_q_.qp_scale) || out_q_.qp_scale<=0 || !std::isfinite(out_q_.qp_zp))
            throw std::runtime_error("Unsupported output quantization");
        hailo_transform_params_t h{},o{};
        h.transform_mode=o.transform_mode=HAILO_STREAM_TRANSFORM_COPY;
        h.user_buffer_format.type=o.user_buffer_format.type=HAILO_FORMAT_TYPE_UINT8;
        h.user_buffer_format.order=HAILO_FORMAT_ORDER_NHWC;
        o.user_buffer_format.order=out.format.order==HAILO_FORMAT_ORDER_NC ? HAILO_FORMAT_ORDER_NC : HAILO_FORMAT_ORDER_NHWC;
        bytes_=expected.count();
        input_bytes_=hailo_get_input_stream_frame_size(input_);
        output_bytes_=hailo_get_output_stream_frame_size(output_);
        if (hailo_get_host_frame_size(&in,&h)!=bytes_ || hailo_get_host_frame_size(&out,&o)!=8)
            throw std::runtime_error("Unexpected converted tensor sizes");
        bool convert_in=false,convert_out=false;
        checkHailo(hailo_is_input_transformation_required2(&in.shape,&h.user_buffer_format,&in.hw_shape,&in.format,&qi,1,&convert_in),"input layout");
        checkHailo(hailo_is_output_transformation_required2(&out.hw_shape,&out.format,&out.shape,&o.user_buffer_format,&out_q_,1,&convert_out),"output layout");
        if (convert_in) checkHailo(hailo_create_input_transform_context_by_stream(input_,&h,&to_device_),"input transformer");
        if (convert_out) checkHailo(hailo_create_output_transform_context_by_stream(output_,&o,&from_device_),"output transformer");
        if ((!convert_in && bytes_!=input_bytes_) || (!convert_out && output_bytes_!=8))
            throw std::runtime_error("Unchecked physical padding");
        pixels_.allocate(bytes_); values_.allocate(8);
        if(convert_in) wire_in_.allocate(input_bytes_);
        if(convert_out) wire_out_.allocate(output_bytes_);
        for(size_t i=0;i<lut_.size();++i) {
            const double real=unit ? i/255.0 : static_cast<double>(i);
            lut_[i]=static_cast<uint8_t>(std::clamp(std::nearbyint(real/qi.qp_scale+qi.qp_zp),0.,255.));
            direct_ &= lut_[i]==i;
        }
        pixel_lut_.initialize(lut_);
        checkHailo(hailo_activate_network_group(group_,nullptr,&active_),"activate raw HEF");
        std::cerr<<"backend=physical_hailo8 batch=1 host_input=UINT8_NHWC host_output=UINT8 input_bytes="<<bytes_
                 <<" input_qscale="<<qi.qp_scale<<" input_zp="<<qi.qp_zp<<" output_qscale="<<out_q_.qp_scale
                 <<" output_zp="<<out_q_.qp_zp<<" identity_pixel_lut="<<direct_<<" hardware_input_order="<<int(in.format.order)
                 <<" hardware_frame_bytes="<<input_bytes_<<" transform_input="<<convert_in<<" transform_output="<<convert_out
                 <<" runtime=libhailort_physical_streams\n";
    }
    uint8_t* data() { return pixels_.data(); }
    void quantize() {
        pixel_lut_.apply(data(),bytes_);
    }
    void infer(std::vector<float>& scores) {
        auto* in_buffer=data();
        if(to_device_) {
            in_buffer=wire_in_.data();
            checkHailo(hailo_transform_frame_by_input_transform_context(to_device_,data(),bytes_,in_buffer,input_bytes_),"pack hardware layout");
        }
        auto* frame=from_device_ ? wire_out_.data() : values_.data();
        checkHailo(hailo_stream_write_raw_buffer(input_,in_buffer,input_bytes_),"physical single input");
        checkHailo(hailo_stream_read_raw_buffer(output_,frame,output_bytes_),"physical single output");
        if(from_device_) checkHailo(hailo_transform_frame_by_output_transform_context(from_device_,frame,output_bytes_,values_.data(),8),"unpack hardware logits");
        for(size_t i=0;i<8;++i) scores[i]=(values_.data()[i]-out_q_.qp_zp)*out_q_.qp_scale;
    }
};
