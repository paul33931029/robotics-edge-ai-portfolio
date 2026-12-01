#include "video_decode.hpp"
#include "visual_timing.hpp"
#include "device.hpp"
#ifdef HAILO_LOW_LEVEL
#include "raw_device.hpp"
using ActiveDevice=HailoDeviceRaw;
#else
using ActiveDevice=HailoDevice;
#endif
#ifdef HAILO_FAST_DECODE
#include "fast_decode.hpp"
#endif
#include <condition_variable>
#include <atomic>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <vector>
namespace fs=std::filesystem;
using Clock=std::chrono::steady_clock;
using Point=Clock::time_point;
double milliseconds(Point a, Point b) { return std::chrono::duration<double,std::milli>(b-a).count(); }
struct Row { std::string id; int label; fs::path file; };
struct FrameSet { DecodedClip clip; Point begin,ready; };

std::vector<Row> loadManifest(const fs::path& path) {
    std::ifstream f(path);
    std::string line;
    if(!std::getline(f,line) || (line!="id\tlabel\tpath"&&line!="id\tlabel\tpath\r")) throw std::runtime_error("Bad manifest");
    std::vector<Row> rows; std::set<std::string> ids;
    while(std::getline(f,line)) {
        if(!line.empty()&&line.back()=='\r')line.pop_back();
        std::istringstream s(line);std::string id,label,file;
        if(!std::getline(s,id,'\t')||!std::getline(s,label,'\t')||!std::getline(s,file)||file.empty()||
           id.find_first_of(",\"\r\n")!=std::string::npos || !ids.insert(id).second ||
           label.size()!=1||label[0]<'0'||label[0]>'7') throw std::runtime_error("Invalid or duplicate clip");
        rows.push_back({id,label[0]-'0',path.parent_path()/file});
    }
    if(rows.empty())throw std::runtime_error("Empty manifest");
    return rows;
}

// Bound the number of decoded clips, and publish them in manifest order even when
// one decode finishes late. Only the main thread owns the Hailo input and stream.
template<class Decode,class Consume>
void pipeline(size_t count,int workers,Decode decode,Consume consume) {
    const size_t capacity=2*workers;
    std::vector<FrameSet> slots(capacity);std::vector<bool> ready(capacity,false);
    std::mutex m;std::condition_variable changed;
    size_t assigned=0,consumed=0;std::exception_ptr failure;
    auto fail=[&] { std::lock_guard<std::mutex> lock(m);if(!failure)failure=std::current_exception();changed.notify_all(); };
    auto producer=[&] {
        try {
            for(;;) {
                size_t n;
                {std::unique_lock<std::mutex> lock(m);
                 changed.wait(lock,[&]{return failure || assigned==count || assigned<consumed+capacity;});
                 if(failure || assigned==count)return;
                 n=assigned++;}
                auto data=decode(n);
                {std::lock_guard<std::mutex> lock(m);slots[n%capacity]=std::move(data);ready[n%capacity]=true;}
                changed.notify_all();
            }
        }catch(...){fail();}
    };
    std::vector<std::thread> pool;
    try {
        for(int i=0;i<workers;++i)pool.emplace_back(producer);
        for(size_t n=0;n<count;++n) {
            auto start=Clock::now();
            FrameSet data;
            {std::unique_lock<std::mutex> lock(m);
             changed.wait(lock,[&]{return failure||ready[n%capacity];});
             if(failure)std::rethrow_exception(failure);
             data=std::move(slots[n%capacity]);ready[n%capacity]=false;++consumed;}
            changed.notify_all();
            consume(n,data,start);
        }
    }catch(...){fail();}
    for(auto& t:pool)t.join();
    if(failure)std::rethrow_exception(failure);
}

int main(int argc,char** argv) { try {
    if(argc!=8)throw std::runtime_error("usage: hailo_clip PACKAGE MANIFEST OUTDIR fixed48|pipeline|block_parallel THREADS selected|fast WARMUPS");
    const fs::path package=argv[1],manifest=argv[2],out=argv[3];
    const std::string policy=argv[4], decoder=argv[6];
    const int threads=std::stoi(argv[5]), warmups=std::stoi(argv[7]);
    if(threads<1||threads>4||warmups!=20||(policy!="fixed48"&&policy!="pipeline"&&policy!="block_parallel")||
       (policy=="pipeline"&&threads<2)||(decoder!="selected"&&decoder!="fast"))throw std::runtime_error("Invalid measurement configuration");
#ifndef HAILO_FAST_DECODE
    if(decoder=="fast")throw std::runtime_error("Fast decoder was not built");
#endif
    const int cvthreads=policy=="fixed48"?threads:1;
    cv::setNumThreads(cvthreads);
    const auto rows=loadManifest(manifest);
    cv::FileStorage meta((package/"model_info.json").string(),cv::FileStorage::READ|cv::FileStorage::FORMAT_JSON);
    std::vector<int> dims;meta["input_shape"]>>dims;
    if(dims.size()!=4||dims[0]!=1||int(meta["num_classes"])!=8||meta["visual_timing"].empty())throw std::runtime_error("Invalid model/score head");
    std::string transform,domain;meta["input_transform"]>>transform;meta["hailo_input_pixel_domain"]>>domain;
    if((!transform.empty()&&transform!="none")||(!domain.empty()&&domain!="unit"&&domain!="uint8"))throw std::runtime_error("Unsupported pixel transform");
    const InputShape shape{dims[1],dims[2],dims[3]};
    ActiveDevice device;device.open((package/"models/lipreading.hef").string(),shape,domain!="uint8");
    VisualTiming head(meta["visual_timing"]);
    Preprocessor prep;
    InferenceResult result;result.ok=true;result.logits.resize(8);result.probabilities.resize(8);
    auto decode=[&](size_t n) {
        FrameSet data;data.begin=Clock::now();
#ifdef HAILO_FAST_DECODE
        if(decoder=="fast")data.clip=decodeMouthFast(rows.at(n).file);else
#endif
        data.clip=decodeMouthVideo(rows.at(n).file,{96,96,24},SamplingPolicy::Reference,VideoDecode::Selected,0);
        data.ready=Clock::now();return data;
    };
    auto prepare=[&](const DecodedClip& c) {
        prep.prepare(c.frames,shape,true,SamplingPolicy::Reference,false,false,device.data());
        device.quantize();
        return head.adjustment(prep.sampledGray(),c.duration_seconds);
    };
    const auto warm=decode(0);
    for(int i=0;i<warmups;++i){auto offset=prepare(warm.clip);device.infer(result.logits);VisualTiming::apply(result,offset);}
    std::ofstream samples(out/"samples.csv"), heat(out/"hailo-chip.csv");
    if(!samples||!heat)throw std::runtime_error("Cannot open raw output");
    samples<<"id,label,pred,score,decode_ms,preprocess_ms,inference_ms,execute_ms,worker_invoke_ms,postprocess_ms,input_wait_ms,tensor_ready_to_submit_ms,queue_wait_ms,frames_decoded,frames_converted,decode_fallback";
    for(int i=0;i<8;++i)samples<<",logit"<<i;
    samples<<"\n"<<std::setprecision(10);heat<<"elapsed_s,hailo_die_max_c\n";
    const auto start=Clock::now();Point previous{};
    auto thermal=[&](bool force=false) {
        const auto now=Clock::now();
        if(force||milliseconds(previous,now)>=500) {
            heat<<milliseconds(start,now)/1000<<','<<device.temperature()<<std::endl;previous=now;
        }
    };
    auto consume=[&](size_t n,const FrameSet& f,Point demand) {
        const auto begin=Clock::now();
        auto adjustment=prepare(f.clip);
        const auto ready=Clock::now();
        const auto submit=Clock::now();
        device.infer(result.logits);
        const auto returned=Clock::now();
        result.inference_ms=0;VisualTiming::apply(result,adjustment);
        const auto end=Clock::now();
        const double pre=milliseconds(begin,ready),inf=milliseconds(submit,end);
        samples<<rows[n].id<<','<<rows[n].label<<','<<result.class_index<<','<<result.score<<','<<milliseconds(f.begin,f.ready)
            <<','<<pre<<','<<inf<<','<<pre+inf<<','<<milliseconds(submit,returned)<<','<<milliseconds(returned,end)
            <<','<<milliseconds(demand,ready)<<','<<milliseconds(ready,submit)<<','<<milliseconds(f.ready,begin)
            <<','<<f.clip.decoded<<','<<f.clip.converted<<','<<f.clip.fallback;
        for(float score:result.logits)samples<<','<<score;
        samples<<'\n';thermal();
    };
    thermal(true);
    if(policy=="pipeline")pipeline(rows.size(),threads-1,decode,consume);
    else for(size_t base=0;base<rows.size();base+=48) {
        std::vector<FrameSet> block(std::min(size_t(48),rows.size()-base));
        const auto demand=Clock::now();
        if(policy=="block_parallel" && threads>1) {
            std::atomic<size_t> next{0};
            std::mutex lock;
            std::exception_ptr error;
            auto read=[&] {
                try {
                    for(size_t k=next++;k<block.size();k=next++) block[k]=decode(base+k);
                } catch(...) {
                    std::lock_guard<std::mutex> guard(lock);
                    if(!error)error=std::current_exception();
                }
            };
            std::vector<std::thread> others;
            try {
                for(int t=1;t<threads;++t)others.emplace_back(read);
            } catch(...) {
                for(auto& t:others)t.join();
                throw;
            }
            read();for(auto& t:others)t.join();
            if(error)std::rethrow_exception(error);
            thermal();
        } else {
            for(size_t k=0;k<block.size();++k){block[k]=decode(base+k);thermal();}
        }
        for(size_t k=0;k<block.size();++k)consume(base+k,block[k],k?Clock::now():demand);
    }
    const double elapsed=milliseconds(start,Clock::now());thermal(true);
    samples.close();heat.close();
    if(!samples||!heat)throw std::runtime_error("Failed writing results");
    std::cerr<<"measured_wall_ms="<<std::setprecision(12)<<elapsed<<"\ncompleted_samples="<<rows.size()
             <<"\npolicy="<<policy<<" cv_threads="<<cvthreads<<" application_threads="<<threads
             <<" decoder="<<decoder<<" warmup="<<warmups<<"\n";
    return 0;
} catch(const std::exception& e){ std::cerr<<"ERROR "<<e.what()<<'\n';return 2;} }
