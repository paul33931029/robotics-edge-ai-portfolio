#pragma once
#include <cstddef>
#include <stdexcept>
struct InputShape {
    int height=96, width=96, frames=24;
    std::size_t count() const {
        if(height<8 || width<8 || frames<1 || height>512 || width>512 || frames>128)
            throw std::runtime_error("Invalid H/W/frames (8..512, 8..512, 1..128)");
        return static_cast<std::size_t>(height)*width*frames;
    }
    bool operator==(const InputShape& r)const{return height==r.height && width==r.width && frames==r.frames;}
};
