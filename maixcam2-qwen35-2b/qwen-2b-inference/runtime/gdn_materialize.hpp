#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace gdn {
inline float truncate_bf16(float value) {
    uint32_t word;
    std::memcpy(&word,&value,sizeof(word));
    word&=0xffff0000u;
    std::memcpy(&value,&word,sizeof(value));
    return value;
}

inline void materialize(const float *state, const float *packet, const float *coef,
                        size_t heads, size_t width, size_t slots, size_t count,
                        bool bf16_dots, float *output, std::vector<float> &scratch) {
    scratch.resize(2*count*width);
    for (size_t head=0;head<heads;++head) {
        auto *keys=scratch.data();
        auto *scaled=keys+count*width;
        const float *old_keys=packet+head*slots*width;
        const float *old_updates=packet+(heads+head)*slots*width;
        const float *coefficients=coef+head*(slots+1);
        for (size_t step=0;step<count;++step) {
            const auto *k=old_keys+step*width;
            const auto *v=old_updates+step*width;
            for (size_t col=0;col<width;++col) {
                const auto index=step*width+col;
                keys[index]=bf16_dots?truncate_bf16(k[col]):k[col];
                const float weighted=v[col]*coefficients[step+1];
                scaled[index]=bf16_dots?truncate_bf16(weighted):weighted;
            }
        }
        const float *src=state+head*width*width;
        float *dst=output+head*width*width;
#if defined(__aarch64__)
        // Reuse each loaded update vector across four rows of the state matrix.
        if (width%16==0) {
            for (size_t row=0;row<width;row+=4) {
                for (size_t col=0;col<width;col+=16) {
                    float32x4_t acc[4][4];
                    for (auto &r:acc)
                        for (auto &v:r) v=vdupq_n_f32(0.f);
                    for (size_t k=0;k<count;++k) {
                        const auto *term=scaled+k*width+col;
                        const auto *factors=keys+k*width+row;
                        float32x4_t values[4];
                        for (size_t j=0;j<4;++j) values[j]=vld1q_f32(term+4*j);
                        for (size_t i=0;i<4;++i)
                            for (size_t j=0;j<4;++j)
                                acc[i][j]=vfmaq_n_f32(acc[i][j],values[j],factors[i]);
                    }
                    for (size_t i=0;i<4;++i) {
                        const size_t offset=(row+i)*width+col;
                        for (size_t j=0;j<4;++j) {
                            const auto base=vmulq_n_f32(vld1q_f32(src+offset+4*j),coefficients[0]);
                            vst1q_f32(dst+offset+4*j,vaddq_f32(base,acc[i][j]));
                        }
                    }
                }
            }
            continue;
        }
#endif
        for (size_t i=0;i<width;++i)
            for (size_t j=0;j<width;++j) {
                float value=0;
                for (size_t k=0;k<count;++k) value+=keys[k*width+i]*scaled[k*width+j];
                dst[i*width+j]=src[i*width+j]*coefficients[0]+value;
            }
    }
}
} // namespace gdn
