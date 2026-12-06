#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <queue>
#include <utility>
#include <vector>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

class Shortlist {
public:
    explicit Shortlist(size_t count): count_(count) {}

    void scan(const uint16_t *values,size_t length,uint32_t start) {
        size_t i=0;
        for (;i<length && best_.size()<count_;++i) consider(values[i],start+i);
#if defined(__ARM_NEON)
        if (best_.size()==count_ && best_.top().first>=0x8000u) {
            // Signed BF16 words compare directly once the cutoff is nonnegative.
            for (;i+32<=length;i+=32) {
                const auto a=vreinterpretq_s16_u16(vld1q_u16(values+i));
                const auto b=vreinterpretq_s16_u16(vld1q_u16(values+i+8));
                const auto c=vreinterpretq_s16_u16(vld1q_u16(values+i+16));
                const auto d=vreinterpretq_s16_u16(vld1q_u16(values+i+24));
                const auto largest=vmaxvq_s16(vmaxq_s16(vmaxq_s16(a,b),vmaxq_s16(c,d)));
                if (largest<=static_cast<int16_t>(best_.top().first^0x8000u)) continue;
                for (size_t j=0;j<32;++j) consider(values[i+j],start+i+j);
            }
        }
        const auto sign=vdupq_n_u16(0x8000u);
        const auto magnitude=vdupq_n_u16(0x7fffu);
        const auto zero=vdupq_n_u16(0);
        if (!best_.empty()) {
            for (;i+8<=length;i+=8) {
                auto words=vld1q_u16(values+i);
                words=vbslq_u16(vceqq_u16(vandq_u16(words,magnitude),zero),zero,words);
                const auto negative=vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(words),15));
                const auto ordered=veorq_u16(words,vorrq_u16(negative,sign));
                if (!vmaxvq_u16(vcgtq_u16(ordered,vdupq_n_u16(best_.top().first)))) continue;
                for (size_t j=0;j<8;++j) consider(values[i+j],start+i+j);
            }
        }
#endif
        for (;i<length;++i) consider(values[i],start+i);
    }

    std::vector<uint32_t> sorted_ids() {
        std::vector<uint32_t> result;
        result.reserve(best_.size());
        while (!best_.empty()) {
            result.push_back(static_cast<uint32_t>(-best_.top().second));
            best_.pop();
        }
        std::sort(result.begin(),result.end());
        return result;
    }

private:
    using Item=std::pair<uint16_t,int32_t>;
    void consider(uint16_t raw,uint32_t id) {
        if ((raw&0x7f80u)==0x7f80u) return;
        if (!(raw&0x7fffu)) raw=0;
        const auto ordered=static_cast<uint16_t>((raw&0x8000u) ? ~raw : (raw^0x8000u));
        const Item value{ordered,-static_cast<int32_t>(id)};
        if (best_.size()<count_) best_.push(value);
        else if (value>best_.top()) {
            best_.pop();
            best_.push(value);
        }
    }

    size_t count_;
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> best_;
};
