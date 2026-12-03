#include <chrono>
#include <array>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include <sys/prctl.h>
#include <unistd.h>

#include "board_layer.hpp"
#include "gdn_materialize.hpp"
#include "shortlist.hpp"

namespace fs = std::filesystem;
using vl_board::Buffer;
using vl_board::Clock;
using vl_board::Layer;
using Tensor = AX_ENGINE_IO_BUFFER_T;

constexpr size_t width = 2048;
constexpr size_t row_bytes = width * sizeof(uint16_t);
constexpr size_t context = 256;
constexpr size_t vocabulary_size = 248320;
constexpr size_t candidate_count = 64;
constexpr size_t recurrent_heads = 16;
constexpr size_t recurrent_width = 128;
constexpr size_t block_tokens = 4;
constexpr size_t update_bytes = block_tokens*recurrent_heads*(2*recurrent_width+1)*sizeof(float);
constexpr size_t coefficient_bytes = recurrent_heads*(block_tokens+1)*sizeof(float);

Tensor subview(const Tensor &src, size_t offset, size_t bytes) {
    if (offset > src.nSize || bytes > src.nSize - offset || (offset % 128))
        throw std::runtime_error("Invalid sub-tensor CMM range");
    Tensor view = src;
    view.pVirAddr = static_cast<char *>(view.pVirAddr) + offset;
    view.phyAddr += offset;
    view.nSize = bytes;
    return view;
}

float float_bf16(uint16_t data) {
    const uint32_t bits = static_cast<uint32_t>(data) << 16;
    float value;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

class CachedBuffer {
public:
    explicit CachedBuffer(uint32_t bytes) {
        io.nSize=bytes;
        vl_board::check(AX_SYS_MemAllocCached(&io.phyAddr,&io.pVirAddr,bytes,128,
                        reinterpret_cast<const AX_S8 *>("qwen-vocab-scores")), "AX_SYS_MemAllocCached");
    }
    ~CachedBuffer() { AX_SYS_MemFree(io.phyAddr,io.pVirAddr); }
    const uint16_t *read() const {
        vl_board::check(AX_SYS_MinvalidateCache(io.phyAddr,io.pVirAddr,io.nSize), "AX_SYS_MinvalidateCache");
        return static_cast<const uint16_t *>(io.pVirAddr);
    }
    void writeback() const {
        writeback(io.nSize);
    }
    void writeback(size_t bytes) const {
        if (!bytes || bytes>io.nSize) throw std::runtime_error("Invalid cached write size");
        vl_board::check(AX_SYS_MflushCache(io.phyAddr,io.pVirAddr,bytes), "AX_SYS_MflushCache");
    }
    Tensor io{};
};

class EmbeddingTable {
public:
    explicit EmbeddingTable(const fs::path &path) : source_(path, std::ios::binary) {
        const size_t total=vocabulary_size*row_bytes;
        if (!source_ || fs::file_size(path)!=total)
            throw std::runtime_error("Unexpected BF16 embedding table");
        if (std::getenv("Q35_RESIDENT_EMBEDDING")) {
            size_t resident_bytes=total;
            if (const auto *cap=std::getenv("Q35_RESIDENT_EMBEDDING_MIB")) {
                constexpr size_t mib=1024*1024;
                const auto chunks=std::stoull(cap)/(chunk_bytes/mib);
                const auto max_chunks=(total+chunk_bytes-1)/chunk_bytes;
                const auto resident_chunks=std::min<uint64_t>(chunks,max_chunks);
                resident_bytes=std::min(total,static_cast<size_t>(resident_chunks)*chunk_bytes);
            }
            const auto start=Clock::now();
            for (size_t offset=0;offset<resident_bytes;offset+=chunk_bytes) {
                const auto length=std::min(chunk_bytes,resident_bytes-offset);
                auto chunk=std::make_unique<CachedBuffer>(length);
                if (!source_.read(static_cast<char *>(chunk->io.pVirAddr),length))
                    throw std::runtime_error("Short resident embedding read");
                resident_.push_back(std::move(chunk));
            }
            std::cout<<"{\"kind\":\"embedding_resident\",\"bytes\":"<<resident_bytes
                     <<",\"load_ms\":"<<vl_board::ms(Clock::now()-start)<<"}\n";
        }
    }

    void read(uint32_t token,void *out) {
        if (token>=vocabulary_size) throw std::runtime_error("Embedding token out of range");
        const size_t offset=static_cast<size_t>(token)*row_bytes;
        const auto chunk_index=offset/chunk_bytes;
        if (chunk_index<resident_.size()) {
            const auto *data=static_cast<const char *>(resident_[chunk_index]->io.pVirAddr);
            std::memcpy(out,data+offset%chunk_bytes,row_bytes);
            return;
        }
        auto known=cached_.find(token);
        if (known!=cached_.end()) {
            std::memcpy(out,known->second.data(),row_bytes);
            return;
        }
        source_.seekg(offset);
        if (!source_.read(static_cast<char *>(out),row_bytes)) throw std::runtime_error("Short embedding read");
        if (cached_.size()<8192) {
            const auto *first=static_cast<const char *>(out);
            cached_.emplace(token,std::vector<char>(first,first+row_bytes));
        }
    }

private:
    static constexpr size_t chunk_bytes=64*1024*1024;
    std::ifstream source_;
    std::vector<std::unique_ptr<CachedBuffer>> resident_;
    std::unordered_map<uint32_t,std::vector<char>> cached_;
};

void scan_shard(std::vector<Shortlist> &candidates,const uint16_t *scores,size_t rows,size_t shard) {
    for (size_t i=0;i<candidates.size();++i)
        candidates[i].scan(scores+i*rows,rows,shard*rows);
}

class HeadScanWorker {
public:
    HeadScanWorker(): thread_([this] { run(); }) {}
    ~HeadScanWorker() {
        {
            std::lock_guard lock(mutex_);
            stopping_=true;
        }
        changed_.notify_all();
        thread_.join();
    }

    void start(std::shared_ptr<std::vector<Shortlist>> candidates,const CachedBuffer &scores,size_t rows,size_t shard) {
        std::lock_guard lock(mutex_);
        if (job_.candidates) throw std::logic_error("Concurrent vocabulary scans");
        job_={std::move(candidates),&scores,rows,shard};
        changed_.notify_all();
    }

    void finish() {
        std::unique_lock lock(mutex_);
        changed_.wait(lock,[this] { return !job_.candidates; });
        if (auto failure=std::exchange(failure_,{})) std::rethrow_exception(failure);
    }

private:
    struct Job {
        std::shared_ptr<std::vector<Shortlist>> candidates;
        const CachedBuffer *scores{};
        size_t rows{},shard{};
    };

    void run() {
        std::unique_lock lock(mutex_);
        for (;;) {
            changed_.wait(lock,[this] { return stopping_ || job_.candidates; });
            if (!job_.candidates) return;
            lock.unlock();
            std::exception_ptr failure;
            try {
                scan_shard(*job_.candidates,job_.scores->read(),job_.rows,job_.shard);
            } catch (...) {
                failure=std::current_exception();
            }
            lock.lock();
            failure_=std::move(failure);
            job_={};
            changed_.notify_all();
        }
    }

    std::mutex mutex_;
    std::condition_variable changed_;
    Job job_;
    std::exception_ptr failure_;
    bool stopping_{};
    std::thread thread_;
};

using SparsePenalties = std::vector<std::unordered_map<uint32_t, float>>;

struct ScorePenalty {
    const std::vector<uint32_t> &reply;
    size_t prefix;
    float cost;
    const SparsePenalties *extra = nullptr;
    size_t *applied_scores = nullptr;

    float apply(float score,uint32_t id,size_t row) const {
        if (cost>0) {
            const auto end=reply.begin()+prefix+row;
            if (std::find(reply.begin(),end,id)!=end) score-=cost;
        }
        if (extra) {
            const auto found=(*extra)[row].find(id);
            if (found!=(*extra)[row].end()) {
                score-=found->second;
                if (applied_scores) ++*applied_scores;
            }
        }
        return score;
    }
};

class Head {
public:
    Head(const fs::path &dir,size_t rows,EmbeddingTable &embedding,size_t shortlist=candidate_count,
         size_t rerank_count=candidate_count)
        : rows_(rows), shortlist_(shortlist), rerank_count_(rerank_count), embedding_(embedding),
          fp32_rerank_(rows==4 && std::getenv("Q35_FP32_RERANK")),
          projection_((dir/("project_t"+std::to_string(rows)+".axmodel")).string()),
          rerank_((dir/("vocab_rerank_t"+std::to_string(rows)+"_"+std::to_string(rerank_count*rows)+
                        (fp32_rerank_?"_fp32.axmodel":".axmodel"))).string()) {
        if (shortlist>rerank_count || !rerank_count || rerank_count>128)
            throw std::runtime_error("Invalid vocabulary shortlist size");
        const auto map=dir/"vocab_ids.bin";
        if (fs::exists(map)) {
            const auto bytes=fs::file_size(map);
            if (rows!=1 || bytes<sizeof(uint32_t) || bytes>vocabulary_size*sizeof(uint32_t) || bytes%sizeof(uint32_t))
                throw std::runtime_error("Invalid draft vocabulary map size");
            vocabulary_.resize(bytes/sizeof(uint32_t));
            std::ifstream source(map,std::ios::binary);
            if (!source.read(reinterpret_cast<char *>(vocabulary_.data()),bytes) ||
                vocabulary_.back()>=vocabulary_size ||
                std::adjacent_find(vocabulary_.begin(),vocabulary_.end(),std::greater_equal<uint32_t>())!=vocabulary_.end())
                throw std::runtime_error("Draft vocabulary must contain unique sorted token ids");
        }
        const size_t shards=vocabulary_.empty()?8:1;
        const size_t tokens=vocabulary_.empty()?vocabulary_size:vocabulary_.size();
        for (size_t i=0;i<shards;++i) {
            std::string file="vocab_s4_0"+std::to_string(i)+(rows==4?"_t4.axmodel":".axmodel");
            shards_.push_back(std::make_unique<Layer>((dir/file).string()));
            if (shards_.back()->output("output").nSize!=rows*tokens/shards*sizeof(uint16_t))
                throw std::runtime_error("Bad vocabulary shard size");
        }
        shard_rows_=tokens/shards;
        if (std::getenv("Q35_CACHED_SCORES"))
            cached_scores_=std::make_unique<CachedBuffer>(rows*shard_rows_*sizeof(uint16_t));
        if (rows==4 && cached_scores_ && std::getenv("Q35_PIPELINED_HEAD")) {
            second_scores_=std::make_unique<CachedBuffer>(rows*shard_rows_*sizeof(uint16_t));
            scan_worker_=std::make_unique<HeadScanWorker>();
        }
        if (rerank_.input("y").nSize!=rows*rerank_count*row_bytes ||
            rerank_.output("output").nSize!=rows*rows*rerank_count*(fp32_rerank_?sizeof(float):sizeof(uint16_t)))
            throw std::runtime_error("Unexpected rerank geometry");
        if (std::getenv("Q35_CACHED_RERANK")) {
            auto &port=rerank_.input("y");
            cached_weights_=std::make_unique<CachedBuffer>(port.nSize);
            rerank_.bind(port,cached_weights_->io);
        }
    }

    void report_timing(const char *role) const {
        if (!profile_ || !timing_.calls) return;
        std::cout<<"{\"kind\":\"head_timing\",\"role\":\""<<role<<"\",\"calls\":"<<timing_.calls
                 <<",\"projection_ms\":"<<timing_.projection
                 <<",\"shard_loop_ms\":"<<timing_.shards
                 <<",\"shard_npu_ms\":"<<timing_.shard_npu
                 <<",\"selection_ms\":"<<timing_.selection
                 <<",\"load_embedding_ms\":"<<timing_.load_embedding
                 <<",\"rerank_npu_ms\":"<<timing_.rerank
                 <<",\"argmax_ms\":"<<timing_.argmax<<"}\n";
    }

    std::vector<uint32_t> score(const Tensor &hidden,size_t active,const std::vector<uint32_t> *recent=nullptr,
                                std::optional<uint32_t> hint=std::nullopt,const ScorePenalty *penalty=nullptr) {
        if (!active || active>rows_) throw std::runtime_error("Invalid vocabulary width");
        auto stamp=profile_?Clock::now():Clock::time_point{};
        const auto measure=[this,&stamp](double &total) {
            if (profile_) {
                auto end=Clock::now();
                total+=vl_board::ms(end-stamp);
                stamp=end;
            }
        };
        if (profile_) ++timing_.calls;
        auto candidates=std::make_shared<std::vector<Shortlist>>();
        candidates->reserve(active);
        for (size_t i=0;i<active;++i) candidates->emplace_back(std::max<size_t>(1,shortlist_));
        projection_.bind(projection_.input("input"),hidden);
        projection_.run();
        const auto features=projection_.output("output");
        measure(timing_.projection);
        std::vector<uint16_t> cpu_scores(cached_scores_?0:rows_*shard_rows_);
        const bool pipelined=active>1 && scan_worker_;
        for (size_t shard=0;shard<shards_.size();++shard) {
            auto &model=*shards_[shard];
            model.bind(model.input("input"),features);
            auto &output=model.output("output");
            const auto *buffer=(pipelined && shard%2) ? second_scores_.get() : cached_scores_.get();
            if (buffer) model.bind(output,buffer->io);
            const auto started=profile_?Clock::now():Clock::time_point{};
            model.run();
            if (profile_) timing_.shard_npu+=vl_board::ms(Clock::now()-started);
            if (pipelined) {
                scan_worker_->finish();
                scan_worker_->start(candidates,*buffer,shard_rows_,shard);
            } else {
                const uint16_t *values;
                if (buffer) values=buffer->read();
                else {
                    std::memcpy(cpu_scores.data(),output.pVirAddr,output.nSize);
                    values=cpu_scores.data();
                }
                scan_shard(*candidates,values,shard_rows_,shard);
            }
        }
        if (pipelined) scan_worker_->finish();
        measure(timing_.shards);
        std::vector<uint32_t> ids;
        std::vector<std::vector<uint32_t>> eligible;
        ids.reserve(active*rerank_count_);
        eligible.reserve(active);
        for (auto &queue:*candidates) {
            eligible.push_back(queue.sorted_ids());
            if (eligible.back().empty())
                throw std::runtime_error("Empty vocabulary shortlist for a "+std::to_string(rows_)+"-row scorer");
            if (!vocabulary_.empty()) {
                auto &row=eligible.back();
                for (auto &id:row) id=vocabulary_[id];
                if (recent && shortlist_) {
                    if (hint && row.size()<rerank_count_ && std::find(row.begin(),row.end(),*hint)==row.end())
                        row.push_back(*hint);
                    for (auto it=recent->rbegin();it!=recent->rend() && row.size()<rerank_count_;++it)
                        if (std::find(row.begin(),row.end(),*it)==row.end()) row.push_back(*it);
                    std::sort(row.begin(),row.end());
                }
            }
            ids.insert(ids.end(),eligible.back().begin(),eligible.back().end());
        }
        if (!shortlist_) {
            std::vector<uint32_t> best;
            for (const auto &row:eligible) best.push_back(row.front());
            measure(timing_.selection);
            return best;
        }
        std::sort(ids.begin(),ids.end());
        ids.erase(std::unique(ids.begin(),ids.end()),ids.end());
        measure(timing_.selection);
        auto &weights=rerank_.input("y");
        auto *data=static_cast<char *>(weights.pVirAddr);
        for (size_t i=0;i<ids.size();++i) embedding_.read(ids[i],data+i*row_bytes);
        // The matrix product scores each vocabulary row independently.
        if (cached_weights_) cached_weights_->writeback(ids.size()*row_bytes);
        measure(timing_.load_embedding);
        rerank_.bind(rerank_.input("x"),hidden);
        rerank_.run();
        measure(timing_.rerank);
        const auto *values=rerank_.output("output").pVirAddr;
        std::vector<uint32_t> best(active);
        for (size_t row=0;row<active;++row) {
            float max_value=-std::numeric_limits<float>::infinity();
            float hint_value=-std::numeric_limits<float>::infinity();
            for (size_t i=0;i<ids.size();++i) {
                if (!std::binary_search(eligible[row].begin(),eligible[row].end(),ids[i])) continue;
                const auto offset=row*rows_*rerank_count_+i;
                const float logit=fp32_rerank_?static_cast<const float *>(values)[offset]:
                                                    float_bf16(static_cast<const uint16_t *>(values)[offset]);
                const float score=penalty?penalty->apply(logit,ids[i],row):logit;
                if (hint && ids[i]==*hint) hint_value=score;
                if (score>max_value) {
                    max_value=score;
                    best[row]=ids[i];
                }
            }
            if (!std::isfinite(max_value)) throw std::runtime_error("Invalid reranking scores");
            if (hint && max_value-hint_value<=1.0f) best[row]=*hint;
        }
        measure(timing_.argmax);
        return best;
    }

private:
    size_t rows_;
    size_t shortlist_;
    size_t rerank_count_;
    size_t shard_rows_;
    EmbeddingTable &embedding_;
    std::vector<uint32_t> vocabulary_;
    std::unique_ptr<CachedBuffer> cached_scores_,second_scores_,cached_weights_;
    bool fp32_rerank_;
    Layer projection_,rerank_;
    std::vector<std::unique_ptr<Layer>> shards_;
    bool profile_=std::getenv("Q35_HEAD_PROFILE")!=nullptr;
    struct Timing {
        size_t calls{};
        double projection{},shards{},shard_npu{},selection{},load_embedding{},rerank{},argmax{};
    } timing_;
    std::unique_ptr<HeadScanWorker> scan_worker_;
};

class VisionPrompt {
public:
    VisionPrompt(const fs::path &path, const std::vector<uint32_t> &tokens)
        : positions_(tokens.size()), embeddings_(tokens.size()) {
        std::ifstream file(path, std::ios::binary);
        const auto read_u32 = [&] {
            uint32_t value = 0;
            if (!file.read(reinterpret_cast<char *>(&value), sizeof(value)))
                throw std::runtime_error("Incomplete image prompt metadata");
            return value;
        };
        const auto count = read_u32();
        if (!count || count > context)
            throw std::runtime_error("Invalid image count");

        size_t slot = 0;
        uint32_t position = 0;
        for (size_t image = 0; image < count; ++image) {
            size_t start = read_u32();
            size_t height = read_u32();
            size_t width_in_patches = read_u32();
            if (start < slot || start > tokens.size() || !height || !width_in_patches
                || height > context || width_in_patches > context
                || height * width_in_patches > tokens.size() - start)
                throw std::runtime_error("Invalid image prompt span");
            while (slot < start) {
                positions_[slot++] = {position, position, position};
                ++position;
            }
            for (uint32_t y = 0; y < height; ++y) {
                for (uint32_t x = 0; x < width_in_patches; ++x, ++slot) {
                    if (tokens[slot] != 248056)
                        throw std::runtime_error("Image features require image placeholder tokens");
                    positions_[slot] = {position, position + y, position + x};
                    auto &row = embeddings_[slot];
                    row.resize(width);
                    if (!file.read(reinterpret_cast<char *>(row.data()), row_bytes))
                        throw std::runtime_error("Incomplete image prompt features");
                }
            }
            position += std::max(height, width_in_patches);
        }
        while (slot < tokens.size()) {
            positions_[slot++] = {position, position, position};
            ++position;
        }
        if (file.peek() != std::ifstream::traits_type::eof())
            throw std::runtime_error("Unexpected image prompt data");
        past_image_positions_ = position;
    }

    uint32_t position(size_t slot, size_t axis) const {
        if (slot < positions_.size()) return positions_[slot][axis];
        return past_image_positions_ + slot - positions_.size();
    }

    const uint16_t *embedding(size_t slot) const {
        if (slot >= embeddings_.size() || embeddings_[slot].empty()) return nullptr;
        return embeddings_[slot].data();
    }

private:
    uint32_t past_image_positions_{};
    std::vector<std::array<uint32_t, 3>> positions_;
    std::vector<std::vector<uint16_t>> embeddings_;
};

void fill_ports(Layer &model, size_t rows, size_t active, size_t previous, uint32_t position,
                bool linear, const VisionPrompt *vision=nullptr) {
    auto &indices=model.input("indices");
    auto *pos=static_cast<uint32_t *>(indices.pVirAddr);
    const auto pos_size=indices.nSize/sizeof(uint32_t);
    if (pos_size%rows) throw std::runtime_error("Unexpected position size");
    if (vision && !linear) {
        // Single-row MTP models use a scalar position for their text token.
        if (pos_size!=rows && pos_size!=3*rows)
            throw std::runtime_error("Unexpected rotary position layout for image prompt");
        for (size_t i=0;i<pos_size;++i) pos[i]=vision->position(position+i%rows,i/rows);
    } else {
        for (size_t i=0;i<pos_size;++i) pos[i]=position+i%rows;
    }
    auto &mask=model.input("mask");
    auto *values=static_cast<uint16_t *>(mask.pVirAddr);
    if (linear) {
        if (mask.nSize!=rows*sizeof(uint16_t)) throw std::runtime_error("Unexpected GDN mask layout");
        std::fill_n(values,active,0x3f80);
        std::fill_n(values+active,rows-active,0);
        return;
    }
    if (mask.nSize!=rows*context*sizeof(uint16_t) || previous>context-rows)
        throw std::runtime_error("Unexpected causal mask layout or prefix length");
    for (size_t i=0;i<rows;++i) {
        uint16_t *row=values+i*context;
        std::fill_n(row,context,0xc61c); // BF16 -9984
        std::fill_n(row,previous,0);
        std::fill_n(row+context-rows,std::min(active,i+1),0);
    }
}

void store_kv(Layer &model, const Tensor &kin, const Tensor &vin, size_t rows, size_t active, size_t offset) {
    const auto store=[&](const Tensor &cache,const Tensor &fresh) {
        if (fresh.nSize%rows) throw std::runtime_error("Invalid update layout");
        const auto size=fresh.nSize/rows;
        if ((offset+active)*size>cache.nSize) throw std::runtime_error("KV update exceeds maximum context");
        std::memcpy(static_cast<char *>(cache.pVirAddr)+offset*size,fresh.pVirAddr,active*size);
    };
    store(kin,model.output("K_cache_out"));
    store(vin,model.output("V_cache_out"));
}

class DeferredGdn {
public:
    DeferredGdn(Layer &primary,const fs::path &additional_append,bool cpu_materialization)
        : primary_(primary),
          key_bytes_(primary.input("K_cache").nSize), value_bytes_(primary.input("V_cache").nSize),
          pending_(primary.input("V_update").nSize), update_(update_bytes),
          coefficients_(primary.input("V_coefficients").nSize),
          slots_(pending_.io.nSize/(recurrent_heads*(2*recurrent_width+1)*sizeof(float))),
          cpu_materialization_(cpu_materialization) {
        if (slots_<block_tokens ||
            pending_.io.nSize!=slots_*recurrent_heads*(2*recurrent_width+1)*sizeof(float) ||
            coefficients_.io.nSize!=recurrent_heads*(slots_+1)*sizeof(float))
            throw std::runtime_error("Unexpected buffered GDN layout");
        if (!cpu_materialization_)
            append_=std::make_unique<Layer>(additional_append.string(),0,
                std::initializer_list<std::string_view>{"K_cache","V_cache","V_update","V_coefficients"});
        for (Layer *model:{&primary_,append_.get()}) {
            if (!model) continue;
            if (model->input("K_cache").nSize!=key_bytes_ || model->input("V_cache").nSize!=value_bytes_ ||
                model->input("V_update").nSize!=pending_.io.nSize ||
                model->input("V_coefficients").nSize!=coefficients_.io.nSize ||
                model->output("V_update_out").nSize!=update_bytes)
                throw std::runtime_error("Incompatible append and materialize GDN models");
        }
        const auto key_capacity=std::max<size_t>({key_bytes_*block_tokens,primary_.output("K_cache_out").nSize,
                                                append_?append_->output("K_cache_out").nSize:0u});
        const auto value_capacity=cpu_materialization_?value_bytes_:std::max(value_bytes_,primary_.output("V_cache_out").nSize);
        if (cpu_materialization_ &&
            value_bytes_!=recurrent_heads*recurrent_width*recurrent_width*sizeof(float))
            throw std::runtime_error("Unexpected CPU GDN state geometry");
        for (size_t i=0;i<2;++i) {
            keys_[i]=std::make_unique<Buffer>(key_capacity);
            if (cpu_materialization_) cpu_values_[i]=std::make_unique<CachedBuffer>(value_capacity);
            else values_[i]=std::make_unique<Buffer>(value_capacity);
        }
        coeff_.resize(recurrent_heads*(slots_+1));
    }

    void reset() {
        key_slot_=value_slot_=count_=0;
        current_key_=subview(keys_[0]->io,0,key_bytes_);
        std::memset(current_key_.pVirAddr,0,key_bytes_);
        std::memset(value(0).pVirAddr,0,value_bytes_);
        if (cpu_materialization_) cpu_values_[0]->writeback();
        std::memset(pending_.io.pVirAddr,0,pending_.io.nSize);
        pending_.writeback();
        write_coefficients();
    }

    bool needs_flush(size_t active) const { return count_+active>slots_; }

    void materialize_on_cpu(size_t active,std::vector<float> &scratch) {
        if (!needs_flush(active)) return;
        // Verification continues to read the old state until a prefix is committed.
        const auto &input=value(value_slot_);
        auto &output=*cpu_values_[value_slot_^1];
        gdn::materialize(static_cast<const float *>(input.pVirAddr),
                         static_cast<const float *>(pending_.io.pVirAddr),coeff_.data(),
                         recurrent_heads,recurrent_width,slots_,count_,true,
                         static_cast<float *>(output.io.pVirAddr),scratch);
        output.writeback();
    }

    Layer &prepare(size_t active) {
        flushing_=needs_flush(active);
        auto &model=flushing_ || !append_?primary_:*append_;
        model.bind(model.input("K_cache"),current_key_);
        model.bind(model.input("V_cache"),value(value_slot_),true);
        model.bind(model.input("V_update"),pending_.io);
        model.bind(model.input("V_coefficients"),coefficients_.io);
        model.bind(model.output("K_cache_out"),keys_[key_slot_^1]->io,true);
        model.bind(model.output("V_update_out"),update_.io);
        if (flushing_ && !cpu_materialization_)
            model.bind(model.output("V_cache_out"),value(value_slot_^1),true);
        return model;
    }

    void commit(size_t accepted) {
        key_slot_^=1;
        current_key_=subview(keys_[key_slot_]->io,(accepted-1)*key_bytes_,key_bytes_);
        if (flushing_) {
            value_slot_^=1;
            count_=0;
        }
        if (count_+accepted>slots_) throw std::runtime_error("Too many pending GDN tokens");
        auto *history=static_cast<float *>(pending_.io.pVirAddr);
        const auto *packet=reinterpret_cast<const float *>(update_.read());
        for (size_t plane=0;plane<2;++plane) {
            for (size_t h=0;h<recurrent_heads;++h) {
                const auto to=(plane*recurrent_heads*slots_+h*slots_+count_)*recurrent_width;
                const auto from=(plane*recurrent_heads*block_tokens+h*block_tokens)*recurrent_width;
                std::memcpy(history+to,packet+from,accepted*recurrent_width*sizeof(float));
            }
        }
        std::memcpy(history+2*recurrent_heads*slots_*recurrent_width+count_*recurrent_heads,
                    packet+2*recurrent_heads*block_tokens*recurrent_width,
                    accepted*recurrent_heads*sizeof(float));
        count_+=accepted;
        write_coefficients();
        pending_.writeback();
    }

    bool flushing() const { return flushing_; }

private:
    const Tensor &value(size_t slot) const {
        return cpu_materialization_?cpu_values_[slot]->io:values_[slot]->io;
    }

    void write_coefficients() {
        const auto *decays=static_cast<const float *>(pending_.io.pVirAddr)+2*recurrent_heads*slots_*recurrent_width;
        std::fill(coeff_.begin(),coeff_.end(),0);
        for (size_t h=0;h<recurrent_heads;++h) {
            const auto base=h*(slots_+1);
            float value=1;
            for (size_t pos=count_;pos>0;--pos) {
                coeff_[base+pos]=value;
                value*=decays[(pos-1)*recurrent_heads+h];
            }
            coeff_[base]=value;
        }
        std::memcpy(coefficients_.io.pVirAddr,coeff_.data(),coefficients_.io.nSize);
    }

    Layer &primary_;
    std::unique_ptr<Layer> append_;
    uint32_t key_bytes_,value_bytes_;
    CachedBuffer pending_,update_;
    Buffer coefficients_;
    size_t slots_;
    bool cpu_materialization_;
    std::array<std::unique_ptr<Buffer>,2> keys_,values_;
    std::array<std::unique_ptr<CachedBuffer>,2> cpu_values_;
    std::vector<float> coeff_;
    Tensor current_key_{};
    size_t key_slot_{},value_slot_{},count_{};
    bool flushing_{};
};

class Target {
public:
    Target(const fs::path &models, const fs::path &norm, const fs::path &arch, EmbeddingTable &embedding,
           const fs::path &append_models={})
        : embedding_(embedding), embeddings_(4*row_bytes), norm_(norm.string()),
          cpu_materialization_(std::getenv("Q35_CPU_GDN_FLUSH")!=nullptr) {
        std::ifstream file(arch);
        size_t h, mlp, vocab, ctx, count;
        if (!(file>>h>>mlp>>vocab>>ctx>>count) || h!=width || vocab!=vocabulary_size || ctx!=context || count!=24)
            throw std::runtime_error("Unsupported target architecture");
        for (size_t layer=0;layer<count;++layer) {
            std::string type;
            file>>type;
            if (type!="linear_attention" && type!="full_attention") throw std::runtime_error("Invalid layer type");
            linear_.push_back(type=="linear_attention");
            const auto filename="qwen3_5_text_t4_l"+std::to_string(layer)+".axmodel";
            const auto buffered=linear_.back() && !append_models.empty() && fs::is_regular_file(append_models/filename);
            const auto model_path=((buffered && cpu_materialization_?append_models:models)/filename).string();
            if (buffered) {
                layers_.push_back(std::make_unique<Layer>(model_path,0,
                                  std::initializer_list<std::string_view>{"K_cache","V_cache","V_update","V_coefficients"}));
                deferred_.push_back(std::make_unique<DeferredGdn>(*layers_.back(),append_models/filename,cpu_materialization_));
                ++buffered_layers_;
            } else {
                layers_.push_back(std::make_unique<Layer>(model_path));
                deferred_.push_back(nullptr);
            }
            snapshot_.emplace_back();
            if (linear_.back() && !buffered) {
                auto &m=*layers_.back();
                auto &entry=snapshot_.back();
                for (unsigned port=0;port<m.input_count();++port)
                    entry.lazy|=std::string_view(m.input_name(port))=="V_update";
                const auto k_bytes=m.input("K_cache").nSize*block_tokens;
                const auto v_bytes=m.input("V_cache").nSize*(entry.lazy?1:block_tokens);
                const auto reported_k=m.output("K_cache_out").nSize;
                const auto reported_v=m.output("V_cache_out").nSize;
                const bool swapped=entry.lazy && reported_k==v_bytes && reported_v==k_bytes;
                if (!swapped && (reported_k!=k_bytes || reported_v!=v_bytes))
                    throw std::runtime_error("Unexpected packed state geometry in layer "+std::to_string(layer));
                entry.allocate(m,0,"K_cache",k_bytes);
                entry.allocate(m,1,"V_cache",v_bytes);
                if (entry.lazy) {
                    if (m.input("V_update").nSize!=update_bytes || m.output("V_update_out").nSize!=update_bytes ||
                        m.input("V_coefficients").nSize!=coefficient_bytes)
                        throw std::runtime_error("Unexpected deferred GDN state geometry");
                    entry.allocate(m,2,"V_update",update_bytes);
                }
            }
        }
        if (!append_models.empty() && !buffered_layers_)
            throw std::runtime_error("No GDN append models in the selected directory");
        if (cpu_materialization_ && !buffered_layers_)
            throw std::runtime_error("CPU GDN materialization requires buffered layers");
    }

    void reset() {
        if (commit_job_.valid()) commit_job_.get();
        if (cpu_job_.valid()) cpu_job_.get();
        past_=0;
        for (size_t index=0;index<layers_.size();++index) {
            if (deferred_[index]) {
                deferred_[index]->reset();
                continue;
            }
            auto &layer=*layers_[index];
            for (auto name:{"K_cache","V_cache"}) {
                const auto &t=layer.input(name);
                std::memset(t.pVirAddr,0,t.nSize);
            }
            if (snapshot_[index].lazy) {
                const auto &update=layer.input("V_update");
                std::memset(update.pVirAddr,0,update.nSize);
                set_coefficients(layer,nullptr,0);
            }
        }
    }

    void schedule_materialization(size_t active) {
        if (!commit_job_.valid()) start_materialization(active);
    }

private:
    void start_materialization(size_t active) {
        if (!cpu_materialization_ || cpu_job_.valid()) return;
        bool needed=std::any_of(deferred_.begin(),deferred_.end(),
                               [active](const auto &layer) { return layer && layer->needs_flush(active); });
        if (!needed) return;
        cpu_job_=std::async(std::launch::async,[this,active] {
            const auto start=Clock::now();
            std::vector<float> scratch;
            for (auto &layer:deferred_)
                if (layer) layer->materialize_on_cpu(active,scratch);
            return vl_board::ms(Clock::now()-start);
        });
    }

public:
    const Tensor &forward(const std::vector<uint32_t> &tokens, const VisionPrompt *vision=nullptr) {
        if (commit_job_.valid()) commit_job_.get();
        if (tokens.empty() || tokens.size()>4 || past_+tokens.size()>context-4)
            throw std::runtime_error("Invalid target block");
        start_materialization(tokens.size());
        auto *data=static_cast<char *>(embeddings_.io.pVirAddr);
        for (size_t i=0;i<tokens.size();++i) {
            const auto *features = vision ? vision->embedding(past_+i) : nullptr;
            if (features) std::memcpy(data+i*row_bytes,features,row_bytes);
            else embedding_.read(tokens[i],data+i*row_bytes);
        }
        std::memset(data+tokens.size()*row_bytes,0,(4-tokens.size())*row_bytes);
        const Tensor *activation=&embeddings_.io;
        for (size_t i=0;i<layers_.size();++i) {
            auto &layer=deferred_[i]?deferred_[i]->prepare(tokens.size()):*layers_[i];
            layer.bind(layer.input("input"),*activation);
            fill_ports(layer,4,tokens.size(),past_,past_,linear_[i],vision);
            layer.run();
            activation=&layer.output("output");
        }
        norm_.bind(norm_.input("input"),*activation);
        norm_.run();
        valid_=tokens.size();
        return norm_.output("output");
    }

    void commit(size_t accepted,size_t next_block=0) {
        if (!accepted || accepted>valid_) throw std::runtime_error("Invalid verifier commit length");
        cpu_ms_=cpu_wait_ms_=0;
        if (cpu_job_.valid()) {
            const auto wait=Clock::now();
            cpu_ms_=cpu_job_.get();
            cpu_wait_ms_=vl_board::ms(Clock::now()-wait);
        }
        if (next_block>1) {
            commit_job_=std::async(std::launch::async,[this,accepted,next_block] {
                commit_caches(accepted);
                start_materialization(next_block);
            });
        } else {
            commit_caches(accepted);
        }
    }

    std::optional<bool> state_flush() const {
        for (const auto &layer:deferred_)
            if (layer) return layer->flushing();
        return std::nullopt;
    }

    size_t buffered_layers() const { return buffered_layers_; }
    double cpu_materialization_ms() const { return cpu_ms_; }
    double cpu_wait_ms() const { return cpu_wait_ms_; }

private:
    void commit_caches(size_t accepted) {
        for (size_t i=0;i<layers_.size();++i) {
            auto &layer=*layers_[i];
            if (linear_[i]) {
                if (deferred_[i]) {
                    deferred_[i]->commit(accepted);
                    continue;
                }
                auto &snapshot=snapshot_[i];
                if (snapshot.lazy) {
                    set_coefficients(layer,&layer.output("V_update_out"),accepted);
                    snapshot.store(layer,2,"V_update",0);
                }
                for (size_t slot=0;slot<2;++slot) {
                    const std::string name=slot==0 ? "K_cache" : "V_cache";
                    const auto row=snapshot.lazy && slot==1 ? 0 : accepted-1;
                    snapshot.store(layer,slot,name,row);
                }
            } else {
                store_kv(layer,layer.input("K_cache"),layer.input("V_cache"),4,accepted,past_);
            }
        }
        past_+=accepted;
        valid_=0;
    }

    static void set_coefficients(Layer &layer,const Tensor *packet,size_t accepted) {
        std::array<float,block_tokens*recurrent_heads> decay{};
        if (packet)
            std::memcpy(decay.data(),static_cast<const char *>(packet->pVirAddr)+packet->nSize-sizeof(decay),sizeof(decay));
        std::array<float,recurrent_heads*(block_tokens+1)> coefficients{};
        for (size_t h=0;h<recurrent_heads;++h) {
            const auto base=h*(block_tokens+1);
            float coefficient=1;
            for (size_t pos=accepted;pos>0;--pos) {
                coefficients[base+pos]=coefficient;
                coefficient*=decay[(pos-1)*recurrent_heads+h];
            }
            coefficients[base]=coefficient;
        }
        std::memcpy(layer.input("V_coefficients").pVirAddr,coefficients.data(),sizeof(coefficients));
    }

    struct SnapshotBuffers {
        void allocate(Layer &layer,size_t slot,const std::string &name,uint32_t size) {
            auto &port=layer.output(name+"_out");
            logical[slot]=size;
            owner[slot]=std::make_unique<Buffer>(std::max(size,port.nSize));
            alternate[slot]=owner[slot]->io;
            alternate[slot].nSize=port.nSize;
            // AXEngine can interchange the reported K/V sizes for otherwise valid deferred-state graphs.
            if (port.nSize<size) {
                primary[slot]=std::make_unique<Buffer>(size);
                layer.bind(port,primary[slot]->io,true);
            }
        }
        void store(Layer &layer,size_t slot,const std::string &name,size_t row) {
            auto &input=layer.input(name);
            auto &output=layer.output(name+"_out");
            auto view=output;
            view.nSize=logical[slot];
            layer.bind(input,subview(view,row*input.nSize,input.nSize));
            std::swap(output,alternate[slot]);
        }
        bool lazy=false;
        uint32_t logical[3]{};
        std::unique_ptr<Buffer> primary[3];
        std::unique_ptr<Buffer> owner[3];
        Tensor alternate[3]{};
    };
    EmbeddingTable &embedding_;
    Buffer embeddings_;
    Layer norm_;
    std::vector<std::unique_ptr<Layer>> layers_;
    std::vector<bool> linear_;
    std::vector<SnapshotBuffers> snapshot_;
    std::vector<std::unique_ptr<DeferredGdn>> deferred_;
    size_t past_{},valid_{},buffered_layers_{};
    bool cpu_materialization_{};
    double cpu_ms_{},cpu_wait_ms_{};
    std::future<double> cpu_job_;  // Join before the states on which it operates are destroyed.
    std::future<void> commit_job_;
};

using Hidden = std::vector<uint16_t>;
using DraftInput = std::pair<Hidden,uint32_t>;

Hidden read_hidden(const Tensor &hidden,size_t row) {
    const auto slice=subview(hidden,row*row_bytes,row_bytes);
    const auto *start=static_cast<const uint16_t *>(slice.pVirAddr);
    return Hidden(start,start+width);
}

class Draft {
public:
    Draft(const fs::path &models,EmbeddingTable &embedding,const fs::path &late_model={})
        : embedding_(embedding), p1_((models/"mtp_w4_t1.axmodel").string(),0,{"K_cache","V_cache"}),
          p4_((models/"mtp_w4_t4.axmodel").string(),0,{"K_cache","V_cache"}),
          keys_(p1_.input("K_cache").nSize), values_(p1_.input("V_cache").nSize) {
        if (!late_model.empty())
            late_=std::make_unique<Layer>(late_model.string(),0,std::initializer_list<std::string_view>{"K_cache","V_cache"});
        for (Layer *layer:{&p1_,&p4_,late_.get()}) {
            if (!layer) continue;
            layer->bind(layer->input("K_cache"),keys_.io,true);
            layer->bind(layer->input("V_cache"),values_.io,true);
        }
    }

    void reset() {
        past_=0;
        last_model_=nullptr;
        std::memset(keys_.io.pVirAddr,0,keys_.io.nSize);
        std::memset(values_.io.pVirAddr,0,values_.io.nSize);
    }
    size_t prefix() const { return past_; }
    void rollback(size_t prefix_length) {
        if (prefix_length>past_) throw std::runtime_error("Invalid MTP crop");
        for (const Tensor *cache:{&keys_.io,&values_.io}) {
            const size_t row=cache->nSize/(context-1);
            std::memset(static_cast<char *>(cache->pVirAddr)+prefix_length*row,0,(past_-prefix_length)*row);
        }
        past_=prefix_length;
    }

    Tensor append(const std::vector<DraftInput> &items,size_t depth=0,const VisionPrompt *vision=nullptr) {
        if (items.empty() || items.size()>4) throw std::runtime_error("Invalid MTP input block");
        Layer &model=items.size()==1 ? (depth && late_ ? *late_ : p1_) : p4_;
        const size_t rows=items.size()==1 ? 1 : 4;
        auto &h=model.input("target_hidden");
        auto &e=model.input("embedding");
        auto *hidden=static_cast<char *>(h.pVirAddr), *emb=static_cast<char *>(e.pVirAddr);
        if (h.nSize!=rows*row_bytes || e.nSize!=rows*row_bytes) throw std::runtime_error("Invalid MTP matrix shape");
        for (size_t i=0;i<items.size();++i) {
            if (items[i].first.size()!=width) throw std::runtime_error("Invalid draft hidden vector");
            std::memcpy(hidden+i*row_bytes,items[i].first.data(),row_bytes);
            const auto *features = vision ? vision->embedding(past_+1+i) : nullptr;
            if (features) std::memcpy(emb+i*row_bytes,features,row_bytes);
            else embedding_.read(items[i].second,emb+i*row_bytes);
        }
        std::memset(hidden+items.size()*row_bytes,0,(rows-items.size())*row_bytes);
        std::memset(emb+items.size()*row_bytes,0,(rows-items.size())*row_bytes);
        fill_ports(model,rows,items.size(),past_,past_+1,false,vision);
        model.run();
        store_kv(model,keys_.io,values_.io,rows,items.size(),past_);
        past_+=items.size();
        last_model_=&model;
        last_row_=items.size()-1;
        return subview(model.output("draft_hidden"),(items.size()-1)*row_bytes,row_bytes);
    }

    void bind_score_context(Layer &adapter) const {
        if (!last_model_) throw std::runtime_error("No native MTP inputs for score correction");
        adapter.bind(adapter.input("previous"),subview(last_model_->input("target_hidden"),last_row_*row_bytes,row_bytes));
        adapter.bind(adapter.input("anchor"),subview(last_model_->input("embedding"),last_row_*row_bytes,row_bytes));
    }

private:
    EmbeddingTable &embedding_;
    Layer p1_,p4_;
    std::unique_ptr<Layer> late_;
    Buffer keys_,values_;
    size_t past_{};
    Layer *last_model_{};
    size_t last_row_{};
};

std::optional<uint32_t> repeated_completion(const std::vector<uint32_t> &history) {
    for (size_t length=std::min<size_t>(8,history.size()/2);length>=3;--length) {
        std::optional<uint32_t> matching_token;
        for (size_t end=length;end<history.size();++end) {
            if (!std::equal(history.begin()+end-length,history.begin()+end,history.end()-length)) continue;
            if (matching_token && *matching_token!=history[end]) return std::nullopt;
            matching_token=history[end];
        }
        if (matching_token) return matching_token;
    }
    return std::nullopt;
}

size_t repeated_tail(const std::vector<uint32_t> &reply) {
    constexpr size_t min_cycle_tokens=18;
    for (size_t period=1;period<=reply.size()/2;++period) {
        const size_t copies=std::max<size_t>(2,(min_cycle_tokens+period-1)/period);
        if (copies*period>reply.size()) continue;
        const auto start=reply.end()-copies*period;
        if (std::equal(start,reply.end()-period,start+period)) return (copies-1)*period;
    }
    return 0;
}

SparsePenalties request_penalties(std::istream &channel,const std::string &name,
                                  const std::vector<uint32_t> &reply,const std::vector<uint32_t> &chain) {
    std::cout<<"{\"kind\":\"penalties\",\"case\":\""<<name<<"\",\"rows\":[";
    for (size_t row=0;row<chain.size();++row) {
        if (row) std::cout<<',';
        std::cout<<'[';
        bool comma=false;
        const auto emit=[&comma](uint32_t id) {
            if (comma) std::cout<<',';
            std::cout<<id;
            comma=true;
        };
        for (const auto id:reply) emit(id);
        for (size_t i=1;i<=row;++i) emit(chain[i]);
        std::cout<<']';
    }
    std::cout<<"]}"<<std::endl;
    std::string line, marker, response_name;
    size_t rows=0;
    if (!std::getline(channel,line)) throw std::runtime_error("Missing decoding penalty response");
    std::istringstream stream(line);
    if (!(stream>>marker>>response_name>>rows) || marker!="scores" || response_name!=name || rows!=chain.size())
        throw std::runtime_error("Invalid decoding penalty response");
    SparsePenalties result(rows);
    for (auto &row:result) {
        size_t count=0;
        if (!(stream>>count) || count>context) throw std::runtime_error("Invalid decoding penalty count");
        for (size_t i=0;i<count;++i) {
            uint32_t token=0;
            float penalty=0;
            if (!(stream>>token>>penalty) || token>=vocabulary_size || !std::isfinite(penalty)
                    || penalty<=0 || penalty>64 || !row.emplace(token,penalty).second)
                throw std::runtime_error("Invalid decoding penalty entry");
        }
    }
    std::string remaining;
    if (stream>>remaining) throw std::runtime_error("Unexpected decoding penalty fields");
    return result;
}

class DecodeTrace {
public:
    DecodeTrace(const fs::path &base,size_t prompt_length)
        : base_(base), prompt_length_(prompt_length), target_(base.string()+".target.bf16",std::ios::binary),
          draft_(base.string()+".draft.bf16",std::ios::binary), rounds_(base.string()+".rounds.jsonl") {
        if (!target_ || !draft_ || !rounds_) throw std::runtime_error("Cannot create decode trace");
    }

    void target(const Tensor &hidden,const std::vector<uint32_t> &inputs,size_t begin,size_t count) {
        target_.write(static_cast<const char *>(hidden.pVirAddr),count*row_bytes);
        tokens_.insert(tokens_.end(),inputs.begin()+begin,inputs.begin()+begin+count);
    }

    void draft(const Tensor &hidden) { draft_.write(static_cast<const char *>(hidden.pVirAddr),row_bytes); }

    void round(const std::vector<uint32_t> &proposal,const std::vector<uint32_t> &verified,size_t accepted) {
        rounds_<<"{\"position\":"<<tokens_.size()<<",\"draft_row\":"<<draft_row_<<",\"accepted\":"<<accepted
               <<",\"proposal\":";
        write_ids(rounds_,proposal);
        rounds_<<",\"verified\":";
        write_ids(rounds_,verified);
        rounds_<<"}\n";
        draft_row_+=proposal.size()-1;
    }

    void finish(uint32_t final_token) {
        target_.flush();
        draft_.flush();
        rounds_.flush();
        std::ofstream manifest(base_.string()+".json");
        manifest<<"{\"prompt_length\":"<<prompt_length_<<",\"hidden_width\":"<<width
                <<",\"target_rows\":"<<tokens_.size()<<",\"draft_rows\":"<<draft_row_<<",\"tokens\":";
        tokens_.push_back(final_token);
        write_ids(manifest,tokens_);
        manifest<<"}\n";
        if (!target_ || !draft_ || !rounds_ || !manifest) throw std::runtime_error("Incomplete decode trace");
    }

private:
    static void write_ids(std::ostream &stream,const std::vector<uint32_t> &ids) {
        stream<<'[';
        for (size_t i=0;i<ids.size();++i) {
            if (i) stream<<',';
            stream<<ids[i];
        }
        stream<<']';
    }

    fs::path base_;
    size_t prompt_length_,draft_row_{};
    std::ofstream target_,draft_,rounds_;
    std::vector<uint32_t> tokens_;
};

void run_prompt(const std::string &name, const std::vector<uint32_t> &tokens, size_t count,
                Target &target, Draft *draft, size_t draft_limit, Head &one, Head &four, Head &draft_head, Head *late_head,
                Layer *draft_adapter,const std::vector<uint32_t> &stop_ids,float presence_cost,bool stop_repeats,
                DecodeTrace *trace,std::istream *penalty_channel,const VisionPrompt *vision) {
    if (tokens.empty() || !count || tokens.size()+count>context-4) throw std::runtime_error("Prompt exceeds verifier context");
    const auto is_stop=[&stop_ids](uint32_t id) {
        return std::find(stop_ids.begin(),stop_ids.end(),id)!=stop_ids.end();
    };
    const auto ttft=Clock::now();
    target.reset();
    if (draft) draft->reset();
    std::vector<Hidden> prompt_states;
    uint32_t anchor=0;
    for (size_t i=0;i<tokens.size();i+=4) {
        const auto end=std::min(tokens.size(),i+4);
        const auto hidden=target.forward({tokens.begin()+i,tokens.begin()+end},vision);
        for (size_t j=0;j<end-i;++j) prompt_states.push_back(read_hidden(hidden,j));
        if (trace) trace->target(hidden,tokens,i,end-i);
        if (end==tokens.size()) anchor=one.score(subview(hidden,(end-i-1)*row_bytes,row_bytes),1)[0];
        target.commit(end-i);
    }
    if (draft) {
        for (size_t i=1;i<tokens.size();i+=4) {
            std::vector<DraftInput> block;
            for (size_t j=i;j<std::min(tokens.size(),i+4);++j) block.emplace_back(std::move(prompt_states[j-1]),tokens[j]);
            draft->append(block,0,vision);
        }
    }
    std::vector<DraftInput> pending{{std::move(prompt_states.back()),anchor}};
    const bool use_repetition=draft && std::getenv("Q35_DRAFT_REPETITION");
    const bool use_history=draft && (use_repetition || std::getenv("Q35_DRAFT_HISTORY"));
    const bool keep_draft_cache=draft && std::getenv("Q35_KEEP_DRAFT_CACHE");
    const bool overlap_commit=draft && std::getenv("Q35_PIPELINED_COMMIT");
    std::vector<uint32_t> history;
    if (use_history) {
        history=tokens;
        history.push_back(anchor);
    }
    const bool track_reply=presence_cost>0 || stop_repeats || penalty_channel;
    std::vector<uint32_t> reply;
    if (track_reply) reply.push_back(anchor);
    std::optional<size_t> keep_tokens;
    std::cout<<"{\"kind\":\"prompt\",\"case\":\""<<name<<"\",\"ttft_ms\":"<<vl_board::ms(Clock::now()-ttft)
             <<",\"id\":"<<anchor<<"}"<<std::endl;
    size_t emitted=1,total_drafted=0,total_accepted=0,penalized_scores=0;
    double total=0;
    while (emitted<count && !is_stop(anchor) && !keep_tokens) {
        const auto start=Clock::now();
        const auto proposals=draft ? std::min(draft_limit,count-emitted-1) : 0;
        target.schedule_materialization(proposals+1);
        std::vector<uint32_t> chain{anchor};
        std::vector<uint32_t> history_with_drafts;
        if (use_history) history_with_drafts=history;
        std::vector<uint32_t> speculative_reply;
        if (presence_cost>0) speculative_reply=reply;
        size_t committed_draft=0;
        double draft_compute=0;
        for (size_t i=0;i<proposals;++i) {
            const auto begin=Clock::now();
            auto hidden=draft->append(pending,i,vision);
            if (trace) trace->draft(hidden);
            draft_compute+=vl_board::ms(Clock::now()-begin);
            if (i==0) committed_draft=draft->prefix();
            const auto hint=use_repetition?repeated_completion(history_with_drafts):std::nullopt;
            auto &head=i && late_head?*late_head:draft_head;
            auto scoring_state=hidden;
            if (i==0 && draft_adapter) {
                draft_adapter->bind(draft_adapter->input("input"),hidden);
                if (draft_adapter->input_count()==3) draft->bind_score_context(*draft_adapter);
                draft_adapter->run();
                scoring_state=draft_adapter->output("output");
            }
            const ScorePenalty penalty{speculative_reply,speculative_reply.size(),presence_cost};
            auto prediction=head.score(scoring_state,1,use_history?&history_with_drafts:nullptr,hint,
                                       presence_cost>0?&penalty:nullptr)[0];
            if (use_history) history_with_drafts.push_back(prediction);
            if (presence_cost>0) speculative_reply.push_back(prediction);
            chain.push_back(prediction);
            pending={{read_hidden(hidden,0),prediction}};
        }
        if (proposals && !keep_draft_cache) draft->rollback(committed_draft);
        const auto draft_done=Clock::now();
        auto result=target.forward(chain,vision);
        const auto verify_body_done=Clock::now();
        // The verifier scores each draft against the policy for that row's exact prefix.
        SparsePenalties adjustments;
        if (penalty_channel) adjustments=request_penalties(*penalty_channel,name,reply,chain);
        const ScorePenalty penalty{speculative_reply,reply.size(),presence_cost,
                                    penalty_channel?&adjustments:nullptr,&penalized_scores};
        const auto result_tokens=four.score(result,chain.size(),nullptr,std::nullopt,
                                            presence_cost>0||penalty_channel?&penalty:nullptr);
        size_t accepted=0;
        while (accepted<proposals && result_tokens[accepted]==chain[accepted+1]) ++accepted;
        for (size_t i=0;i<accepted;++i) {
            if (is_stop(chain[i+1])) {
                accepted=i;
                break;
            }
        }
        if (track_reply) {
            for (size_t i=0;i<=accepted;++i) {
                const auto id=result_tokens[i];
                if (is_stop(id)) break;
                reply.push_back(id);
                const auto repeated=stop_repeats?repeated_tail(reply):0;
                if (repeated) {
                    keep_tokens=reply.size()-repeated;
                    accepted=i;
                    break;
                }
            }
        }
        if (trace) {
            trace->round(chain,result_tokens,accepted);
            trace->target(result,chain,0,accepted+1);
        }
        size_t already_cached=0;
        if (proposals && keep_draft_cache) {
            // The last proposed token has not yet gone through the draft.
            already_cached=std::min(accepted,proposals-1);
            draft->rollback(committed_draft+already_cached);
        }
        const auto remaining=count-emitted-accepted-1;
        const size_t next_block=overlap_commit && !keep_tokens && !is_stop(result_tokens[accepted])
                                ?std::min(draft_limit+1,remaining):0;
        target.commit(accepted+1,next_block);
        anchor=result_tokens[accepted];
        if (use_history) {
            history.insert(history.end(),chain.begin()+1,chain.begin()+accepted+1);
            history.push_back(anchor);
        }
        pending.clear();
        for (size_t i=already_cached;i<accepted;++i) pending.emplace_back(read_hidden(result,i),chain[i+1]);
        pending.emplace_back(read_hidden(result,accepted),anchor);
        const auto end=Clock::now();
        const auto added=accepted+1;
        const auto elapsed=vl_board::ms(end-start);
        emitted+=added;
        total_drafted+=proposals;
        total_accepted+=accepted;
        total+=elapsed;
        std::cout<<"{\"kind\":\"round\",\"case\":\""<<name<<"\",\"drafts\":"<<proposals
                 <<",\"accepted\":"<<accepted<<",\"emitted\":"<<added<<",\"ms\":"<<elapsed
                 <<",\"draft_ms\":"<<vl_board::ms(draft_done-start)<<",\"verify_ms\":"<<vl_board::ms(end-draft_done)
                 <<",\"draft_body_ms\":"<<draft_compute<<",\"verify_body_ms\":"<<vl_board::ms(verify_body_done-draft_done);
        if (const auto flush=target.state_flush())
            std::cout<<",\"gdn_flush\":"<<(*flush?"true":"false");
        if (target.cpu_materialization_ms())
            std::cout<<",\"gdn_cpu_ms\":"<<target.cpu_materialization_ms()<<",\"gdn_cpu_wait_ms\":"<<target.cpu_wait_ms();
        std::cout<<",\"ids\":[";
        for (size_t i=0;i<accepted;++i) std::cout<<chain[i+1]<<',';
        std::cout<<anchor<<"]}"<<std::endl;
    }
    std::cout<<"{\"kind\":\"summary\",\"case\":\""<<name<<"\",\"new_tokens\":"<<emitted
             <<",\"total_drafted\":"<<total_drafted<<",\"total_accepted\":"<<total_accepted
             <<",\"decode_ms\":"<<total<<",\"tokens_per_second\":"<<(total>0 ? ((emitted-1)*1000.)/total : 0.)
             <<",\"finish_reason\":\""<<(keep_tokens?"repeat":is_stop(anchor)?"stop":"length")<<'"';
    if (keep_tokens) std::cout<<",\"keep_tokens\":"<<*keep_tokens;
    if (penalty_channel) std::cout<<",\"penalized_scores\":"<<penalized_scores;
    std::cout<<"}"<<std::endl;
    if (trace) trace->finish(anchor);
}

int main(int argc,char **argv) {
    try {
        if (argc<5 || argc>8) throw std::runtime_error("Usage: spec_runner ROOT TARGET_DIR HEAD_DIR CASES [DRAFT_DIR [DRAFT_HEAD_DIR [DRAFT_SHORTLIST]]]");
        size_t draft_limit=block_tokens-1;
        if (const auto *value=std::getenv("Q35_DRAFTS")) {
            if (std::string_view(value)=="1") draft_limit=1;
            else if (std::string_view(value)=="2") draft_limit=2;
            else if (std::string_view(value)!="3") throw std::runtime_error("Q35_DRAFTS must be 1, 2, or 3");
        }
        std::vector<uint32_t> stop_ids;
        if (const auto *value=std::getenv("Q35_STOP_TOKENS")) {
            const auto parent=getppid();
            if (parent==1 || prctl(PR_SET_PDEATHSIG,SIGTERM)!=0 || getppid()!=parent)
                throw std::runtime_error("Could not attach to the chat process");
            std::istringstream stop_stream(value);
            for (uint32_t id;stop_stream>>id;) {
                if (id>=vocabulary_size) throw std::runtime_error("Stop token out of range");
                stop_ids.push_back(id);
            }
            if (!stop_stream.eof() || stop_ids.empty()) throw std::runtime_error("Invalid stop tokens");
        }
        const auto *penalty_option=std::getenv("Q35_PRESENCE_PENALTY");
        const float presence_cost=penalty_option?std::stof(penalty_option):0.f;
        if (!std::isfinite(presence_cost) || presence_cost<0) throw std::runtime_error("Invalid presence penalty");
        const bool stop_repeats=std::getenv("Q35_STOP_REPEATS")!=nullptr;
        const bool structure_profile=std::getenv("Q35_STRUCTURE_PROFILE")!=nullptr;
        if (structure_profile && (stop_repeats || presence_cost>0 || std::string_view(argv[4])!="/dev/stdin"))
            throw std::runtime_error("Structure profile requires the chat protocol and its own score policy");
        const fs::path root=argv[1], td=argv[2], hd=argv[3];
        vl_board::Device device;
        const auto start=Clock::now();
        EmbeddingTable embedding(root/"weights/embedding.bf16");
        const auto *append=std::getenv("Q35_GDN_APPEND_DIR");
        Target target(td,hd/"target_norm_t4.axmodel",root/"weights/architecture.txt",embedding,
                      append?fs::path(append):fs::path());
        const auto *count_option=std::getenv("Q35_TARGET_CANDIDATES");
        const size_t primary_candidates=count_option?std::stoul(count_option):(std::getenv("Q35_TARGET32")?32:candidate_count);
        Head one(hd,1,embedding),four(hd,4,embedding,primary_candidates,primary_candidates);
        std::unique_ptr<Draft> draft;
        if (argc>=6) {
            const char *late=std::getenv("Q35_LATE_DRAFT_MODEL");
            draft=std::make_unique<Draft>(argv[5],embedding,late?fs::path(late):fs::path());
        }
        std::unique_ptr<Head> separate;
        const size_t draft_candidates=argc==8?std::stoul(argv[7]):candidate_count;
        if (argc>=7) separate=std::make_unique<Head>(argv[6],1,embedding,draft_candidates);
        std::unique_ptr<Head> late_head;
        if (const auto *late=std::getenv("Q35_LATE_HEAD_DIR")) {
            const auto *shortlist=std::getenv("Q35_LATE_DRAFT_SHORTLIST");
            const auto *rerank=std::getenv("Q35_LATE_DRAFT_RERANK");
            late_head=std::make_unique<Head>(late,1,embedding,
                                            shortlist?std::stoul(shortlist):draft_candidates,
                                            rerank?std::stoul(rerank):candidate_count);
        }
        std::unique_ptr<Layer> draft_adapter;
        if (const auto *adapter=std::getenv("Q35_DRAFT_SCORE_ADAPTER"))
            draft_adapter=std::make_unique<Layer>(adapter);
        std::cout<<"{\"kind\":\"loaded\",\"ms\":"<<vl_board::ms(Clock::now()-start)
                 <<",\"gdn_buffered_layers\":"<<target.buffered_layers()
                 <<",\"draft_limit\":"<<(draft?draft_limit:0)<<"}"<<std::endl;
        std::ifstream cases(argv[4]);
        if (!cases) throw std::runtime_error("Cannot open test cases");
        fs::path trace_dir;
        if (const char *dir=std::getenv("Q35_TRACE_DIR")) {
            trace_dir=dir;
            fs::create_directories(trace_dir);
        }
        const auto *vision_dir=std::getenv("Q35_MEDIA_DIR");
        for (std::string line;std::getline(cases,line);) {
            if (line.empty()) continue;
            std::istringstream stream(line);
            std::string name;
            size_t count;
            if (!(stream>>name>>count) || name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") != std::string::npos)
                throw std::runtime_error("Invalid case name or token count");
            std::vector<uint32_t> tokens;
            for (uint32_t token;stream>>token;) tokens.push_back(token);
            if (!stream.eof()) throw std::runtime_error("Invalid input token IDs");
            std::unique_ptr<DecodeTrace> trace;
            if (!trace_dir.empty()) trace=std::make_unique<DecodeTrace>(trace_dir/name,tokens.size());
            std::unique_ptr<VisionPrompt> vision;
            if (vision_dir) {
                const auto path=fs::path(vision_dir)/(name+".vision");
                if (fs::is_regular_file(path)) vision=std::make_unique<VisionPrompt>(path,tokens);
            }
            run_prompt(name,tokens,count,target,draft.get(),draft_limit,one,four,separate?*separate:one,late_head.get(),
                       draft_adapter.get(),stop_ids,presence_cost,stop_repeats,trace.get(),structure_profile?&cases:nullptr,
                       vision.get());
        }
        one.report_timing("t1");
        four.report_timing("verifier");
        if (separate) separate->report_timing("draft");
        if (late_head) late_head->report_timing("late_draft");
        return 0;
    } catch(const std::exception &error) {
        std::cerr<<error.what()<<'\n';
        return 1;
    }
}
