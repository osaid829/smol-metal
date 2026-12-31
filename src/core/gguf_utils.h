// Clean GGUF metadata utilities & lazy SSD row reader (token_embd + Qwen4 20.5B Engram/PLE table).
#pragma once

#include "ggml.h"
#include "gguf.h"

#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <memory>
#include <limits>
#include <cstdio>

namespace smol {

struct TensorInfo {
    std::string name;
    ggml_type   type = GGML_TYPE_F32;
    int64_t     ne[4] = {1, 1, 1, 1};
    uint64_t    file_off = 0; // byte offset in GGUF file
    size_t      nbytes = 0;
    size_t      row_bytes = 0;
    size_t      buf_off = 0;  // offset inside resident Metal buffer (if resident)
    bool        resident = false;
    size_t shard_idx = 0; // owning file for split GGUF tensors

    bool ok() const { return nbytes > 0; }
};

// Each shard owns its metadata and file descriptors; the file view below owns
// the shard objects. Keeping them separate avoids double-closing descriptors.
struct GGUFShard {
    gguf_context * ctx = nullptr;
    ggml_context * meta = nullptr;
    uint64_t       data_off = 0;
    int            fd_nocache = -1;
    int            fd_cached = -1;

    GGUFShard() = default;
    GGUFShard(const GGUFShard &) = delete;
    GGUFShard & operator=(const GGUFShard &) = delete;
    ~GGUFShard() {
        if (meta) ggml_free(meta);
        if (ctx) gguf_free(ctx);
        if (fd_nocache >= 0) close(fd_nocache);
        if (fd_cached >= 0) close(fd_cached);
    }

    bool open(const std::string & path, std::string & err) {
        gguf_init_params gp = { /*no_alloc=*/true, &meta };
        ctx = gguf_init_from_file(path.c_str(), gp);
        if (!ctx) { err = "failed to parse GGUF: " + path; return false; }
        data_off = gguf_get_data_offset(ctx);
        fd_nocache = ::open(path.c_str(), O_RDONLY);
        fd_cached = ::open(path.c_str(), O_RDONLY);
        if (fd_nocache < 0 || fd_cached < 0) {
            err = "failed to open GGUF file descriptor: " + path;
            return false;
        }
#if defined(F_NOCACHE)
        fcntl(fd_nocache, F_NOCACHE, 1);
#endif
        return true;
    }
};

struct GGUFFile {
    // Non-owning single-file aliases for existing inference callers.
    // For split files, raw file descriptor aliases remain invalid; use the
    // owning shard from TensorInfo instead. Metadata always comes from shard 0.
    gguf_context * ctx = nullptr;
    ggml_context * meta = nullptr;
    uint64_t       data_off = 0;
    int            fd_nocache = -1;
    int            fd_cached = -1;
    std::unordered_map<std::string, TensorInfo> tensors;
    std::vector<std::unique_ptr<GGUFShard>> shards;

    GGUFFile() = default;
    GGUFFile(const GGUFFile &) = delete;
    GGUFFile & operator=(const GGUFFile &) = delete;

    void clear() {
        ctx = nullptr; meta = nullptr; data_off = 0;
        fd_nocache = fd_cached = -1;
        tensors.clear();
        shards.clear();
    }

    size_t num_shards() const { return shards.size(); }
    bool is_split() const { return shards.size() > 1; }
    const GGUFShard * get_shard(const TensorInfo & ti) const {
        return ti.shard_idx < shards.size() ? shards[ti.shard_idx].get() : nullptr;
    }

    // Match the standard llama.cpp filename suffix exactly; a normal filename
    // (including spaces, percent signs or "-of-" elsewhere) stays a single file.
    bool open_split_or_single(const std::string & path, std::string & err) {
        constexpr size_t suffix_len = 20; // -00001-of-00002.gguf
        if (path.size() < suffix_len) return open(path, err);
        const size_t pos = path.size() - suffix_len;
        if (path[pos] != '-' || path.compare(pos + 6, 4, "-of-") != 0 ||
            path.compare(pos + 15, 5, ".gguf") != 0) return open(path, err);
        const auto digits = [&](size_t offset) {
            int n = 0;
            for (size_t i = 0; i < 5; ++i) {
                const char c = path[offset + i];
                if (c < '0' || c > '9') return -1;
                n = n * 10 + c - '0';
            }
            return n;
        };
        const int index = digits(pos + 1), count = digits(pos + 10);
        if (index < 0 || count < 0) return open(path, err);
        if (count < 1 || index < 1 || index > count) {
            clear(); err = "invalid split GGUF filename: " + path; return false;
        }
        std::vector<std::string> paths;
        paths.reserve(static_cast<size_t>(count));
        for (int i = 1; i <= count; ++i) {
            char suffix[32];
            std::snprintf(suffix, sizeof(suffix), "-%05d-of-%05d.gguf", i, count);
            paths.push_back(path.substr(0, pos) + suffix);
        }
        return open_shards(paths, err);
    }

    // Existing engine entry point intentionally does not discover shards;
    // introducing the reader/inspector must not enable unqualified inference.
    bool open(const std::string & path, std::string & err) {
        return open_shards({path}, err);
    }

    static bool integer_kv(const gguf_context * gc, int64_t key, int64_t & value) {
        switch (gguf_get_kv_type(gc, key)) {
            case GGUF_TYPE_UINT16: value = gguf_get_val_u16(gc, key); return true;
            case GGUF_TYPE_INT16:  value = gguf_get_val_i16(gc, key); return true;
            case GGUF_TYPE_UINT32: value = gguf_get_val_u32(gc, key); return true;
            case GGUF_TYPE_INT32:  value = gguf_get_val_i32(gc, key); return true;
            default: return false;
        }
    }

    bool open_shards(const std::vector<std::string> & paths, std::string & err) {
        clear();
        err.clear();
        const auto fail = [&](const std::string & message) {
            err = message; clear(); return false;
        };
        if (paths.empty()) return fail("no GGUF shards provided");
        int64_t declared_tensor_count = -1;
        for (size_t si = 0; si < paths.size(); ++si) {
            auto sh = std::make_unique<GGUFShard>();
            if (!sh->open(paths[si], err)) { clear(); return false; }
            bool has_index = false, has_count = false;
            const char * keys[] = {"split.no", "split.count", "split.shard_index", "split.shard_count"};
            for (size_t k = 0; k < 4; ++k) {
                const int64_t id = gguf_find_key(sh->ctx, keys[k]);
                if (id < 0) continue;
                int64_t value = 0;
                const int64_t expected = static_cast<int64_t>(k % 2 == 0 ? si : paths.size());
                if (!integer_kv(sh->ctx, id, value) || value != expected)
                    return fail("shard metadata mismatch for " + std::string(keys[k]) + ": " + paths[si]);
                if (k % 2 == 0) has_index = true; else has_count = true;
            }
            if (paths.size() > 1 && (!has_index || !has_count))
                return fail("missing split index/count metadata: " + paths[si]);
            const int64_t total_key = gguf_find_key(sh->ctx, "split.tensors.count");
            if (total_key >= 0) {
                int64_t count = 0;
                if (!integer_kv(sh->ctx, total_key, count) || count < 0 ||
                    (declared_tensor_count >= 0 && count != declared_tensor_count))
                    return fail("split tensor count mismatch: " + paths[si]);
                declared_tensor_count = count;
            }
            // Later shards may omit general metadata, but cannot contradict it.
            if (si > 0) {
                const auto * first = shards[0]->ctx;
                const int64_t a = gguf_find_key(first, "general.architecture");
                const int64_t b = gguf_find_key(sh->ctx, "general.architecture");
                if (b >= 0 && (a < 0 || gguf_get_kv_type(first, a) != GGUF_TYPE_STRING ||
                              gguf_get_kv_type(sh->ctx, b) != GGUF_TYPE_STRING ||
                              std::strcmp(gguf_get_val_str(first, a), gguf_get_val_str(sh->ctx, b)) != 0))
                    return fail("architecture mismatch: " + paths[si]);
                const int64_t qa = gguf_find_key(first, "general.quantization_version");
                const int64_t qb = gguf_find_key(sh->ctx, "general.quantization_version");
                int64_t va = 0, vb = 0;
                if (qa >= 0 && qb >= 0 &&
                    (!integer_kv(first, qa, va) || !integer_kv(sh->ctx, qb, vb) || va != vb))
                    return fail("quantization version mismatch: " + paths[si]);
            }
            const int64_t nt = gguf_get_n_tensors(sh->ctx);
            for (int64_t i = 0; i < nt; ++i) {
                const char * name = gguf_get_tensor_name(sh->ctx, i);
                ggml_tensor * t = ggml_get_tensor(sh->meta, name);
                if (!t) return fail("missing tensor metadata: " + std::string(name));
                TensorInfo ti;
                ti.name = name;
                ti.type = t->type;
                for (int d = 0; d < 4; ++d) ti.ne[d] = t->ne[d];
                const uint64_t off = gguf_get_tensor_offset(sh->ctx, i);
                if (off > UINT64_MAX - sh->data_off) return fail("tensor offset overflow: " + ti.name);
                ti.file_off = sh->data_off + off;
                ti.nbytes = ggml_nbytes(t);
                ti.row_bytes = ggml_row_size(t->type, t->ne[0]);
                ti.shard_idx = si;
                if (!tensors.emplace(ti.name, ti).second)
                    return fail("duplicate tensor name: " + ti.name);
            }
            shards.push_back(std::move(sh));
        }
        if (declared_tensor_count >= 0 && static_cast<uint64_t>(declared_tensor_count) != tensors.size())
            return fail("split tensor count does not match discovered tensors");
        ctx = shards[0]->ctx;
        if (!is_split()) {
            meta = shards[0]->meta;
            data_off = shards[0]->data_off;
            fd_nocache = shards[0]->fd_nocache;
            fd_cached = shards[0]->fd_cached;
        }
        return true;
    }

    // Bounded read from the tensor's actual owning shard.
    size_t read_tensor_raw(const TensorInfo & ti, uint64_t offset, void * dst, size_t len) const {
        const auto * sh = get_shard(ti);
        if (!sh || offset > ti.nbytes || len > ti.nbytes - offset ||
            offset > UINT64_MAX - ti.file_off ||
            ti.file_off + offset > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) ||
            len > static_cast<size_t>(std::numeric_limits<ssize_t>::max())) return 0;
        const uint64_t absolute = ti.file_off + offset;
        if (len > static_cast<uint64_t>(std::numeric_limits<off_t>::max()) - absolute) return 0;
        const ssize_t n = pread(sh->fd_nocache, dst, len, static_cast<off_t>(absolute));
        return n == static_cast<ssize_t>(len) ? len : 0;
    }

    const TensorInfo * find(const std::string & name) const {
        auto it = tensors.find(name);
        return it != tensors.end() ? &it->second : nullptr;
    }

    std::string get_str(const std::string & key, const std::string & def = "") const {
        if (!ctx) return def;
        int64_t id = gguf_find_key(ctx, key.c_str());
        return id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_STRING ? std::string(gguf_get_val_str(ctx, id)) : def;
    }

    uint32_t get_u32(const std::string & key, uint32_t def = 0) const {
        if (!ctx) return def;
        int64_t id = gguf_find_key(ctx, key.c_str());
        if (id < 0) return def;
        switch (gguf_get_kv_type(ctx, id)) {
            case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
            case GGUF_TYPE_INT32:  return (uint32_t) gguf_get_val_i32(ctx, id);
            case GGUF_TYPE_UINT64: return (uint32_t) gguf_get_val_u64(ctx, id);
            default:               return def;
        }
    }

    float get_f32(const std::string & key, float def = 0.0f) const {
        if (!ctx) return def;
        int64_t id = gguf_find_key(ctx, key.c_str());
        return id >= 0 && gguf_get_kv_type(ctx, id) == GGUF_TYPE_FLOAT32 ? gguf_get_val_f32(ctx, id) : def;
    }

    std::vector<uint32_t> get_u32_arr(const std::string & key) const {
        std::vector<uint32_t> out;
        if (!ctx) return out;
        int64_t id = gguf_find_key(ctx, key.c_str());
        if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) return out;
        const size_t n = gguf_get_arr_n(ctx, id);
        const gguf_type et = gguf_get_arr_type(ctx, id);
        const void * d = gguf_get_arr_data(ctx, id);
        out.resize(n);
        if (et == GGUF_TYPE_UINT32) {
            memcpy(out.data(), d, n * sizeof(uint32_t));
        } else if (et == GGUF_TYPE_INT32) {
            const int32_t * p = (const int32_t *) d;
            for (size_t i = 0; i < n; ++i) out[i] = (uint32_t) p[i];
        } else if (et == GGUF_TYPE_UINT64) {
            const uint64_t * p = (const uint64_t *) d;
            for (size_t i = 0; i < n; ++i) out[i] = (uint32_t) p[i];
        }
        return out;
    }

    std::vector<uint64_t> get_u64_arr(const std::string & key) const {
        std::vector<uint64_t> out;
        if (!ctx) return out;
        int64_t id = gguf_find_key(ctx, key.c_str());
        if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) return out;
        const size_t n = gguf_get_arr_n(ctx, id);
        const gguf_type et = gguf_get_arr_type(ctx, id);
        const void * d = gguf_get_arr_data(ctx, id);
        out.resize(n);
        if (et == GGUF_TYPE_UINT64) {
            memcpy(out.data(), d, n * sizeof(uint64_t));
        } else if (et == GGUF_TYPE_INT64) {
            const int64_t * p = (const int64_t *) d;
            for (size_t i = 0; i < n; ++i) out[i] = (uint64_t) p[i];
        } else if (et == GGUF_TYPE_UINT32) {
            const uint32_t * p = (const uint32_t *) d;
            for (size_t i = 0; i < n; ++i) out[i] = (uint64_t) p[i];
        }
        return out;
    }

    // Lazy SSD row reader + dequantizer to FP32 (for token_embd and Qwen4's 20.5B Engram/PLE table!).
    bool read_rows_f32(const TensorInfo & ti, const int32_t * row_ids, int n_rows,
                       float * dst_f32, float scale = 1.0f, uint64_t * bytes_out = nullptr) const {
        const auto * sh = get_shard(ti);
        if (!sh || n_rows < 0) return false;
        const int64_t row_elems = ti.ne[0];
        const size_t  rb = ti.row_bytes;
        std::vector<uint8_t> raw(rb);
        const auto to_f = ggml_get_type_traits(ti.type)->to_float;
        for (int i = 0; i < n_rows; ++i) {
            int64_t r = row_ids[i];
            if (r < 0 || r >= ti.ne[1]) r = 0;
            const off_t off = (off_t) (ti.file_off + (uint64_t) r * rb);
            if (pread(sh->fd_cached, raw.data(), rb, off) != (ssize_t) rb) return false;
            float * out = dst_f32 + (size_t) i * (size_t) row_elems;
            if (ti.type == GGML_TYPE_F32) memcpy(out, raw.data(), rb);
            else if (to_f)                to_f(raw.data(), out, row_elems);
            else                          memset(out, 0, (size_t) row_elems * sizeof(float));
            if (scale != 1.0f) {
                for (int64_t c = 0; c < row_elems; ++c) out[c] *= scale;
            }
            if (bytes_out) *bytes_out += rb;
        }
        return true;
    }

    // Parallel lazy SSD row reader + dequantizer to FP32 (for Qwen4's 16-head Engram/PLE table!).
    template <typename PoolT>
    bool read_rows_f32_parallel(PoolT & pool, const TensorInfo & ti, const int32_t * row_ids, int n_rows,
                                float * dst_f32, float scale = 1.0f, uint64_t * bytes_out = nullptr) const {
        if (n_rows <= 2) return read_rows_f32(ti, row_ids, n_rows, dst_f32, scale, bytes_out);
        const auto * sh = get_shard(ti);
        if (!sh || n_rows < 0) return false;
        const int64_t row_elems = ti.ne[0];
        const size_t  rb = ti.row_bytes;
        std::vector<uint8_t> raw((size_t) n_rows * rb);
        std::vector<typename PoolT::Job> jobs;
        jobs.reserve((size_t) n_rows);
        for (int i = 0; i < n_rows; ++i) {
            int64_t r = row_ids[i];
            if (r < 0 || r >= ti.ne[1]) r = 0;
            jobs.push_back({sh->fd_cached, ti.file_off + (uint64_t) r * rb, rb, raw.data() + (size_t) i * rb, nullptr});
        }
        if (!pool.run_all(jobs)) return false;
        const auto to_f = ggml_get_type_traits(ti.type)->to_float;
        for (int i = 0; i < n_rows; ++i) {
            const uint8_t * src = raw.data() + (size_t) i * rb;
            float * out = dst_f32 + (size_t) i * (size_t) row_elems;
            if (ti.type == GGML_TYPE_F32) memcpy(out, src, rb);
            else if (to_f)                to_f(src, out, row_elems);
            else                          memset(out, 0, (size_t) row_elems * sizeof(float));
            if (scale != 1.0f) {
                for (int64_t c = 0; c < row_elems; ++c) out[c] *= scale;
            }
        }
        if (bytes_out) *bytes_out += (uint64_t) n_rows * rb;
        return true;
    }
};

} // namespace smol
