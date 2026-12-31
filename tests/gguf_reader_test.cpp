#include "core/gguf_utils.h"
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

// Small fixtures with distinct tensor names and values; no model weights needed.
static bool write_fixture(const std::string & path, int index, int count,
                          const char * tensor, const char * arch = "qwen4exp",
                          bool legacy = false, int quantization_version = 2, int declared_tensors = 2) {
    ggml_init_params params{1024 * 1024, nullptr, false};
    auto * g = ggml_init(params);
    if (!g) return false;
    auto * t = ggml_new_tensor_2d(g, GGML_TYPE_F32, 4, 2);
    ggml_set_name(t, tensor);
    for (int i = 0; i < 8; ++i) static_cast<float *>(t->data)[i] = float(i + 10 * index);
    auto * f = gguf_init_empty();
    gguf_set_val_str(f, "general.architecture", arch);
    if (index == 0) gguf_set_val_str(f, "general.name", "split-fixture");
    if (legacy) {
        gguf_set_val_i32(f, "split.shard_index", index);
        gguf_set_val_i32(f, "split.shard_count", count);
        gguf_set_val_i32(f, "general.quantization_version", quantization_version);
    } else if (count > 1) {
        gguf_set_val_u16(f, "split.no", index);
        gguf_set_val_u16(f, "split.count", count);
        gguf_set_val_i32(f, "split.tensors.count", declared_tensors);
        gguf_set_val_u32(f, "general.quantization_version", quantization_version);
    }
    gguf_add_tensor(f, t);
    const bool ok = gguf_write_to_file(f, path.c_str(), false);
    gguf_free(f); ggml_free(g);
    return ok;
}

// Small synchronous job runner with the same contract as IOPool. Tests that
// the parallel helper routes each read to the tensor's actual shard.
struct TestReadPool {
    struct Job { int fd; uint64_t off; size_t bytes; uint8_t * dst; void * opaque; };
    bool run_all(const std::vector<Job> & jobs) {
        for (const auto & j : jobs)
            if (pread(j.fd, j.dst, j.bytes, static_cast<off_t>(j.off)) != static_cast<ssize_t>(j.bytes))
                return false;
        return true;
    }
};

static bool check(bool ok, const char * name) {
    std::printf("%s: %s\n", ok ? "PASS" : "FAIL", name);
    return ok;
}

// Run the real inspector entry point and capture stdout without shell quoting.
static bool inspect(const char * exe, const std::string & model,
                    bool expect_ok, const std::string & needle) {
    int fds[2];
    if (pipe(fds) != 0) return false;
    const pid_t pid = fork();
    if (pid < 0) { close(fds[0]); close(fds[1]); return false; }
    if (pid == 0) {
        close(fds[0]);
        if (dup2(fds[1], STDOUT_FILENO) < 0 || dup2(fds[1], STDERR_FILENO) < 0) _exit(126);
        close(fds[1]);
        execl(exe, exe, model.c_str(), static_cast<char *>(nullptr));
        _exit(127);
    }
    close(fds[1]);
    std::string output;
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof(buf))) > 0) output.append(buf, static_cast<size_t>(n));
    close(fds[0]);
    int status = 0;
    if (waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) return false;
    std::printf("%s", output.c_str());
    return ((WEXITSTATUS(status) == 0) == expect_ok) && output.find(needle) != std::string::npos;
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    char dir[] = "/tmp/smol-reader-test-XXXXXX";
    if (!mkdtemp(dir)) return 2;
    struct Cleanup {
        const char *dir;
        ~Cleanup() { std::error_code ec; std::filesystem::remove_all(dir, ec); }
    } cleanup{dir};
    const auto path = [&](const char * name) { return std::string(dir) + "/" + name; };
    const auto a = path("model%-00001-of-00002.gguf");
    const auto b = path("model%-00002-of-00002.gguf");
    const auto single = path("my-of-model.gguf");
    const auto missing = path("missing.gguf");
    if (!check(write_fixture(a,0,2,"resident") && write_fixture(b,1,2,"expert") &&
               write_fixture(single,0,1,"resident"), "fixtures")) return 1;

    smol::GGUFFile f;
    std::string err;
    if (!check(!f.open_shards({a,missing},err) && f.shards.empty() && f.tensors.empty() &&
               f.fd_cached == -1 && !f.ctx, "missing shard cleans up")) return 1;
    if (!check(f.open_split_or_single(b,err) && f.num_shards() == 2 && f.tensors.size() == 2 &&
               f.get_str("general.name") == "split-fixture" && f.fd_cached == -1,
               "discover from second shard; shard zero metadata; no unsafe fd alias")) return 1;
    const auto * t = f.find("expert");
    float row[4]{};
    int32_t r = 1;
    if (!check(t && t->shard_idx == 1 && f.read_rows_f32(*t,&r,1,row) &&
               row[0] == 14 && row[1] == 15 && row[2] == 16 && row[3] == 17,
               "shard-owned row read")) return 1;
    TestReadPool pool;
    const int32_t rows[]{0,1,-1};
    float parallel[12]{};
    uint64_t bytes = 0;
    if (!check(f.read_rows_f32_parallel(pool,*t,rows,3,parallel,2.0f,&bytes) &&
               bytes == sizeof(parallel) && parallel[0] == 20 && parallel[4] == 28 &&
               parallel[8] == 20 && parallel[11] == 26,
               "parallel shard-owned rows, scaling and legacy invalid-row fallback")) return 1;
    float raw[4]{};
    if (!check(f.read_tensor_raw(*t, 4*sizeof(float),raw,sizeof(raw)) == sizeof(raw) &&
               raw[0] == 14 && raw[3] == 17 &&
               f.read_tensor_raw(*t,UINT64_MAX,raw,sizeof(raw)) == 0 &&
               f.read_tensor_raw(*t,t->nbytes-1,raw,sizeof(raw)) == 0,
               "raw read and bounds")) return 1;
    if (!check(!f.open_shards({b,a},err) && f.shards.empty(), "reject wrong order")) return 1;
    if (!check(!f.open(a,err) && f.shards.empty(), "old single-file entry refuses incomplete split")) return 1;
    if (!check(f.open_split_or_single(single,err) && f.num_shards() == 1 &&
               f.fd_cached >= 0 && f.tensors.size() == 1 && !f.find("expert"),
               "single-file reopen and aliases")) return 1;
    if (!check(inspect(argv[1],b,true,"Total tensors:  2") &&
               inspect(argv[1],single,true,"Total tensors:  1"),
               "actual inspector CLI: split and single")) return 1;
    if (!check(write_fixture(b,1,2,"resident") &&
               !f.open_split_or_single(a,err) && f.shards.empty() &&
               err.find("duplicate tensor") != std::string::npos,
               "duplicate tensor rejected")) return 1;
    if (!check(write_fixture(b,1,2,"expert","different") &&
               !f.open_split_or_single(a,err) && f.shards.empty() &&
               err.find("architecture mismatch") != std::string::npos,
               "conflicting metadata rejected")) return 1;
    if (!check(write_fixture(b,1,2,"expert","qwen4exp",false,3) &&
               !f.open_split_or_single(a,err) && f.shards.empty() &&
               err.find("quantization version mismatch") != std::string::npos,
               "conflicting quantization metadata rejected")) return 1;
    if (!check(write_fixture(b,1,2,"expert","qwen4exp",false,2,3) &&
               !f.open_split_or_single(a,err) && f.shards.empty() &&
               err.find("split tensor count mismatch") != std::string::npos,
               "inconsistent declared tensor count rejected")) return 1;
    if (!check(write_fixture(a,0,2,"resident","qwen4exp",false,2,3) &&
               !f.open_split_or_single(a,err) && f.shards.empty() &&
               err.find("split tensor count does not match discovered tensors") != std::string::npos,
               "incorrect total tensor count rejected")) return 1;
    if (!check(write_fixture(a,0,2,"resident") &&
               write_fixture(b,1,1,"expert") &&
               !f.open_split_or_single(a,err) && f.shards.empty() &&
               err.find("missing split index/count") != std::string::npos,
               "missing split metadata rejected")) return 1;
    if (!check(!f.open_split_or_single(path("model-00000-of-00002.gguf"),err) &&
               err.find("invalid split GGUF filename") != std::string::npos,
               "invalid filename index rejected")) return 1;
    if (!check(std::filesystem::remove(b) &&
               !f.open_split_or_single(a,err) && f.shards.empty() &&
               inspect(argv[1],a,false,"error:"),
               "missing shard rejected by reader and real CLI")) return 1;
    if (!check(write_fixture(a,0,2,"resident","qwen4exp",true) &&
               write_fixture(b,1,2,"expert","qwen4exp",true) &&
               f.open_split_or_single(a,err) && f.num_shards() == 2 &&
               f.get_u32("general.quantization_version") == 2,
               "legacy signed metadata")) return 1;
    return check(f.open(single,err) && f.get_str("general.architecture") == "qwen4exp",
                 "final legacy single-file open") ? 0 : 1;
}
