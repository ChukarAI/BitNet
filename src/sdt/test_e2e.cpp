// Stage-4 end-to-end test: load a full SDT model through the public
// llama.cpp API, run a prompt forward + greedy generation, and dump
// the per-step logits as JSON for the Python driver
// (utils/test_e2e.py), which compares them against an independent
// float64 reference forward built on the Stage-2 kernel math.
//
// Usage:
//   test_e2e --model tiny.gguf --prompt "3,17,42,9" --steps 3 --out logits.json
//
// The prompt is a comma-separated list of token ids (the tiny model
// has no tokenizer). Steps = number of greedy tokens to generate
// after the prompt. Output JSON: {"vocab": N, "steps": [{"tokens":
// [...prompt+generated so far...], "logits": [...]}, ...]} — one entry
// per decode: the prompt forward, then one per generated token.
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static void die(const std::string & msg) {
    std::fprintf(stderr, "test_e2e: %s\n", msg.c_str());
    std::exit(2);
}

static std::vector<int> parse_prompt(const std::string & s) {
    std::vector<int> out;
    size_t pos = 0;
    while (pos <= s.size()) {
        size_t comma = s.find(',', pos);
        std::string part = s.substr(pos, comma == std::string::npos
                                        ? std::string::npos
                                        : comma - pos);
        if (!part.empty()) {
            out.push_back(std::atoi(part.c_str()));
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
    if (out.empty()) {
        die("empty prompt");
    }
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path, prompt_s, out_path;
    int steps = 3;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char * flag) -> std::string {
            if (i + 1 >= argc) {
                die(std::string("missing value for ") + flag);
            }
            return argv[++i];
        };
        if (a == "--model") {
            model_path = need("--model");
        } else if (a == "--prompt") {
            prompt_s = need("--prompt");
        } else if (a == "--out") {
            out_path = need("--out");
        } else if (a == "--steps") {
            steps = std::atoi(need("--steps").c_str());
        } else {
            die("unknown argument: " + a);
        }
    }
    if (model_path.empty() || prompt_s.empty() || out_path.empty()) {
        die("usage: test_e2e --model PATH --prompt \"1,2,3\" --steps N --out FILE");
    }
    const std::vector<int> prompt = parse_prompt(prompt_s);

    llama_model_params mparams = llama_model_default_params();
    mparams.use_mmap = false;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mparams);
    if (!model) {
        die("failed to load model");
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = 512;
    cparams.n_batch = 512;
    cparams.n_ubatch = 512;
    // F32 KV cache: the default F16 KV cache rounds K/V and moves the
    // logits by ~5e-4 (measured 2026-12-10), which would swamp the
    // 1e-6 SDT-math comparison. F32 KV isolates the SDT math; the
    // F16 effect is a llama.cpp runtime property, not SDT.
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    // Same for flash attention: its reduced-precision path moves the
    // logits by ~1.2e-3 (measured 2026-12-10, F32 KV). Disabled here
    // so the comparison measures SDT math; the default path's number
    // is recorded in the test output/docs, not hidden.
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) {
        die("failed to create context");
    }

    llama_sampler_chain_params sparams = llama_sampler_chain_default_params();
    llama_sampler * sampler = llama_sampler_chain_init(sparams);
    llama_sampler_chain_add(sampler, llama_sampler_init_greedy());

    FILE * out = std::fopen(out_path.c_str(), "w");
    if (!out) {
        die("cannot open output file");
    }
    std::fprintf(out, "{\"vocab\": %d, \"steps\": [", n_vocab);

    std::vector<int> tokens = prompt;
    bool first_step = true;
    for (int step = 0; step <= steps; ++step) {
        // Decode the tokens not yet in the KV cache: the whole prompt
        // on step 0, one generated token afterwards.
        const int n_new = step == 0 ? (int) tokens.size() : 1;
        const int start = (int) tokens.size() - n_new;
        llama_batch batch = llama_batch_init(n_new, 0, 1);
        for (int i = 0; i < n_new; ++i) {
            batch.token[i] = tokens[start + i];
            batch.pos[i] = start + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = (i == n_new - 1) ? 1 : 0;
        }
        batch.n_tokens = n_new;
        if (llama_decode(ctx, batch) != 0) {
            llama_batch_free(batch);
            die("llama_decode failed");
        }
        llama_batch_free(batch);

        const float * logits = llama_get_logits_ith(ctx, -1);
        if (!logits) {
            die("no logits returned");
        }
        std::fprintf(out, "%s{\"tokens\": [", first_step ? "" : ", ");
        first_step = false;
        for (size_t i = 0; i < tokens.size(); ++i) {
            std::fprintf(out, "%s%d", i ? ", " : "", tokens[i]);
        }
        std::fprintf(out, "], \"logits\": [");
        for (int i = 0; i < n_vocab; ++i) {
            std::fprintf(out, "%s%.9g", i ? ", " : "", (double) logits[i]);
        }
        std::fprintf(out, "]}");

        if (step < steps) {
            const int next = llama_sampler_sample(sampler, ctx, -1);
            tokens.push_back(next);
        }
    }
    std::fprintf(out, "]}\n");
    std::fclose(out);

    std::fprintf(stderr, "test_e2e: %d steps, %zu tokens total\n",
                 steps, tokens.size());
    llama_sampler_free(sampler);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
