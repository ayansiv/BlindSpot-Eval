// Offline binary decision helper. Each escaped input line is one independent
// prompt. The model stays loaded and only the two requested logits are read.
#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

static std::vector<llama_token> tokenize(const llama_vocab *vocab, const std::string &text, bool prompt) {
    std::vector<llama_token> result(text.size() + 12);
    auto count = llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), prompt, prompt);
    if (count < 0) {
        result.resize(-count);
        count = llama_tokenize(vocab, text.data(), text.size(), result.data(), result.size(), prompt, prompt);
    }
    if (count < 0) return {};
    result.resize(count);
    return result;
}

static std::string unescape(const std::string &line) {
    std::string text;
    for (size_t i = 0; i < line.size(); ++i) {
        if (line[i] != '\\' || i + 1 == line.size()) {
            text += line[i];
            continue;
        }
        switch (line[++i]) {
            case 'n':  text += '\n'; break;
            case 't':  text += '\t'; break;
            case 'r':  text += '\r'; break;
            case '\\': text += '\\'; break;
            default:   text += '\\'; text += line[i];
        }
    }
    return text;
}

static bool decode(llama_context *ctx, llama_batch_ext *batch, const std::vector<llama_token> &input) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < input.size(); ++i) {
        const llama_pos pos = static_cast<llama_pos>(i);
        auto idx = llama_batch_ext_add_token(batch, 0, input[i]);
        if (idx < 0 || !llama_batch_ext_set_pos(batch, idx, &pos)) return false;
    }
    if (!llama_batch_ext_set_output_logits(batch, input.size() - 1, true)) return false;
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
}

static int run(int argc, char **argv) {
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) return 1;
    const auto *vocab = llama_model_get_vocab(model.get());
    auto a = tokenize(vocab, argc > 2 ? argv[2] : "A", false);
    auto b = tokenize(vocab, argc > 3 ? argv[3] : "B", false);
    if (a.size() != 1 || b.size() != 1 || a[0] == b[0]) {
        std::cerr << "Expected two distinct, single-token labels\n";
        return 2;
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = argc > 5 ? std::clamp(std::atoi(argv[5]), 128, 16384) : 4096;
    cp.n_batch = cp.n_ctx;
    cp.n_threads = cp.n_threads_batch = argc > 4 ? std::clamp(std::atoi(argv[4]), 1, 12) : 8;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) return 1;
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) return 1;

    std::cerr << "choice ready, token ids " << a[0] << ' ' << b[0] << '\n';
    std::cout << std::setprecision(10);
    for (std::string line; std::getline(std::cin, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto input = tokenize(vocab, unescape(line), true);
        if (input.empty() || input.size() > cp.n_ctx) {
            std::cout << "{\"error\":\"empty or too long\",\"n_tokens\":" << input.size() << "}" << std::endl;
            continue;
        }
        if (!decode(ctx.get(), batch.get(), input)) {
            std::cout << "{\"error\":\"decode failed\"}" << std::endl;
            continue;
        }
        const auto *row = llama_get_logits_ith(ctx.get(), -1);
        if (!row || !std::isfinite(row[a[0]]) || !std::isfinite(row[b[0]])) {
            std::cout << "{\"error\":\"invalid logits\"}" << std::endl;
            continue;
        }
        double la = row[a[0]], lb = row[b[0]];
        double p = 1. / (1. + std::exp(lb - la));
        std::cout << "{\"p_a\":" << p << ",\"logit_a\":" << la << ",\"logit_b\":" << lb
                  << ",\"decision\":\"" << (p >= 0.5 ? "A" : "B")
                  << "\",\"n_tokens\":" << input.size() << "}" << std::endl;
    }
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 2 || argc > 6) {
        std::cerr << "usage: choice MODEL.gguf [A [B [threads [context]]]]\n";
        return 2;
    }
    llama_backend_init();
    int status = run(argc, argv);
    llama_backend_free();
    return status;
}
