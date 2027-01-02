#include "chat.h"
#include "common.h"
#include "json.h"
#include "llama.h"
#include "server-common.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

using json = common_json;

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}

double elapsed_ms(std::chrono::steady_clock::time_point begin, std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::string repeat_text(const std::string & text, size_t count) {
    std::string result;
    result.reserve(text.size() * count);
    for (size_t i = 0; i < count; ++i) {
        result += text;
    }
    return result;
}

json make_body(const llama_vocab * vocab, size_t target_tokens) {
    static const char * roles[] = { "system", "user", "assistant", "user", "tool" };
    static const char * blocks[] = {
        "Please inspect this repository and explain the current control flow. ",
        "def calculate(value):\n    if value <= 0:\n        return 0\n    return value * 2\n",
        "{\n  \"name\": \"read_file\",\n  \"arguments\": {\"path\": \"src/main.cpp\"}\n}",
        "<think>First I will read the relevant files, then I will check the result.</think> ",
        "Unicode text: caf\xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80. ",
    };

    json body;
    body["messages"] = json::array();
    const size_t per_message = std::max<size_t>(1, target_tokens / 300);
    for (size_t i = 0; i < 300; ++i) {
        const std::string block = blocks[i % 5];
        const size_t block_tokens = std::max<size_t>(1, common_tokenize(vocab, block, false, true).size());
        const size_t repeats = std::max<size_t>(1, per_message / block_tokens);
        json message = {
            {"role", roles[i % 5]},
            {"content", repeat_text(block, repeats)},
        };
        if (i % 5 == 2) {
            message["tool_calls"] = json::array({json{
                {"id", "call_" + std::to_string(i)},
                {"type", "function"},
                {"function", json{{"name", "read_file"}, {"arguments", "{\"path\":\"src/main.cpp\"}"}}},
            }});
        }
        body["messages"].push_back(std::move(message));
    }
    body["tools"] = json::array({json{
        {"type", "function"},
        {"function", json{
            {"name", "read_file"},
            {"description", "Read a file from the repository."},
            {"parameters", json{{"type", "object"}, {"properties", json{{"path", json{{"type", "string"}}}}}}},
        }},
    }});
    return body;
}

common_chat_session render(const llama_vocab * vocab, const server_chat_params & opt, const json & source) {
    json body = source;
    std::vector<raw_buffer> files;
    common_chat_session session;
    oaicompat_chat_params_parse(vocab, body, opt, files, session);
    return session;
}

struct fixture {
    json body;
    std::string serialized;
    common_chat_session session;
    llama_tokens tokens;
    size_t actual_tokens = 0;
};

llama_tokens reference_tokenize(const llama_vocab * vocab, const common_chat_session & session, bool chat_input_special = false) {
    common_chat_prompt prompt = chat_input_special ? common_chat_prompt(session.prompt().str()) : session.prompt();
    llama_tokens tokens;
    if (llama_vocab_get_add_bos(vocab)) {
        tokens.push_back(llama_vocab_bos(vocab));
    }
    for (const auto & part : prompt.parts) {
        auto tmp = common_tokenize(vocab, part.text, false, !part.is_input());
        tokens.insert(tokens.end(), tmp.begin(), tmp.end());
    }
    if (llama_vocab_get_add_eos(vocab)) {
        tokens.push_back(llama_vocab_eos(vocab));
    }
    return tokens;
}

fixture make_fixture(const llama_vocab * vocab, const server_chat_params & opt, size_t target_tokens) {
    fixture result;
    size_t body_target = target_tokens;
    for (int attempt = 0; attempt < 4; ++attempt) {
        result.body = make_body(vocab, body_target);
        result.serialized = result.body.dump();
        result.session = render(vocab, opt, result.body);
        result.tokens = reference_tokenize(vocab, result.session);
        result.actual_tokens = result.tokens.size();
        if (result.actual_tokens == target_tokens || attempt == 3 || result.actual_tokens == 0) {
            break;
        }
        const double ratio = static_cast<double>(target_tokens) / result.actual_tokens;
        size_t next = static_cast<size_t>(body_target * ratio);
        if (next == body_target) {
            if (target_tokens > result.actual_tokens) {
                ++next;
            } else if (next > 1) {
                --next;
            } else {
                break;
            }
        }
        body_target = std::max<size_t>(1, next);
    }
    return result;
}

std::string random_content(std::mt19937 & rng, size_t index) {
    static const char * pieces[] = {
        "plain text with spaces and punctuation. ",
        "def f(x):\n    return x + 1\n",
        "{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cpp\"}} ",
        "<think>reasoning text</think> ",
        "[INST] literal marker [/INST] <s> </s> <SPECIAL_999> ",
        "line one\nline two\twith tab ",
    };
    std::string result;
    const int n = static_cast<int>(rng() % 5);
    for (int i = 0; i < n; ++i) {
        result += pieces[rng() % 6];
    }
    if (index % 17 == 0) {
        result += std::string("\xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80", 11);
    }
    if (index % 37 == 0) {
        result += std::string("\xF0\x28\x8C\x28", 4);
    }
    if (index % 13 == 0) {
        result.clear();
    }
    return result;
}

json random_message(std::mt19937 & rng, size_t index) {
    static const char * roles[] = { "system", "user", "assistant", "tool" };
    json message = {
        {"role", roles[rng() % 4]},
        {"content", random_content(rng, index)},
    };
    if (index % 11 == 0) {
        message["tool_calls"] = json::array({json{
            {"id", "call_" + std::to_string(index)},
            {"type", "function"},
            {"function", json{{"name", "read_file"}, {"arguments", "{\"path\":\"a.cpp\"}"}}},
        }});
    }
    return message;
}

json random_body(std::mt19937 & rng, size_t index) {
    json body;
    body["messages"] = json::array();
    const size_t n = rng() % 12;
    for (size_t i = 0; i < n; ++i) {
        body["messages"].push_back(random_message(rng, index * 12 + i));
    }
    return body;
}

int run_random(const llama_vocab * vocab, const llama_model * model, int count) {
    server_chat_params opt{};
    opt.use_jinja = true;
    opt.prefill_assistant = false;
    opt.reasoning_format = COMMON_REASONING_FORMAT_NONE;
    opt.tmpls = common_chat_templates_init(model, R"({%- for m in messages -%}
[INST]
{{ m.role }}: {{ m.content }}
[/INST]
{%- endfor -%}
[INST]assistant:
)");
    opt.allow_image = false;
    opt.allow_audio = false;
    opt.allow_video = false;
    opt.enable_thinking = true;
    opt.reasoning_budget = -1;

    std::mt19937 rng(0x5a6);
    json previous;
    for (int i = 0; i < count; ++i) {
        json body;
        if (i == 0 || rng() % 7 == 0) {
            body = random_body(rng, i);
        } else {
            body = previous;
            auto & messages = body["messages"];
            const int action = rng() % 6;
            if (action == 0 && messages.size() < 40) {
                messages.push_back(random_message(rng, i));
            } else if (action == 1 && !messages.empty()) {
                const size_t remove = rng() % messages.size();
                messages.erase(remove);
            } else if (action == 2 && !messages.empty()) {
                messages[rng() % messages.size()]["content"] = random_content(rng, i);
            } else if (action == 3 && !messages.empty()) {
                messages.front()["content"] = random_content(rng, i);
            } else {
                body = random_body(rng, i);
            }
        }

        const bool chat_input_special = i % 2 != 0;
        json parse_body = body;
        std::vector<raw_buffer> files;
        common_chat_session session;
        oaicompat_chat_params_parse(vocab, parse_body, opt, files, session);
        const llama_tokens expected = reference_tokenize(vocab, session, chat_input_special);
        const llama_tokens actual = tokenize_chat_prompt(
                vocab, nullptr, session, files, chat_input_special, mtmd_helper_init_opt{}).get_tokens();
        if (actual != expected) {
            std::fprintf(stderr, "random token mismatch at chat %d: got %zu expected %zu\n", i, actual.size(), expected.size());
            return 1;
        }
        previous = std::move(body);
    }
    std::printf("random_chats=%d token_mismatches=0 seed=1446\n", count);
    return 0;
}

void print_median(const char * name, const std::vector<double> & values) {
    std::printf("%s_ms=%.3f\n", name, median(values));
}

int run_benchmark(const llama_vocab * vocab, const server_chat_params & opt, size_t target_tokens, int rounds) {
    fixture current = make_fixture(vocab, opt, target_tokens);
    std::printf("case target_tokens=%zu actual_tokens=%zu messages=300 serialized_bytes=%zu\n",
            target_tokens, current.actual_tokens, current.serialized.size());

    std::vector<std::string> serialized(rounds);
    for (int round = 0; round < rounds; ++round) {
        json variant = current.body;
        variant["messages"].back()["content"] = variant["messages"].back()["content"].get<std::string>() +
            " tail " + std::to_string(round) + " " + repeat_text("x", round % 7);
        serialized[round] = variant.dump();
    }

    std::vector<double> json_samples;
    std::vector<double> chat_samples;
    std::vector<double> tokenize_samples;
    std::vector<double> copy_samples;
    std::vector<double> prefix_samples;
    std::vector<double> total_samples;
    llama_tokens previous;

    for (int round = 0; round < rounds; ++round) {
        const auto total_begin = std::chrono::steady_clock::now();
        auto begin = std::chrono::steady_clock::now();
        json body = json::parse(serialized[round]);
        auto end = std::chrono::steady_clock::now();
        json_samples.push_back(elapsed_ms(begin, end));

        std::vector<raw_buffer> files;
        common_chat_session session;
        begin = std::chrono::steady_clock::now();
        oaicompat_chat_params_parse(vocab, body, opt, files, session);
        end = std::chrono::steady_clock::now();
        chat_samples.push_back(elapsed_ms(begin, end));

        begin = std::chrono::steady_clock::now();
        llama_tokens tokens = tokenize_chat_prompt(vocab, nullptr, session, files, false, mtmd_helper_init_opt{}).get_tokens();
        end = std::chrono::steady_clock::now();
        tokenize_samples.push_back(elapsed_ms(begin, end));

        begin = std::chrono::steady_clock::now();
        llama_tokens copy_a = tokens;
        llama_tokens copy_b = copy_a;
        end = std::chrono::steady_clock::now();
        copy_samples.push_back(elapsed_ms(begin, end));
        if (copy_a != tokens || copy_b != tokens) {
            return 1;
        }

        server_tokens old_tokens(previous, false);
        server_tokens new_tokens(tokens, false);
        begin = std::chrono::steady_clock::now();
        old_tokens.get_common_prefix(new_tokens);
        end = std::chrono::steady_clock::now();
        prefix_samples.push_back(elapsed_ms(begin, end));
        total_samples.push_back(elapsed_ms(total_begin, end));

        const llama_tokens expected = reference_tokenize(vocab, session);
        if (tokens != expected) {
            std::fprintf(stderr, "token mismatch in round %d: got %zu expected %zu\n", round, tokens.size(), expected.size());
            return 1;
        }
        previous = std::move(tokens);
    }

    print_median("json", json_samples);
    print_median("chat_params", chat_samples);
    print_median("tokenize", tokenize_samples);
    print_median("copies", copy_samples);
    print_median("prefix_compare", prefix_samples);
    print_median("total", total_samples);
    std::printf("token_mismatches=0\n");
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    const bool random_mode = argc >= 3 && std::string(argv[2]) == "--random";
    if (argc < 2 || argc > 4 || (argc == 4 && !random_mode)) {
        std::fprintf(stderr, "Usage: %s model.gguf [rounds] | %s model.gguf --random [count]\n", argv[0], argv[0]);
        return 2;
    }
    const int rounds = random_mode ? (argc == 4 ? std::atoi(argv[3]) : 2000) : (argc == 3 ? std::atoi(argv[2]) : 20);
    if (rounds < 1) {
        return 2;
    }

    llama_backend_init();
    llama_model_params model_params = llama_model_default_params();
    model_params.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        std::fprintf(stderr, "failed to load vocabulary from %s\n", argv[1]);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    server_chat_params opt{};
    opt.use_jinja = true;
    opt.prefill_assistant = false;
    opt.reasoning_format = COMMON_REASONING_FORMAT_NONE;
    opt.tmpls = common_chat_templates_init(model, "");
    opt.allow_image = false;
    opt.allow_audio = false;
    opt.allow_video = false;
    opt.enable_thinking = true;
    opt.reasoning_budget = -1;

    int result = 0;
    try {
        if (random_mode) {
            result = run_random(vocab, model, rounds);
        } else {
            for (size_t target : { size_t(50000), size_t(150000), size_t(300000) }) {
                result = run_benchmark(vocab, opt, target, rounds);
                if (result != 0) {
                    break;
                }
            }
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "benchmark failed: %s\n", e.what());
        result = 1;
    }

    llama_model_free(model);
    llama_backend_free();
    return result;
}
