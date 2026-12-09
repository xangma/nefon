#pragma once

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "json.hpp"
#include "tokenizer.hpp"

#ifdef NEFON_HAVE_LLGUIDANCE
#include <llguidance.h>
#endif

namespace hf {

enum class ToolChoiceMode { Auto, None, Required, Named };

struct ToolChoiceSpec {
    ToolChoiceMode mode = ToolChoiceMode::Auto;
    std::string forced_name;
    // Empty unless mode is Required or Named.
    std::string forced_prefix_text;
    // Split into special prefix ("<tool_call>\n") + ordinary suffix ("<function=...>")
    // so tokenization matches Qwen4ChatEncoder's exact special-token boundaries.
    std::string forced_prefix_special;
    std::string forced_prefix_ordinary;
    bool include_tools_in_prompt = true;
    bool parse_tool_calls = true;
};

enum class ResponseFormatMode { Text, JsonObject, JsonSchema };

struct ResponseFormatSpec {
    ResponseFormatMode mode = ResponseFormatMode::Text;
    std::string schema_json;
};

inline std::vector<std::string> extract_declared_tool_names(const nlohmann::json& tools) {
    std::vector<std::string> names;
    if (!tools.is_array()) return names;
    for (const auto& t : tools) {
        if (!t.is_object()) continue;
        std::string name;
        if (t.contains("function") && t["function"].is_object() &&
            t["function"].contains("name") && t["function"]["name"].is_string()) {
            name = t["function"]["name"].get<std::string>();
        } else if (t.contains("name") && t["name"].is_string()) {
            name = t["name"].get<std::string>();
        }
        if (!name.empty()) names.push_back(std::move(name));
    }
    return names;
}

inline std::string extract_reasoning_effort(const nlohmann::json& body, const nlohmann::json* ctk) {
    if (body.contains("reasoning_effort") && !body["reasoning_effort"].is_null()) {
        if (!body["reasoning_effort"].is_string()) {
            throw std::runtime_error("reasoning_effort must be a string");
        }
        return body["reasoning_effort"].get<std::string>();
    }
    if (body.contains("reasoning") && !body["reasoning"].is_null()) {
        if (!body["reasoning"].is_object()) {
            throw std::runtime_error("reasoning must be an object");
        }
        const auto& r = body["reasoning"];
        if (r.contains("effort") && !r["effort"].is_null()) {
            if (!r["effort"].is_string()) {
                throw std::runtime_error("reasoning.effort must be a string");
            }
            return r["effort"].get<std::string>();
        }
    }
    if (ctk && ctk->contains("reasoning_effort") && (*ctk)["reasoning_effort"].is_string()) {
        return (*ctk)["reasoning_effort"].get<std::string>();
    }
    return "";
}

inline ToolChoiceSpec parse_tool_choice(const nlohmann::json& body, const nlohmann::json& tools) {
    ToolChoiceSpec spec;
    const auto tool_names = extract_declared_tool_names(tools);

    if (!body.contains("tool_choice") || body["tool_choice"].is_null()) {
        spec.mode = ToolChoiceMode::Auto;
        spec.include_tools_in_prompt = !tool_names.empty();
        spec.parse_tool_calls = true;
        return spec;
    }

    const auto& tc = body["tool_choice"];
    if (tc.is_string()) {
        const std::string s = tc.get<std::string>();
        if (s == "auto") {
            spec.mode = ToolChoiceMode::Auto;
            spec.include_tools_in_prompt = !tool_names.empty();
            spec.parse_tool_calls = true;
            return spec;
        }
        if (s == "none") {
            spec.mode = ToolChoiceMode::None;
            spec.include_tools_in_prompt = false;
            spec.parse_tool_calls = false;
            return spec;
        }
        if (s == "required") {
            if (tool_names.empty()) {
                throw std::runtime_error("tool_choice='required' requires non-empty tools");
            }
            spec.mode = ToolChoiceMode::Required;
            spec.include_tools_in_prompt = true;
            spec.parse_tool_calls = true;
            spec.forced_prefix_special = "<tool_call>\n";
            if (tool_names.size() == 1) {
                spec.forced_name = tool_names[0];
                spec.forced_prefix_ordinary = "<function=" + spec.forced_name + ">\n";
            } else {
                spec.forced_prefix_ordinary = "<function=";
            }
            spec.forced_prefix_text = spec.forced_prefix_special + spec.forced_prefix_ordinary;
            return spec;
        }
        throw std::runtime_error("Unsupported tool_choice: " + s);
    }

    if (tc.is_object()) {
        const std::string ttype = tc.value("type", "");
        if (ttype != "function") {
            throw std::runtime_error("Unsupported tool_choice type: " + ttype);
        }
        std::string name;
        if (tc.contains("function") && tc["function"].is_object() &&
            tc["function"].contains("name") && tc["function"]["name"].is_string()) {
            name = tc["function"]["name"].get<std::string>();
        } else if (tc.contains("name") && tc["name"].is_string()) {
            name = tc["name"].get<std::string>();
        }
        if (name.empty()) {
            throw std::runtime_error("tool_choice function object requires a non-empty name");
        }
        if (std::find(tool_names.begin(), tool_names.end(), name) == tool_names.end()) {
            throw std::runtime_error("tool_choice references undeclared function: " + name);
        }
        spec.mode = ToolChoiceMode::Named;
        spec.forced_name = name;
        spec.include_tools_in_prompt = true;
        spec.parse_tool_calls = true;
        spec.forced_prefix_special = "<tool_call>\n";
        spec.forced_prefix_ordinary = "<function=" + name + ">\n";
        spec.forced_prefix_text = spec.forced_prefix_special + spec.forced_prefix_ordinary;
        return spec;
    }

    throw std::runtime_error("tool_choice must be a string or object");
}

inline std::vector<int64_t> tokenize_forced_tool_prefix(
    const Qwen4Tokenizer& tok,
    const ToolChoiceSpec& tc
) {
    std::vector<int64_t> ids;
    if (tc.forced_prefix_text.empty()) return ids;
    if (!tc.forced_prefix_special.empty()) {
        auto p1 = tok.tokenize_segment(tc.forced_prefix_special, true);
        ids.insert(ids.end(), p1.begin(), p1.end());
    }
    if (!tc.forced_prefix_ordinary.empty()) {
        auto p2 = tok.tokenize_segment(tc.forced_prefix_ordinary, false);
        ids.insert(ids.end(), p2.begin(), p2.end());
    }
    return ids;
}

inline ResponseFormatSpec parse_response_format(const nlohmann::json& body) {
    ResponseFormatSpec rf;
    if (!body.contains("response_format") || body["response_format"].is_null()) {
        return rf;
    }
    const auto& obj = body["response_format"];
    if (!obj.is_object()) {
        throw std::runtime_error("response_format must be an object");
    }
    if (!obj.contains("type") || !obj["type"].is_string()) {
        throw std::runtime_error("response_format.type must be a string");
    }
    const std::string rtype = obj["type"].get<std::string>();
    if (rtype == "text") {
        rf.mode = ResponseFormatMode::Text;
        return rf;
    }
    if (rtype == "json_object") {
        rf.mode = ResponseFormatMode::JsonObject;
        return rf;
    }
    if (rtype == "json_schema") {
        const nlohmann::json* schema = nullptr;
        if (obj.contains("json_schema") && obj["json_schema"].is_object()) {
            const auto& js = obj["json_schema"];
            if (js.contains("schema") && js["schema"].is_object()) {
                schema = &js["schema"];
            }
        } else if (obj.contains("schema") && obj["schema"].is_object()) {
            schema = &obj["schema"];
        }
        if (!schema) {
            throw std::runtime_error("response_format.json_schema.schema must be an object");
        }
        rf.mode = ResponseFormatMode::JsonSchema;
        rf.schema_json = schema->dump();
        return rf;
    }
    throw std::runtime_error("Unsupported response_format.type: " + rtype);
}

#ifdef NEFON_HAVE_LLGUIDANCE

struct LlgTokenizerDeleter {
    void operator()(LlgTokenizer* p) const {
        if (p) llg_free_tokenizer(p);
    }
};
using LlgTokenizerPtr = std::unique_ptr<LlgTokenizer, LlgTokenizerDeleter>;

inline size_t qwen4_llg_tokenize_cb(
    const void* user_data,
    const uint8_t* bytes,
    size_t bytes_len,
    uint32_t* output_tokens,
    size_t output_tokens_len
) {
    const auto* tok = static_cast<const Qwen4Tokenizer*>(user_data);
    std::string_view sv(reinterpret_cast<const char*>(bytes), bytes_len);
    auto ids = tok->tokenize_segment(sv, false);
    if (output_tokens && output_tokens_len > 0) {
        const size_t n = std::min(ids.size(), output_tokens_len);
        for (size_t i = 0; i < n; ++i) {
            output_tokens[i] = static_cast<uint32_t>(ids[i]);
        }
    }
    return ids.size();
}

inline LlgTokenizerPtr create_llg_tokenizer(const Qwen4Tokenizer& tok, std::string& err_out) {
    const auto& dec = tok.raw_decoder();
    const uint32_t vocab_size = static_cast<uint32_t>(tok.vocab_size());
    std::vector<uint32_t> token_lens(vocab_size, 0);
    std::vector<uint8_t> token_bytes;
    token_bytes.reserve(static_cast<size_t>(vocab_size) * 8);

    for (uint32_t id = 0; id < vocab_size; ++id) {
        if (id < dec.size() && !dec[id].empty()) {
            const std::string& s = dec[id];
            if (tok.is_special_token(static_cast<int64_t>(id))) {
                // TokTrie::SPECIAL_TOKEN_MARKER (0xFF) marks special tokens so they are
                // never matched as ordinary UTF-8 bytes by JSON / Lark grammars.
                token_bytes.push_back(0xFF);
                token_bytes.insert(token_bytes.end(), s.begin(), s.end());
                token_lens[id] = static_cast<uint32_t>(s.size() + 1);
            } else {
                token_bytes.insert(token_bytes.end(), s.begin(), s.end());
                token_lens[id] = static_cast<uint32_t>(s.size());
            }
        }
    }

    LlgToken extra_eos[1] = {static_cast<LlgToken>(tok.eot_token_id())};
    LlgTokenizerInitV2 init{};
    init.struct_size = sizeof(LlgTokenizerInitV2);
    init.vocab_size = vocab_size;
    init.tok_eos = static_cast<LlgToken>(tok.im_end_id());
    init.token_lens = token_lens.data();
    init.token_bytes = token_bytes.data();
    init.tokenize_assumes_string = false;
    init.tokenize_fn = &qwen4_llg_tokenize_cb;
    init.use_approximate_greedy_tokenize_fn = false;
    init.tokenize_user_data = &tok;
    init.slices = nullptr;
    if (tok.eot_token_id() != tok.im_end_id() &&
        tok.eot_token_id() >= 0 &&
        static_cast<uint32_t>(tok.eot_token_id()) < vocab_size) {
        init.tok_eos_extra = extra_eos;
        init.tok_eos_extra_count = 1;
    }

    char err_buf[1024] = {};
    LlgTokenizer* raw = llg_new_tokenizer_v2(&init, err_buf, sizeof(err_buf));
    if (!raw) {
        err_out = err_buf[0] ? std::string(err_buf) : "llg_new_tokenizer_v2 failed";
        return nullptr;
    }
    return LlgTokenizerPtr(raw);
}

inline std::shared_ptr<LlgMatcher> create_llg_matcher(
    const LlgTokenizer* llg_tok,
    const ResponseFormatSpec& rf,
    std::string& err_out
) {
    if (rf.mode == ResponseFormatMode::Text) return nullptr;
    if (!llg_tok) {
        err_out = "Structured output grammar engine is not initialized";
        return nullptr;
    }
    LlgConstraintInit cinit{};
    llg_constraint_init_set_defaults(&cinit, llg_tok);
    cinit.log_stderr_level = 0;

    const char* ctype = (rf.mode == ResponseFormatMode::JsonObject) ? "json_object" : "json_schema";
    const char* data = (rf.mode == ResponseFormatMode::JsonObject) ? "" : rf.schema_json.c_str();
    LlgMatcher* raw = llg_new_matcher(&cinit, ctype, data);
    if (!raw) {
        err_out = "llg_new_matcher returned null";
        return nullptr;
    }
    if (const char* e = llg_matcher_get_error(raw)) {
        err_out = e;
        llg_free_matcher(raw);
        return nullptr;
    }
    return std::shared_ptr<LlgMatcher>(raw, [](LlgMatcher* p) {
        if (p) llg_free_matcher(p);
    });
}

#endif // NEFON_HAVE_LLGUIDANCE

} // namespace hf
