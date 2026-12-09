// CPU-only unit tests for CPD OpenAI compatibility helpers:
//   - reasoning.effort extraction
//   - tool_choice validation & forced prefix tokenization
//   - response_format validation & llguidance json_object / strict json_schema masks
//
// usage: test_cpd_compat        Exit code: 0 = passed, 1 = failed.

#include "chat_encoder.hpp"
#include "cpd_compat.hpp"
#include "json.hpp"
#include "tokenizer.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace hf;
using nlohmann::json;

namespace {

int g_fail = 0;

void check(bool cond, const char* what) {
    std::printf("  [%s] %s\n", cond ? "ok  " : "FAIL", what);
    if (!cond) ++g_fail;
}

template <typename Fn>
bool throws_runtime_error(Fn&& fn) {
    try {
        fn();
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

std::string base64_encode(const std::string& in) {
    static const char* B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    int val = 0, valb = -6;
    for (unsigned char c : in) {
        val = (val << 8) + c;
        valb += 8;
        while (valb >= 0) {
            out.push_back(B64[(val >> valb) & 0x3F]);
            valb -= 6;
        }
    }
    if (valb > -6) out.push_back(B64[((val << 8) >> (valb + 8)) & 0x3F]);
    while (out.size() % 4) out.push_back('=');
    return out;
}

bool bit_set(const uint32_t* mask, size_t words, int64_t tok_id) {
    if (!mask || tok_id < 0) return false;
    size_t w = static_cast<size_t>(tok_id) >> 5;
    if (w >= words) return false;
    return ((mask[w] >> (static_cast<uint32_t>(tok_id) & 31u)) & 1u) != 0u;
}

} // namespace

int main() {
    std::printf("== cpd compat ==\n");

    // 1. reasoning.effort extraction
    {
        json ctk = {{"reasoning_effort", "low"}};
        check(extract_reasoning_effort(json{{"reasoning_effort", "none"}}, &ctk) == "none",
              "top-level reasoning_effort takes precedence");
        check(extract_reasoning_effort(json{{"reasoning", {{"effort", "xhigh"}}}}, &ctk) == "xhigh",
              "nested reasoning.effort is extracted");
        check(extract_reasoning_effort(json::object(), &ctk) == "low",
              "falls back to chat_template_kwargs.reasoning_effort");
        check(extract_reasoning_effort(json::object(), nullptr).empty(),
              "empty when unset");
        check(throws_runtime_error([] { extract_reasoning_effort(json{{"reasoning", {{"effort", 42}}}}, nullptr); }),
              "non-string reasoning.effort throws");
    }

    // 2. tool_choice parsing
    {
        json one_tool = json::parse(R"([
            {"type":"function","function":{"name":"cpd_probe","parameters":{"type":"object","properties":{"value":{"type":"string"}}}}}
        ])");
        json two_tools = json::parse(R"([
            {"type":"function","function":{"name":"cpd_probe","parameters":{"type":"object"}}},
            {"type":"function","function":{"name":"other_fn","parameters":{"type":"object"}}}
        ])");

        auto tc_auto = parse_tool_choice(json::object(), one_tool);
        check(tc_auto.mode == ToolChoiceMode::Auto && tc_auto.include_tools_in_prompt && tc_auto.parse_tool_calls,
              "omitted tool_choice defaults to auto");

        auto tc_none = parse_tool_choice(json{{"tool_choice", "none"}}, one_tool);
        check(tc_none.mode == ToolChoiceMode::None && !tc_none.include_tools_in_prompt && !tc_none.parse_tool_calls,
              "tool_choice=none omits tools from prompt and disables parsing");

        auto tc_req1 = parse_tool_choice(json{{"tool_choice", "required"}}, one_tool);
        check(tc_req1.mode == ToolChoiceMode::Required &&
                  tc_req1.forced_prefix_text == "<tool_call>\n<function=cpd_probe>\n",
              "tool_choice=required with 1 tool forces exact function prefix");

        auto tc_req2 = parse_tool_choice(json{{"tool_choice", "required"}}, two_tools);
        check(tc_req2.mode == ToolChoiceMode::Required &&
                  tc_req2.forced_prefix_text == "<tool_call>\n" &&
                  tc_req2.forced_prefix_ordinary.empty(),
              "tool_choice=required with >1 tools forces tool_call prefix");

        check(throws_runtime_error([&] { parse_tool_choice(json{{"tool_choice", "required"}}, json::array()); }),
              "tool_choice=required with empty tools throws");

        auto tc_named = parse_tool_choice(
            json{{"tool_choice", {{"type", "function"}, {"function", {{"name", "other_fn"}}}}}}, two_tools);
        check(tc_named.mode == ToolChoiceMode::Named &&
                  tc_named.forced_prefix_text == "<tool_call>\n<function=other_fn>\n",
              "nested named tool_choice forces exact function prefix");

        auto tc_flat = parse_tool_choice(
            json{{"tool_choice", {{"type", "function"}, {"name", "cpd_probe"}}}}, two_tools);
        check(tc_flat.mode == ToolChoiceMode::Named &&
                  tc_flat.forced_prefix_text == "<tool_call>\n<function=cpd_probe>\n",
              "flat named tool_choice forces exact function prefix");

        check(throws_runtime_error([&] {
            parse_tool_choice(json{{"tool_choice", {{"type", "function"}, {"function", {{"name", "missing"}}}}}}, two_tools);
        }), "undeclared named tool_choice throws");

        check(throws_runtime_error([&] {
            parse_tool_choice(json{{"tool_choice", "bogus"}}, one_tool);
        }), "unsupported string tool_choice throws");

        // Verify forced prefix + model suffix parses cleanly into OpenAI tool_calls
        std::string full_call = tc_req1.forced_prefix_text + "<parameter=value>\nPortsmouth\n</parameter>\n</function>\n</tool_call>";
        std::string clean;
        json parsed;
        Qwen4ChatEncoder::parse_tool_calls(full_call, clean, parsed, one_tool, "call_1_");
        check(parsed.is_array() && parsed.size() == 1 &&
                  parsed[0]["function"]["name"] == "cpd_probe" &&
                  json::parse(parsed[0]["function"]["arguments"].get<std::string>()) == json{{"value", "Portsmouth"}},
              "seeded forced prefix + suffix parses into exact OpenAI tool_call");
    }

    // 3. response_format parsing
    {
        auto rf_none = parse_response_format(json::object());
        check(rf_none.mode == ResponseFormatMode::Text, "omitted response_format defaults to Text");

        auto rf_text = parse_response_format(json{{"response_format", {{"type", "text"}}}});
        check(rf_text.mode == ResponseFormatMode::Text, "response_format=text accepted");

        auto rf_obj = parse_response_format(json{{"response_format", {{"type", "json_object"}}}});
        check(rf_obj.mode == ResponseFormatMode::JsonObject, "response_format=json_object accepted");

        auto rf_schema = parse_response_format(json{
            {"response_format", {
                {"type", "json_schema"},
                {"json_schema", {
                    {"name", "cpd_probe"},
                    {"strict", true},
                    {"schema", {{"type", "object"}, {"properties", {{"ok", {{"type", "boolean"}}}}}}}
                }}
            }}
        });
        check(rf_schema.mode == ResponseFormatMode::JsonSchema && !rf_schema.schema_json.empty(),
              "nested response_format=json_schema accepted");

        check(throws_runtime_error([] {
            parse_response_format(json{{"response_format", {{"type", "json_schema"}}}});
        }), "json_schema without schema object throws");

        check(throws_runtime_error([] {
            parse_response_format(json{{"response_format", {{"type", "xml"}}}});
        }), "unsupported response_format.type throws");
    }

    // 4. Synthetic Qwen4Tokenizer + forced prefix tokenization + llguidance bitmasks
    {
        const auto tmp_dir = std::filesystem::temp_directory_path() / "nefon_test_cpd_compat_tok";
        std::filesystem::remove_all(tmp_dir);
        std::filesystem::create_directories(tmp_dir);

        {
            std::ofstream tk(tmp_dir / "tiktoken.model");
            // Base 256 raw single-byte tokens (0..255)
            for (int b = 0; b < 256; ++b) {
                std::string s(1, static_cast<char>(b));
                tk << base64_encode(s) << " " << b << "\n";
            }
        }
        {
            json cfg = {
                {"added_tokens_decoder", {
                    {"248044", {{"content", "<|endoftext|>"}}},
                    {"248045", {{"content", "<|im_start|>"}}},
                    {"248046", {{"content", "<|im_end|>"}}},
                    {"248058", {{"content", "<tool_call>"}}},
                    {"248059", {{"content", "</tool_call>"}}},
                    {"248068", {{"content", "<think>"}}},
                    {"248069", {{"content", "</think>"}}}
                }}
            };
            std::ofstream cf(tmp_dir / "tokenizer_config.json");
            cf << cfg.dump(2);
        }

        Qwen4Tokenizer tok;
        tok.load(tmp_dir.string());
        check(tok.vocab_size() == 248320, "synthetic tokenizer preserves Qwen4 248,320 vocab size");
        check(tok.is_special_token(248046) && tok.is_special_token(248058) && !tok.is_special_token('{'),
              "is_special_token distinguishes special tokens from ordinary bytes");

        ToolChoiceSpec tc_probe;
        tc_probe.mode = ToolChoiceMode::Named;
        tc_probe.forced_name = "cpd_probe";
        tc_probe.forced_prefix_special = "<tool_call>\n";
        tc_probe.forced_prefix_ordinary = "<function=cpd_probe>\n";
        tc_probe.forced_prefix_text = tc_probe.forced_prefix_special + tc_probe.forced_prefix_ordinary;
        auto fids = tokenize_forced_tool_prefix(tok, tc_probe);
        check(!fids.empty() && fids[0] == 248058 && fids[1] == static_cast<int64_t>('\n'),
              "tokenize_forced_tool_prefix emits special <tool_call> token ID 248058");

#ifdef NEFON_HAVE_LLGUIDANCE
        std::string err;
        auto llg_tok = create_llg_tokenizer(tok, err);
        check(llg_tok != nullptr, "llg_new_tokenizer_v2 succeeds on Qwen4 layout with sparse padding slots");
        if (llg_tok) {
            // 4a. json_object matcher
            ResponseFormatSpec rf_obj{ResponseFormatMode::JsonObject, ""};
            auto m_obj = create_llg_matcher(llg_tok.get(), rf_obj, err);
            check(m_obj != nullptr, "create_llg_matcher succeeds for json_object");
            if (m_obj) {
                const std::string sample = "{\"a\":1}";
                bool all_allowed = true;
                bool specials_blocked = true;
                for (unsigned char c : sample) {
                    if (llg_matcher_compute_mask(m_obj.get()) != 0) { all_allowed = false; break; }
                    const uint32_t* mask = llg_matcher_get_mask(m_obj.get());
                    const size_t words = llg_matcher_get_mask_byte_size(m_obj.get()) / sizeof(uint32_t);
                    if (!bit_set(mask, words, c)) all_allowed = false;
                    if (bit_set(mask, words, 248058) || bit_set(mask, words, 248069)) specials_blocked = false;
                    if (llg_matcher_consume_token(m_obj.get(), c) != 0) { all_allowed = false; break; }
                }
                check(all_allowed, "json_object mask allows every byte of {\"a\":1}");
                check(specials_blocked, "json_object mask blocks special tokens (<tool_call>, </think>)");
                bool eos_ok = llg_matcher_is_stopped(m_obj.get());
                if (!eos_ok) {
                    eos_ok = (llg_matcher_compute_mask(m_obj.get()) == 0);
                    if (eos_ok) {
                        const uint32_t* mask = llg_matcher_get_mask(m_obj.get());
                        const size_t words = llg_matcher_get_mask_byte_size(m_obj.get()) / sizeof(uint32_t);
                        eos_ok = bit_set(mask, words, tok.im_end_id()) && bit_set(mask, words, tok.eot_token_id());
                        if (eos_ok) {
                            eos_ok = (llg_matcher_consume_token(m_obj.get(), static_cast<uint32_t>(tok.im_end_id())) == 0) &&
                                     llg_matcher_is_stopped(m_obj.get());
                        }
                    }
                }
                check(eos_ok, "json_object allows <|im_end|> and <|endoftext|> at end and stops cleanly");
            }

            // 4b. strict json_schema matcher (exact schema from smoke_responses.py)
            const std::string strict_schema =
                R"({"type":"object","properties":{"status":{"type":"string","enum":["cpd_ok"]},"count":{"type":"integer","enum":[7]}},"required":["status","count"],"additionalProperties":false})";
            ResponseFormatSpec rf_strict{ResponseFormatMode::JsonSchema, strict_schema};
            auto m_strict = create_llg_matcher(llg_tok.get(), rf_strict, err);
            check(m_strict != nullptr, "create_llg_matcher succeeds for strict smoke_responses json_schema");
            if (m_strict) {
                const std::string target = R"({"status":"cpd_ok","count":7})";
                bool all_ok = true;
                bool rejected_wrong_key = false;
                bool rejected_wrong_digit = false;
                for (size_t i = 0; i < target.size(); ++i) {
                    unsigned char c = static_cast<unsigned char>(target[i]);
                    if (llg_matcher_compute_mask(m_strict.get()) != 0) { all_ok = false; break; }
                    const uint32_t* mask = llg_matcher_get_mask(m_strict.get());
                    const size_t words = llg_matcher_get_mask_byte_size(m_strict.get()) / sizeof(uint32_t);
                    if (i == 2) {
                        // Right after '{"', 'x' cannot start "status" or "count"
                        rejected_wrong_key = !bit_set(mask, words, static_cast<int64_t>('x'));
                    }
                    if (i == target.size() - 2) {
                        // Right at the integer enum [7], '8' must be masked out!
                        rejected_wrong_digit = !bit_set(mask, words, static_cast<int64_t>('8'));
                    }
                    if (!bit_set(mask, words, c)) { all_ok = false; break; }
                    if (llg_matcher_consume_token(m_strict.get(), c) != 0) { all_ok = false; break; }
                }
                check(all_ok, "strict json_schema accepts exact valid JSON byte-by-byte");
                check(rejected_wrong_key, "strict json_schema masks out disallowed property key char");
                check(rejected_wrong_digit, "strict json_schema masks out disallowed enum digit 8");
                bool end_ok = (llg_matcher_compute_mask(m_strict.get()) == 0);
                if (end_ok) {
                    const uint32_t* mask = llg_matcher_get_mask(m_strict.get());
                    const size_t words = llg_matcher_get_mask_byte_size(m_strict.get()) / sizeof(uint32_t);
                    end_ok = bit_set(mask, words, tok.im_end_id()) && !bit_set(mask, words, static_cast<int64_t>(','));
                }
                check(end_ok, "strict json_schema allows EOS and blocks extra keys after }");
            }

            // 4c. invalid schema rejected
            ResponseFormatSpec rf_bad{ResponseFormatMode::JsonSchema, R"({"type":"not_a_valid_json_schema_type"})"};
            std::string bad_err;
            auto m_bad = create_llg_matcher(llg_tok.get(), rf_bad, bad_err);
            check(m_bad == nullptr && !bad_err.empty(), "invalid JSON schema is rejected with diagnostic error");
        }
#else
        std::printf("  [skip] NEFON_HAVE_LLGUIDANCE not enabled\n");
#endif

        std::filesystem::remove_all(tmp_dir);
    }

    std::printf("== cpd compat: %s (%d failed) ==\n", g_fail ? "FAILED" : "passed", g_fail);
    return g_fail ? 1 : 0;
}
