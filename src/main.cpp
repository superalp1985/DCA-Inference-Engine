/**
 * DCA Transformer - 主程序
 *
 * 离散计算机算术(DCA)实现的Qwen3.5-2B推理引擎
 *
 * 用法:
 *   dca_transformer --model model.gguf --prompt "Hello, world!"
 */

#include "dca_transformer.hpp"
#include "model/qwen3_5.hpp"
#include "tokenizer/qwen_vocab.hpp"
#include <iostream>
#include <string>
#include <vector>
#include <memory>
#include <chrono>
#include <fstream>
#include <sstream>
#include <iomanip>
#include <cstdint>
#include <stdexcept>
#include <limits>

namespace dca {
namespace cli {

/**
 * @brief 命令行参数解析
 */
struct CLIArgs {
    std::string model_path;
    std::string prompt = "Hello, world!";
    std::string prompt_file;
    int max_tokens = 100;
    int32_t temperature_q16 = 0;
    int top_k = 1;
    int32_t top_p_q16 = 65536;
    int64_t seed = -1;
    bool echo = false;
    bool read_stdin = false;
    bool stream = false;
    bool chat = false;
    bool compare_session = false;
    bool verbose = false;
    bool benchmark = false;
    bool verify = false;
    bool dca_head_only = false;
    bool dca_layered_single_token = true;
    std::string baseline_path;
    std::string chat_script_path;
    std::string system_prompt;
    std::string system_file;

    static CLIArgs Parse(int argc, char* argv[]);
};

/**
 * @brief 性能计时器
 */
class Timer {
    std::chrono::high_resolution_clock::time_point start_;

public:
    Timer() : start_(std::chrono::high_resolution_clock::now()) {}

    double ElapsedSeconds() const {
        auto end = std::chrono::high_resolution_clock::now();
        return std::chrono::duration<double>(end - start_).count();
    }

    void Reset() {
        start_ = std::chrono::high_resolution_clock::now();
    }
};

int32_t ParseDecimalQ16(const std::string& text) {
    if (text.empty()) throw std::invalid_argument("empty Q16 decimal");
    size_t pos = 0;
    bool negative = false;
    if (text[pos] == '+' || text[pos] == '-') {
        negative = text[pos] == '-';
        ++pos;
    }
    if (pos >= text.size()) throw std::invalid_argument("invalid Q16 decimal: " + text);

    int64_t integer = 0;
    bool saw_digit = false;
    while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
        saw_digit = true;
        integer = integer * 10 + (text[pos] - '0');
        if (integer > 32767) throw std::out_of_range("Q16 decimal is too large: " + text);
        ++pos;
    }

    int64_t fraction_q16 = 0;
    if (pos < text.size() && text[pos] == '.') {
        ++pos;
        int64_t scale = 10;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') {
            saw_digit = true;
            if (scale <= 1000000) {
                fraction_q16 += ((text[pos] - '0') * 65536) / scale;
                scale *= 10;
            }
            ++pos;
        }
    }

    if (!saw_digit || pos != text.size()) {
        throw std::invalid_argument("invalid Q16 decimal: " + text);
    }

    int64_t value = integer * 65536 + fraction_q16;
    if (negative) value = -value;
    if (value < std::numeric_limits<int32_t>::min() ||
        value > std::numeric_limits<int32_t>::max()) {
        throw std::out_of_range("Q16 decimal is out of int32 range: " + text);
    }
    return static_cast<int32_t>(value);
}

std::string ReadAll(std::istream& input) {
    std::ostringstream oss;
    oss << input.rdbuf();
    return oss.str();
}

std::string ReadFileText(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("failed to open prompt file: " + path);
    return ReadAll(file);
}

std::vector<std::string> ReadLines(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("failed to open chat script: " + path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) lines.push_back(line);
    }
    return lines;
}

std::string BuildChatDelta(
    const std::string& system_prompt,
    const std::string& user_text,
    bool first_turn) {
    std::string delta;
    if (first_turn && !system_prompt.empty()) {
        delta += "<|im_start|>system\n";
        delta += system_prompt;
        delta += "\n<|im_end|>\n";
    }
    delta += "<|im_start|>user\n";
    delta += user_text;
    delta += "\n<|im_end|>\n<|im_start|>assistant\n";
    return delta;
}

model::Qwen3_5::GenerationConfig BuildGenerationConfig(const CLIArgs& args) {
    model::Qwen3_5::GenerationConfig gen_config;
    gen_config.max_tokens = args.max_tokens;
    gen_config.temperature_q16 = args.temperature_q16;
    gen_config.top_k = args.top_k;
    gen_config.top_p_q16 = args.top_p_q16;
    gen_config.seed = args.seed;
    gen_config.echo = args.echo;
    gen_config.dca_head_only = args.dca_head_only;
    gen_config.dca_layered_single_token = args.dca_layered_single_token;
    return gen_config;
}

/**
 * @brief 打印模型信息
 */
void PrintModelInfo(const model::Qwen3_5::ModelInfo& info) {
    std::cout << "=== Model Information ===" << std::endl;
    std::cout << "Name: " << info.name << std::endl;
    std::cout << "Version: " << info.version << std::endl;
    if (info.num_parameters > 0) {
        std::cout << "Parameters: " << info.num_parameters << std::endl;
    } else {
        std::cout << "Parameters: unknown" << std::endl;
    }
    std::cout << "Context Length: " << info.context_length << std::endl;
    std::cout << "Vocab Size: " << info.vocab_size << std::endl;
    std::cout << "Num Layers: " << info.num_layers << std::endl;
    std::cout << "========================" << std::endl;
}

/**
 * @brief 打印生成结果
 */
void PrintGenerationResult(
    const model::Qwen3_5::GenerationResult& result,
    const Timer& timer,
    bool show_text = true) {

    if (show_text) {
        std::cout << "\n=== Generation Result ===" << std::endl;
        std::cout << result.text << std::endl;
        std::cout << "\n--- Statistics ---" << std::endl;
    } else {
        std::cout << "\n--- Statistics ---" << std::endl;
    }
    std::cout << "Tokens generated: " << result.num_tokens << std::endl;
    std::cout << "Time: " << std::fixed << std::setprecision(2) << timer.ElapsedSeconds() << "s" << std::endl;
    std::cout << "Tokens/sec: " << std::fixed << std::setprecision(2)
              << result.num_tokens / timer.ElapsedSeconds() << std::endl;
    if (result.perplexity > 0.0f) {
        std::cout << "Perplexity: " << std::fixed << std::setprecision(4)
                  << result.perplexity << std::endl;
    } else {
        std::cout << "Perplexity: n/a" << std::endl;
    }
    std::cout << "======================" << std::endl;
}

const char* GenerationModeName(const model::Qwen3_5::GenerationConfig& config) {
    if (config.dca_layered_single_token) {
        return config.temperature_q16 > 0
                   ? "DCA layered integer sampled decode"
                   : "DCA layered argmax decode";
    }
    if (config.dca_head_only) {
        return config.temperature_q16 > 0
                   ? "DCA head-only integer sampled token"
                   : "DCA head-only single-token argmax";
    }
    return "deterministic smoke generator";
}

/**
 * @brief 基准测试
 */
void RunBenchmark(
    const std::string& model_path,
    const std::vector<std::string>& test_prompts) {

    std::cout << "=== Benchmark ===" << std::endl;

    // 加载模型
    model::Qwen3_5::Config config;
    config.model_path = model_path;

    model::Qwen3_5 model(config);
    if (!model.Load()) {
        std::cerr << "Failed to load model" << std::endl;
        return;
    }

    // 打印模型信息
    PrintModelInfo(model.GetInfo());

    // 运行测试
    model::Qwen3_5::GenerationConfig gen_config;
    gen_config.max_tokens = 50;
    gen_config.temperature_q16 = 0;
    gen_config.top_k = 1;
    gen_config.top_p_q16 = 65536;

    std::vector<double> times;
    std::vector<int> tokens;

    for (size_t i = 0; i < test_prompts.size(); ++i) {
        Timer timer;
        auto result = model.Generate(test_prompts[i], gen_config);
        times.push_back(timer.ElapsedSeconds());
        tokens.push_back(result.num_tokens);

        std::cout << "Test " << (i + 1) << ": " << result.num_tokens << " tokens, "
                  << std::fixed << std::setprecision(2)
                  << timer.ElapsedSeconds() << "s, "
                  << std::fixed << std::setprecision(2)
                  << result.num_tokens / timer.ElapsedSeconds() << " tok/s" << std::endl;
    }

    // 计算平均值
    double avg_time = 0.0;
    int total_tokens = 0;
    for (size_t i = 0; i < times.size(); ++i) {
        avg_time += times[i];
        total_tokens += tokens[i];
    }
    avg_time /= times.size();

    std::cout << "\n--- Summary ---" << std::endl;
    std::cout << "Average time: " << std::fixed << std::setprecision(2) << avg_time << "s" << std::endl;
    std::cout << "Average tokens/sec: " << std::fixed << std::setprecision(2)
              << (total_tokens / times.size()) / avg_time << std::endl;
    std::cout << "================" << std::endl;
}

/**
 * @brief 验证模式
 */
void RunVerification(
    const std::string& model_path,
    const std::string& baseline_path) {

    (void)model_path;
    (void)baseline_path;

    // 加载基线结果
    throw std::runtime_error("--verify is reserved; run ctest for current verification");

    // 解析基线（JSON格式）
    // 这里简化处理，实际需要完整的JSON解析
}

void RunChatTurns(
    model::Qwen3_5& model,
    const CLIArgs& args,
    const std::vector<std::string>& scripted_turns) {
    auto session = model.CreateSession();
    model::Qwen3_5::GenerationConfig gen_config = BuildGenerationConfig(args);
    gen_config.echo = false;
    if (args.stream) {
        gen_config.stream_callback = [](const std::string& piece) {
            std::cout << piece << std::flush;
        };
    }

    std::string replay_history;
    bool first_turn = true;
    int turn_index = 0;

    auto run_one = [&](const std::string& user_text) {
        ++turn_index;
        const std::string delta = BuildChatDelta(args.system_prompt, user_text, first_turn);
        first_turn = false;

        std::cout << "\nuser> " << user_text << std::endl;
        std::cout << "assistant> ";
        if (args.stream) std::cout.flush();

        Timer reuse_timer;
        auto reuse_result = model.GenerateWithSession(session, delta, gen_config);
        const double reuse_seconds = reuse_timer.ElapsedSeconds();
        const auto turn_stats = model.GetSessionStats(session);
        if (!args.stream) std::cout << reuse_result.text;
        std::cout << std::endl;

        const bool has_terminator = reuse_result.text.find("<|im_end|>") != std::string::npos;
        const std::string close_text = has_terminator ? "" : "\n<|im_end|>\n";
        if (!close_text.empty()) {
            auto close_config = gen_config;
            close_config.max_tokens = 0;
            close_config.stream_callback = {};
            (void)model.GenerateWithSession(session, close_text, close_config);
        }

        if (args.compare_session) {
            auto cold_config = gen_config;
            cold_config.stream_callback = {};
            cold_config.echo = false;
            Timer cold_timer;
            auto cold_result = model.Generate(replay_history + delta, cold_config);
            const double cold_seconds = cold_timer.ElapsedSeconds();

            std::cout << "--- session comparison turn " << turn_index << " ---" << std::endl;
            std::cout << "reused prefix tokens: " << turn_stats.reused_prefix_tokens << std::endl;
            std::cout << "new prompt tokens evaluated: "
                      << turn_stats.last_prompt_tokens_evaluated << std::endl;
            std::cout << "generated tokens: " << reuse_result.num_tokens << std::endl;
            std::cout << "reuse time: " << std::fixed << std::setprecision(4)
                      << reuse_seconds << "s" << std::endl;
            std::cout << "cold replay time: " << std::fixed << std::setprecision(4)
                      << cold_seconds << "s" << std::endl;
            std::cout << "output match: "
                      << (reuse_result.text == cold_result.text ? "yes" : "no")
                      << std::endl;
        }

        replay_history += delta;
        replay_history += reuse_result.text;
        replay_history += close_text;
    };

    if (!scripted_turns.empty()) {
        for (const auto& turn : scripted_turns) run_one(turn);
        return;
    }

    std::cout << "DCA chat mode. Empty line or /exit ends the session." << std::endl;
    std::string line;
    while (true) {
        std::cout << "\nuser> " << std::flush;
        if (!std::getline(std::cin, line)) break;
        if (line.empty() || line == "/exit" || line == "/quit") break;
        run_one(line);
    }
}

/**
 * @brief 主函数
 */
int Main(int argc, char* argv[]) {
    try {
        // 解析命令行
        CLIArgs args = CLIArgs::Parse(argc, argv);

        // 显示版本信息
        if (args.verbose) {
            std::cout << "DCA Transformer " << dca::GetVersion() << std::endl;
            std::cout << "Build: " << dca::GetBuildInfo() << std::endl;
            std::cout << std::endl;
        }

        // 基准测试模式
        if (args.benchmark) {
            std::vector<std::string> test_prompts = {
                "The quick brown fox jumps over the lazy dog.",
                "What is the capital of France?",
                "Explain quantum computing in simple terms."
            };
            RunBenchmark(args.model_path, test_prompts);
            return 0;
        }

        // 验证模式
        if (args.verify) {
            std::cerr << "Error: --verify is reserved; use ctest for the current "
                         "DCA component and target-GGUF checks."
                      << std::endl;
            return 1;
        }

        // 正常推理模式
        if (args.model_path.empty()) {
            std::cerr << "Error: Model path is required" << std::endl;
            std::cerr << "Usage: dca_transformer --model <path> [--prompt <text>]" << std::endl;
            return 1;
        }

        // 配置模型
        if (args.max_tokens < 0) {
            std::cerr << "Error: --max-tokens must be non-negative" << std::endl;
            return 1;
        }
        if (args.read_stdin && !args.prompt_file.empty()) {
            std::cerr << "Error: use either --stdin or --prompt-file, not both" << std::endl;
            return 1;
        }
        if (args.chat && (args.read_stdin || !args.prompt_file.empty())) {
            std::cerr << "Error: use --chat-script for non-interactive chat input" << std::endl;
            return 1;
        }
        if (args.read_stdin) {
            args.prompt = ReadAll(std::cin);
        } else if (!args.prompt_file.empty()) {
            args.prompt = ReadFileText(args.prompt_file);
        }
        if (!args.system_file.empty()) {
            args.system_prompt = ReadFileText(args.system_file);
        }

        model::Qwen3_5::Config config;
        config.model_path = args.model_path;

        // 创建模型
        model::Qwen3_5 model(config);

        // 加载模型
        Timer load_timer;
        if (!model.Load()) {
            std::cerr << "Failed to load model from: " << args.model_path << std::endl;
            return 1;
        }
        std::cout << "Model loaded in " << std::fixed << std::setprecision(2)
                  << load_timer.ElapsedSeconds() << "s" << std::endl;

        // 打印模型信息
        if (args.verbose) {
            PrintModelInfo(model.GetInfo());
            std::cout << std::endl;
        }

        // 配置生成
        if (args.chat || !args.chat_script_path.empty()) {
            std::vector<std::string> scripted_turns;
            if (!args.chat_script_path.empty()) scripted_turns = ReadLines(args.chat_script_path);
            RunChatTurns(model, args, scripted_turns);
            return 0;
        }

        model::Qwen3_5::GenerationConfig gen_config = BuildGenerationConfig(args);
        if (args.stream) {
            gen_config.stream_callback = [](const std::string& piece) {
                std::cout << piece << std::flush;
            };
        }

        // 运行推理
        std::cout << "Prompt: " << args.prompt << std::endl;
        std::cout << "Mode: " << GenerationModeName(gen_config) << std::endl;
        Timer gen_timer;

        if (args.stream) {
            std::cout << "\n=== Generation Result ===" << std::endl;
        }
        auto result = model.Generate(args.prompt, gen_config);

        // 打印结果
        PrintGenerationResult(result, gen_timer, !args.stream);

        return 0;

    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return 1;
    }
}

} // namespace cli
} // namespace dca

// ==================== CLIArgs Implementation ====================

dca::cli::CLIArgs dca::cli::CLIArgs::Parse(int argc, char* argv[]) {
    CLIArgs args;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto require_value = [&](const std::string& option) -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + option);
            return argv[++i];
        };

        if (arg == "--model" || arg == "-m") {
            args.model_path = require_value(arg);
        } else if (arg == "--prompt" || arg == "-p") {
            args.prompt = require_value(arg);
        } else if (arg == "--prompt-file") {
            args.prompt_file = require_value(arg);
        } else if (arg == "--stdin") {
            args.read_stdin = true;
        } else if (arg == "--max-tokens" || arg == "-n") {
            args.max_tokens = std::stoi(require_value(arg));
        } else if (arg == "--temperature" || arg == "-t") {
            args.temperature_q16 = ParseDecimalQ16(require_value(arg));
        } else if (arg == "--top-k") {
            args.top_k = std::stoi(require_value(arg));
        } else if (arg == "--top-p") {
            args.top_p_q16 = ParseDecimalQ16(require_value(arg));
        } else if (arg == "--seed") {
            args.seed = std::stoll(require_value(arg));
        } else if (arg == "--echo") {
            args.echo = true;
        } else if (arg == "--stream") {
            args.stream = true;
        } else if (arg == "--chat") {
            args.chat = true;
            args.stream = true;
        } else if (arg == "--chat-script") {
            args.chat_script_path = require_value(arg);
            args.chat = true;
        } else if (arg == "--compare-session") {
            args.compare_session = true;
        } else if (arg == "--system") {
            args.system_prompt = require_value(arg);
        } else if (arg == "--system-file") {
            args.system_file = require_value(arg);
        } else if (arg == "--layered-single-token") {
            args.dca_layered_single_token = true;
            args.dca_head_only = false;
        } else if (arg == "--head-only") {
            args.dca_layered_single_token = false;
            args.dca_head_only = true;
        } else if (arg == "--deterministic-smoke") {
            args.dca_layered_single_token = false;
            args.dca_head_only = false;
        } else if (arg == "--verbose" || arg == "-v") {
            args.verbose = true;
        } else if (arg == "--benchmark") {
            args.benchmark = true;
        } else if (arg == "--verify") {
            args.verify = true;
        } else if (arg == "--baseline") {
            args.baseline_path = require_value(arg);
        } else if (arg == "--help" || arg == "-h") {
            std::cout << "DCA Transformer - Integer-only Qwen3.5-2B Inference" << std::endl;
            std::cout << "\nUsage: dca_transformer [OPTIONS]" << std::endl;
            std::cout << "\nOptions:" << std::endl;
            std::cout << "  -m, --model PATH         Model file path (GGUF format)" << std::endl;
            std::cout << "  -p, --prompt TEXT        Input prompt" << std::endl;
            std::cout << "      --prompt-file PATH   Read prompt from UTF-8 text file" << std::endl;
            std::cout << "      --stdin              Read prompt from stdin" << std::endl;
            std::cout << "  -n, --max-tokens N       Maximum tokens to generate" << std::endl;
            std::cout << "  -t, --temperature F      DCA Q16 temperature; 0 keeps greedy argmax" << std::endl;
            std::cout << "      --top-k N            DCA Top-K sampling; 1 keeps greedy argmax" << std::endl;
            std::cout << "      --top-p F            DCA Q16 nucleus threshold; 1.0 disables Top-P" << std::endl;
            std::cout << "      --seed N             Integer sampling seed; -1 derives from context" << std::endl;
            std::cout << "      --echo               Echo prompt in output" << std::endl;
            std::cout << "      --stream             Print token pieces as they are selected" << std::endl;
            std::cout << "      --chat               Run reusable-state chat REPL" << std::endl;
            std::cout << "      --chat-script PATH   Run one user turn per UTF-8 line" << std::endl;
            std::cout << "      --compare-session    Compare reuse against cold replay per chat turn" << std::endl;
            std::cout << "      --system TEXT        System prompt for chat mode" << std::endl;
            std::cout << "      --system-file PATH   Read chat system prompt from file" << std::endl;
            std::cout << "      --layered-single-token  Run 24-layer DCA layered decode path (default)" << std::endl;
            std::cout << "      --head-only          Run embedding/norm/output-head DCA path" << std::endl;
            std::cout << "      --deterministic-smoke  Run diagnostic deterministic smoke generator" << std::endl;
            std::cout << "  -v, --verbose            Verbose output" << std::endl;
            std::cout << "      --benchmark          Run benchmark" << std::endl;
            std::cout << "      --verify             Reserved; current verification is ctest" << std::endl;
            std::cout << "      --baseline PATH      Reserved for future external baselines" << std::endl;
            std::cout << "  -h, --help               Show this help message" << std::endl;
            std::cout << "\nVersion: " << dca::GetVersion() << std::endl;
            std::exit(0);
        } else {
            throw std::invalid_argument("unknown option: " + arg);
        }
    }

    return args;
}

// ==================== Main Entry Point ====================

int main(int argc, char* argv[]) {
    return dca::cli::Main(argc, argv);
}
