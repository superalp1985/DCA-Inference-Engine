#pragma once

// DCA约束编译时检查

// 检查是否启用了fast-math（违反DCA约束）
#if defined(__FAST_MATH__) || defined(__FASTMATH__) || defined(__FASTMATH__)
#error "Fast math is not allowed in DCA builds. Please compile with -fno-fast-math"
#endif

// 检查是否定义了DCA约束标志
#if !defined(DCA_NO_FLOAT_INSTRUCTIONS) || !defined(DCA_STRICT_INTEGER_ARITHMETIC)
#error "DCA build must define DCA_NO_FLOAT_INSTRUCTIONS and DCA_STRICT_INTEGER_ARITHMETIC"
#endif

// 检查整数溢出处理
#ifndef __wrapv
#warning "DCA recommends -fwrapv flag for defined integer overflow behavior"
#endif

// 平台检查
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    // x86/x64平台 - 检查SSE/AVX支持
    #if defined(__SSE__) || defined(__AVX__)
        // 支持SIMD
    #endif
#elif defined(__aarch64__) || defined(_M_ARM64)
    // ARM64平台 - NEON支持
    #if defined(__ARM_NEON)
        // 支持NEON
    #endif
#else
    #warning "DCA has not been tested on this platform"
#endif

namespace dca {

/**
 * @brief DCA约束运行时验证
 *
 * 检查编译时和运行时是否满足DCA约束
 */
class DCAConstraints {
public:
    // 验证所有约束
    static bool Verify() {
        bool all_pass = true;

        all_pass &= VerifyNoFloatOps();
        all_pass &= VerifyIntegerArithmetic();
        all_pass &= VerifySIMDUsage();

        return all_pass;
    }

    // 获取验证报告
    static std::string GetReport() {
        std::string report;
        report += "=== DCA Constraints Verification ===\n";

        report += "\n--- Compiler Flags ---\n";
        report += "Fast Math: ";
        report += IsFastMathEnabled() ? "ENABLED (VIOLATION!)" : "Disabled\n";
        report += "Wrapv: ";
        report += IsWrapvEnabled() ? "Enabled\n" : "Disabled (WARNING)\n";

        report += "\n--- Platform ---\n";
        report += "Architecture: ";
        report += GetArchName();
        report += "\n";

        report += "SIMD Support: ";
        auto simd = GetSIMDSupport();
        for (const auto& s : simd) {
            report += s + " ";
        }
        report += "\n";

        report += "\n--- DCA Status ---\n";
        report += Verify() ? "All constraints satisfied" : "CONSTRAINTS VIOLATED!";
        report += "\n";

        return report;
    }

private:
    // 检查是否启用了fast-math
    static bool IsFastMathEnabled() {
#if defined(__FAST_MATH__) || defined(__FASTMATH__)
        return true;
#else
        return false;
#endif
    }

    // 检查是否启用了wrapv
    static bool IsWrapvEnabled() {
#ifdef __wrapv
        return true;
#else
        return false;
#endif
    }

    // 验证无浮点运算
    static bool VerifyNoFloatOps() {
        // 在运行时无法直接检查，依赖编译时检查
        return !IsFastMathEnabled();
    }

    // 验证整数算术
    static bool VerifyIntegerArithmetic() {
        // 检查整数溢出行为
        int16_t a = INT16_MAX;
        int16_t b = 1;
        volatile int16_t c = a + b;  // volatile防止优化

        // 应该回绕到INT16_MIN
        return c == INT16_MIN;
    }

    // 验证SIMD使用
    static bool VerifySIMDUsage() {
        // 检查SIMD是否可用
#if defined(__SSE2__) || defined(__AVX2__) || defined(__AVX512F__) || defined(__ARM_NEON)
        return true;
#else
        return false;  // SIMD不可用不是错误
#endif
    }

    // 获取架构名称
    static std::string GetArchName() {
#if defined(__x86_64__)
        return "x86_64";
#elif defined(__i386__)
        return "x86";
#elif defined(__aarch64__)
        return "ARM64";
#elif defined(__arm__)
        return "ARM";
#elif defined(_M_X64) || defined(_M_IX86)
        return "x86 (MSVC)";
#elif defined(_M_ARM64) || defined(_M_ARM)
        return "ARM (MSVC)";
#else
        return "Unknown";
#endif
    }

    // 获取SIMD支持列表
    static std::vector<std::string> GetSIMDSupport() {
        std::vector<std::string> simd;

#if defined(__SSE__)
        simd.push_back("SSE");
#endif
#if defined(__SSE2__)
        simd.push_back("SSE2");
#endif
#if defined(__SSE3__)
        simd.push_back("SSE3");
#endif
#if defined(__SSSE3__)
        simd.push_back("SSSE3");
#endif
#if defined(__SSE4_1__)
        simd.push_back("SSE4.1");
#endif
#if defined(__SSE4_2__)
        simd.push_back("SSE4.2");
#endif
#if defined(__AVX__)
        simd.push_back("AVX");
#endif
#if defined(__AVX2__)
        simd.push_back("AVX2");
#endif
#if defined(__AVX512F__)
        simd.push_back("AVX512F");
#endif
#if defined(__ARM_NEON)
        simd.push_back("NEON");
#endif

        return simd;
    }
};

// 初始化时验证
inline bool VerifyDCAConstraints() {
    return DCAConstraints::Verify();
}

} // namespace dca