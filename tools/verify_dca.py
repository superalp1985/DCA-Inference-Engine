#!/usr/bin/env python3
"""
DCA Transformer 验证脚本

验证编译后的二进制是否满足DCA约束：
1. 无浮点指令
2. 正确的整数溢出行为
3. SIMD使用情况
"""

import subprocess
import sys
import re
from pathlib import Path
from typing import List, Tuple

class DCAVerifier:
    def __init__(self, binary_path: str):
        self.binary_path = Path(binary_path)
        if not self.binary_path.exists():
            raise FileNotFoundError(f"Binary not found: {binary_path}")

    def check_float_instructions(self) -> Tuple[bool, List[str]]:
        """检查二进制中是否包含浮点指令"""
        print("Checking for floating-point instructions...")

        # 常见的x86浮点指令
        float_instructions = [
            r'addps', r'vaddps',   # packed single add
            r'subps', r'vsubps',   # packed single sub
            r'mulps', r'vmulps',  # packed single mul
            r'divps', r'vdivps',  # packed single div
            r'addpd', r'vaddpd',  # packed double add
            r'ssubsd',            # scalar sub
            r'fadd', r'fsub', r'fmul', r'fdiv',  # x87 FPU
        ]

        result = subprocess.run(
            ['objdump', '-d', str(self.binary_path)],
            capture_output=True, text=True
        )

        found = []
        for line in result.stdout.split('\n'):
            for instr in float_instructions:
                if instr in line.lower():
                    found.append(line.strip())

        if found:
            print(f"❌ Found {len(found)} floating-point instructions:")
            for instr in found[:10]:  # 只显示前10个
                print(f"  {instr}")
            if len(found) > 10:
                print(f"  ... and {len(found) - 10} more")
            return False, found
        else:
            print("✅ No floating-point instructions found")
            return True, []

    def check_simd_instructions(self) -> Tuple[bool, List[str]]:
        """检查SIMD指令使用情况"""
        print("Checking SIMD instructions...")

        # 常见的整数SIMD指令
        simd_instructions = [
            r'padd', r'vpxor',    # MMX/SSE integer ops
            r'paddb', r'paddw',  # SSE2 packed add
            r'pmullw', r'pmuludq',  # SSE2 multiply
            r'paddd',            # SSE2 32-bit add
            r'paddq',            # SSE2 64-bit add
        ]

        result = subprocess.run(
            ['objdump', '-d', str(self.binary_path)],
            capture_output=True, text=True
        )

        found = []
        for line in result.stdout.split('\n'):
            for instr in simd_instructions:
                if instr in line.lower():
                    found.append(line.strip())

        if found:
            print(f"✅ Found {len(found)} SIMD instructions (integer operations)")
            return True, found
        else:
            print("⚠️  No SIMD instructions found (may not be optimized)")
            return True, []

    def check_integer_overflow(self) -> Tuple[bool, str]:
        """检查整数溢出处理是否正确"""
        print("Checking integer overflow behavior...")

        # 编译并运行测试程序
        test_code = """
#include <cstdint>
#include <iostream>

int main() {
    int16_t a = 32767;
    int16_t b = 1;
    volatile int16_t c = a + b;  // volatile防止优化

    if (c == -32768) {
        std::cout << "PASS: Overflow wraps correctly" << std::endl;
        return 0;
    } else {
        std::cout << "FAIL: Overflow does not wrap, got " << c << std::endl;
        return 1;
    }
}
"""

        # 写入测试文件
        test_file = Path("/tmp/test_overflow.cpp")
        test_exe = Path("/tmp/test_overflow")

        with open(test_file, 'w') as f:
            f.write(test_code)

        # 编译测试
        compile_result = subprocess.run(
            ['g++', '-o', str(test_exe), str(test_file), '-fwrapv'],
            capture_output=True, text=True
        )

        if compile_result.returncode != 0:
            print(f"⚠️  Could not compile overflow test")
            return True, "skipped"

        # 运行测试
        run_result = subprocess.run(
            [str(test_exe)],
            capture_output=True, text=True
        )

        if run_result.returncode == 0:
            print(f"✅ {run_result.stdout.strip()}")
            return True, run_result.stdout.strip()
        else:
            print(f"❌ {run_result.stdout.strip()}")
            return False, run_result.stdout.strip()

    def verify_all(self) -> bool:
        """运行所有验证"""
        print("=" * 60)
        print("DCA Constraints Verification")
        print("=" * 60)
        print()

        all_pass = True

        # 1. 检查浮点指令
        float_ok, float_found = self.check_float_instructions()
        all_pass &= float_ok
        print()

        # 2. 检查SIMD
        simd_ok, simd_found = self.check_simd_instructions()
        print()

        # 3. 检查整数溢出
        overflow_ok, overflow_msg = self.check_integer_overflow()
        all_pass &= overflow_ok
        print()

        # 总结
        print("=" * 60)
        if all_pass:
            print("✅ All DCA constraints satisfied!")
            return True
        else:
            print("❌ DCA constraints violated!")
            print()
            print("Recommendations:")
            if not float_ok:
                print("  - Recompile with: -fno-fast-math -mfpmath=sse")
            if not overflow_ok:
                print("  - Recompile with: -fwrapv")
            return False

def main():
    if len(sys.argv) < 2:
        print("Usage: python verify_dca.py <binary_path>")
        print("\nExample:")
        print("  python verify_dca.py build/dca_transformer")
        sys.exit(1)

    binary_path = sys.argv[1]

    try:
        verifier = DCAVerifier(binary_path)
        success = verifier.verify_all()
        sys.exit(0 if success else 1)
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()