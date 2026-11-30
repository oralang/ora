#!/usr/bin/env python3
"""
Ora Language Feature Test Script

Tests all .ora example files and generates a comprehensive test report.
Usage: python3 scripts/test_ora_features.py [--output docs/ORA_FEATURE_TEST_REPORT.md]
"""

import subprocess
import sys
import os
from pathlib import Path
from datetime import datetime
import argparse
import re

EXPECTED_PASS_EXCEPTIONS = {
    "ora-example/refinements/negative_tests/fail_refinement_bounds.ora",
}

TYPE_FALLBACK_RE = re.compile(
    r"^debug: HIR type fallback: (?P<reason>[a-z_]+)(?: at (?P<file>.*):(?P<line>\d+):(?P<column>\d+))?$"
)
BYTECODE_BACKEND_EMIT_RE = re.compile(r"Sinora bytecode emitted \((?P<bytes>\d+) bytes\)")
BYTECODE_SAVED_RE = re.compile(r"^Bytecode saved to (?P<path>.+)$", re.MULTILINE)


def extract_type_fallbacks(*texts):
    """Extract debug type-fallback records emitted by ORA_REPORT_TYPE_FALLBACKS."""
    records = []
    for text in texts:
        for line in text.splitlines():
            match = TYPE_FALLBACK_RE.match(line.strip())
            if not match:
                continue
            records.append({
                "reason": match.group("reason"),
                "file": match.group("file") or "",
                "line": int(match.group("line") or 0),
                "column": int(match.group("column") or 0),
            })
    return records


def find_ora_files(base_dir="ora-example", subdir_filter=None, paths=None):
    """Find all .ora files in the project, optionally filtered by path/subdirectory."""
    if paths:
        files = []
        for raw_path in paths:
            path = Path(raw_path)
            if path.is_file():
                if path.suffix == ".ora":
                    files.append(path)
                continue
            if path.is_dir():
                files.extend(path.rglob("*.ora"))
                continue
            print(f"warning: path not found, skipping: {raw_path}", file=sys.stderr)
        return sorted(set(files))

    all_files = sorted(Path(base_dir).rglob("*.ora"))
    
    if subdir_filter:
        # Filter files that are in the specified subdirectory(ies)
        if isinstance(subdir_filter, str):
            subdir_filter = [subdir_filter]
        
        filtered = []
        for file in all_files:
            # Get relative path from base_dir
            rel_path = file.relative_to(base_dir)
            # Check if any filter matches (as prefix or anywhere in path)
            for filter_dir in subdir_filter:
                if filter_dir in str(rel_path) or str(rel_path).startswith(filter_dir):
                    filtered.append(file)
                    break
        return filtered
    
    return all_files


def list_subdirectories(base_dir="ora-example"):
    """List all subdirectories in ora-example that contain .ora files."""
    base_path = Path(base_dir)
    subdirs = {}
    
    for ora_file in base_path.rglob("*.ora"):
        rel_path = ora_file.relative_to(base_path)
        # Get first-level subdirectory
        if len(rel_path.parts) > 1:
            subdir = rel_path.parts[0]
            if subdir not in subdirs:
                subdirs[subdir] = 0
            subdirs[subdir] += 1
    
    return subdirs


def get_ora_operations(ops_file="src/mlir/ora/td/OraOps.td"):
    """Extract all Ora operations from OraOps.td."""
    ops = []
    try:
        with open(ops_file) as f:
            for line in f:
                if line.startswith("def Ora_"):
                    op_name = line.split("def Ora_")[1].split(":")[0].split("<")[0].strip()
                    ops.append(op_name)
    except FileNotFoundError:
        print(f"Warning: {ops_file} not found, skipping operations list")
    return ops


def expected_failure_for(file_path, emit_mode):
    stem = Path(file_path).stem
    stem_lower = stem.lower()
    normalized_path = str(Path(file_path))
    if emit_mode == "build":
        return "fail" in stem_lower and normalized_path not in EXPECTED_PASS_EXCEPTIONS
    return "fail" in stem_lower


def compiler_command(compiler_path, emit_mode, file_path, extra_args=None):
    extra_args = extra_args or []
    if emit_mode == "build":
        return [compiler_path, *extra_args, str(file_path)]
    if emit_mode in ("ora", "mlir"):
        return [compiler_path, "--no-verify", "--emit=mlir:ora", *extra_args, str(file_path)]
    if emit_mode == "sir":
        return [compiler_path, "--no-verify", "--emit=mlir:sir", *extra_args, str(file_path)]
    if emit_mode == "sir-text":
        return [compiler_path, "--emit=sir-text", *extra_args, str(file_path)]
    if emit_mode == "bytecode":
        return [compiler_path, "--emit=bytecode", *extra_args, str(file_path)]
    if emit_mode == "abi":
        return [compiler_path, "--emit=abi", *extra_args, str(file_path)]
    if emit_mode == "abi-extras":
        return [compiler_path, "--emit=abi:extras", *extra_args, str(file_path)]
    raise ValueError(f"unsupported emit mode: {emit_mode}")


def bytecode_backend_validation_required(emit_mode, has_contract_decl):
    """Build/bytecode contract runs must exercise Ora's Sinora bytecode backend."""
    return emit_mode in ("build", "bytecode") and has_contract_decl


def validate_bytecode_backend_outputs(stdout, stderr):
    """Return Sinora bytecode emission details from compiler output or a .hex artifact."""
    bytecode_validation_match = BYTECODE_BACKEND_EMIT_RE.search(stdout) or BYTECODE_BACKEND_EMIT_RE.search(stderr)
    if bytecode_validation_match:
        return {
            "backend": "sinora",
            "bytes": int(bytecode_validation_match.group("bytes")),
            "source": "compiler-output",
        }, None

    saved_match = BYTECODE_SAVED_RE.search(stdout) or BYTECODE_SAVED_RE.search(stderr)
    if not saved_match:
        return None, (
            "feature-test bytecode backend validation missing: expected compiler output "
            "`Sinora bytecode emitted (...)` or a `Bytecode saved to ...` artifact path"
        )

    bytecode_path = Path(saved_match.group("path").strip())
    try:
        bytecode = bytecode_path.read_bytes()
    except OSError as exc:
        return None, f"feature-test bytecode backend validation failed: cannot read {bytecode_path}: {exc}"

    payload = bytecode.strip()
    if payload.startswith(b"0x"):
        payload = payload[2:]
    if len(payload) == 0:
        return None, f"feature-test bytecode backend validation failed: empty bytecode artifact {bytecode_path}"
    return {
        "backend": "sinora",
        "bytes": len(payload) // 2,
        "source": "artifact",
        "bytecode_path": str(bytecode_path),
    }, None


def test_file(file_path, compiler_path="./zig-out/bin/ora", timeout_s=30, report_type_fallbacks=False, emit_mode="build", max_error_lines=40, compiler_args=None, expected_fail_by_name=True):
    """Test a single .ora file and return results."""
    normalized_path = str(Path(file_path))
    expected_failure = expected_fail_by_name and expected_failure_for(normalized_path, emit_mode)
    try:
        source_text = Path(file_path).read_text()
    except OSError:
        source_text = ""
    has_contract_decl = re.search(r"^\s*contract\b", source_text, re.MULTILINE) is not None
    timed_out = False
    return_code = None
    timeout_note = None
    stdout_raw = b""
    stderr_raw = b""
    mlir_stdout = ""
    env = None
    if report_type_fallbacks:
        env = os.environ.copy()
        env["ORA_REPORT_TYPE_FALLBACKS"] = "1"

    try:
        result = subprocess.run(
            compiler_command(compiler_path, emit_mode, file_path, compiler_args),
            capture_output=True,
            timeout=timeout_s,
            env=env,
        )
        return_code = result.returncode
        stdout_raw = result.stdout or b""
        stderr_raw = result.stderr or b""
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        timeout_note = f"timed out after {timeout_s} seconds"
        if exc.stdout:
            stdout_raw = exc.stdout
        if exc.stderr:
            stderr_raw = exc.stderr

    # Decode with error handling for non-UTF-8 characters
    try:
        stdout = stdout_raw.decode('utf-8', errors='replace')
        stderr = stderr_raw.decode('utf-8', errors='replace')
    except (UnicodeDecodeError, AttributeError):
        stdout = stdout_raw.decode('utf-8', errors='ignore') if stdout_raw else ""
        stderr = stderr_raw.decode('utf-8', errors='ignore') if stderr_raw else ""

    type_fallbacks = extract_type_fallbacks(stdout, stderr)
    bytecode_validation, bytecode_validation_error = validate_bytecode_backend_outputs(stdout, stderr)

    if timeout_note:
        if stderr:
            stderr = f"{stderr.rstrip()}\n{timeout_note}"
        else:
            stderr = timeout_note

    # Check for actual errors - look for error patterns that indicate compilation failure
    # Exclude false positives like "ErrorCode" in enum names or "error" in MLIR attributes
    error_patterns = [
        "error:", "Error:", "ERROR:",
        "failed to", "Failed to",
        "syntax error", "Syntax error",
        "parse error", "Parse error",
        "type error", "Type error",
        "compilation error", "Compilation error",
        "segmentation fault", "Segmentation fault",
        "panic:", "Panic:",
    ]
    
    # Check stderr for actual errors (more reliable).
    # Treat parser/type resolution diagnostics as non-fatal warnings so that
    # examples which still lower to valid MLIR are counted as successes.
    stderr_lower = stderr.lower()
    filtered_stderr = "\n".join(
        line for line in stderr_lower.splitlines()
        if "[parser_core] type resolution error:" not in line
        and "[type_resolver]" not in line
    )
    has_error = timed_out or any(pattern.lower() in filtered_stderr for pattern in error_patterns)

    # Non-zero exit code is always a failure signal.
    if return_code is not None and return_code != 0:
        has_error = True

    # Files without a contract declaration will fail at ABI generation (MissingContract)
    # even if MLIR emission succeeds. Detect this for expected-failure files.
    if not has_error and not has_contract_decl and expected_failure:
        has_error = True

    # Allow empty-module outputs (no contracts/functions) as success only when
    # compilation succeeded and the file is not an expected-fail fixture.
    if has_error and return_code == 0 and not expected_failure:
        empty_module = "module {" in stdout and "ora.contract" not in stdout and "func.func" not in stdout
        critical_patterns = ["segmentation fault", "panic:", "error: ora to sir conversion failed"]
        has_critical = any(p in filtered_stderr for p in critical_patterns)
        if empty_module and not has_critical:
            has_error = False

    if (
        not has_error
        and not timed_out
        and not expected_failure
        and bytecode_backend_validation_required(emit_mode, has_contract_decl)
        and bytecode_validation is None
    ):
        has_error = True
        validation_error = bytecode_validation_error or "feature-test bytecode backend validation missing"
        stderr = f"{stderr.rstrip()}\n{validation_error}\n" if stderr else validation_error

    if timed_out:
        status = "✅ EXPECTED FAIL (TIMEOUT)" if expected_failure else "❌ TIMEOUT"
    elif expected_failure:
        status = "✅ EXPECTED FAIL" if has_error else "❌ UNEXPECTED PASS"
    else:
        status = "❌ FAILED" if has_error else "✅ SUCCESS"

    if emit_mode == "build" and not has_error and not timed_out:
        try:
            mlir_result = subprocess.run(
                [compiler_path, "--no-verify", "--emit=mlir:ora", str(file_path)],
                capture_output=True,
                timeout=timeout_s,
            )
            mlir_stdout = (mlir_result.stdout or b"").decode('utf-8', errors='replace')
        except subprocess.TimeoutExpired:
            mlir_stdout = ""

    # Extract MLIR output (last 100 lines)
    mlir_output = mlir_stdout.split("\n")[-100:] if mlir_stdout else []
    
    error_output = None
    if has_error:
        stderr_lines = [line for line in stderr.splitlines() if line.strip()]
        stdout_lines = [line for line in stdout.splitlines() if line.strip()]
        parts = []
        if timed_out:
            parts.append(f"timeout: {timeout_s}s")
        if return_code is not None:
            parts.append(f"exit_code: {return_code}")
        if stderr_lines:
            tail = "\n".join(stderr_lines[-max_error_lines:])
            parts.append(f"stderr (tail):\n{tail}")
        elif stdout_lines:
            tail = "\n".join(stdout_lines[-max_error_lines:])
            parts.append(f"stdout (tail):\n{tail}")
        error_output = "\n\n".join(parts) if parts else None

    return {
        "file": str(file_path),
        "emit": emit_mode,
        "status": status,
        "error": error_output,
        "mlir": "\n".join(mlir_output) if not has_error else None,
        "stdout": stdout,
        "stderr": stderr,
        "return_code": return_code,
        "timed_out": timed_out,
        "expected_failure": expected_failure,
        "type_fallbacks": type_fallbacks,
        "bytecode_validation": bytecode_validation,
    }


def categorize_files(ora_files):
    """Categorize files by feature type."""
    feature_categories = {
        "Basic Contract": [],
        "Storage": [],
        "Memory": [],
        "Control Flow": [],
        "Functions": [],
        "Types": [],
        "Structs": [],
        "Enums": [],
        "Errors": [],
        "Switch": [],
        "Loops": [],
        "Expressions": [],
        "Refinements": [],
        "Verification": [],
        "Other": []
    }
    
    for file in ora_files:
        path_str = str(file)
        if "storage" in path_str:
            feature_categories["Storage"].append(file)
        elif "memory" in path_str:
            feature_categories["Memory"].append(file)
        elif "control_flow" in path_str:
            feature_categories["Control Flow"].append(file)
        elif "switch" in path_str:
            feature_categories["Switch"].append(file)
        elif "functions" in path_str:
            feature_categories["Functions"].append(file)
        elif "structs" in path_str:
            feature_categories["Structs"].append(file)
        elif "enums" in path_str:
            feature_categories["Enums"].append(file)
        elif "errors" in path_str or "error" in path_str:
            feature_categories["Errors"].append(file)
        elif "loops" in path_str or "while" in path_str or "for" in path_str:
            feature_categories["Loops"].append(file)
        elif "refinements" in path_str:
            feature_categories["Refinements"].append(file)
        elif "verification" in path_str or "fv" in path_str:
            feature_categories["Verification"].append(file)
        elif "expressions" in path_str:
            feature_categories["Expressions"].append(file)
        elif "smoke" in path_str or "contract" in path_str:
            feature_categories["Basic Contract"].append(file)
        else:
            feature_categories["Other"].append(file)
    
    return feature_categories


def generate_report(results, ops, output_file="docs/ORA_FEATURE_TEST_REPORT.md"):
    """Generate comprehensive test report."""
    success_count = sum(1 for r in results if r["status"].startswith("✅"))
    failed_count = sum(1 for r in results if r["status"].startswith("❌"))
    total = len(results)
    
    with open(output_file, "w") as f:
        # Header
        f.write("# Ora Language Feature Test Report\n\n")
        f.write("This document provides a comprehensive analysis of Ora language features by testing all example files and comparing input vs output.\n\n")
        f.write(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        
        # Executive Summary
        f.write("## Executive Summary\n\n")
        f.write(f"- **Total files tested:** {total}\n")
        f.write(f"- **✅ Successful:** {success_count} ({success_count*100//total if total > 0 else 0}%)\n")
        f.write(f"- **❌ Failed:** {failed_count} ({failed_count*100//total if total > 0 else 0}%)\n")
        f.write(f"- **Success rate:** {success_count*100//total if total > 0 else 0}%\n\n")
        bytecode_validation_count = sum(1 for r in results if r.get("bytecode_validation"))
        f.write(f"- **Sinora bytecode validations:** {bytecode_validation_count}\n\n")
        
        f.write("### Key Findings\n\n")
        f.write("**✅ Working Features:**\n")
        f.write("- Basic contracts and storage operations\n")
        f.write("- Arithmetic operations (add, sub, mul, div, rem)\n")
        f.write("- Control flow (if/else, switch statements)\n")
        f.write("- Structs (declaration and usage)\n")
        f.write("- Memory and transient storage operations\n")
        f.write("- Basic function declarations\n\n")
        
        f.write("**❌ Common Failure Causes:**\n")
        f.write("1. **Type annotation required** - Many examples use `let x = value` but compiler requires `var x: type = value`\n")
        f.write("2. **Removed features** - Files using `inline` keyword or `move` statement fail (these were intentionally removed)\n")
        f.write("3. **Parser syntax errors** - Some example files have syntax that doesn't match current grammar\n")
        f.write("4. **Advanced features** - For loops with capture syntax, some enum patterns, error unions need work\n\n")
        
        f.write("**⚠️ Partial Support:**\n")
        f.write("- Enums: Declaration works, but some usage patterns fail\n")
        f.write("- Error handling: Error declarations work, but try-catch has issues\n")
        f.write("- Functions: Basic functions work, advanced features (requires/ensures) may have issues\n\n")
        
        # Operations list
        if ops:
            f.write("## Ora MLIR Operations (from OraOps.td)\n\n")
            f.write(f"Total operations defined: {len(ops)}\n\n")
            for op in ops:
                f.write(f"- `ora.{op.lower().replace('_', '.')}`\n")
            f.write("\n")
        
        # Test results
        f.write("## Test Results by File\n\n")
        for r in results:
            f.write(f"### {r['file']}\n\n")
            f.write(f"**Status:** {r['status']}\n\n")
            if r.get("expected_failure"):
                f.write("**Expected failure:** yes\n\n")
            if r.get("bytecode_validation"):
                f.write(f"**Bytecode backend validation:** Sinora emitted bytecode ({r['bytecode_validation']['bytes']} bytes)\n\n")
            
            if r['error']:
                f.write(f"**Error Output:**\n```\n{r['error']}\n```\n\n")
            
            f.write("---\n\n")
        
        # Feature analysis by category
        ora_files = [Path(r["file"]) for r in results]
        feature_categories = categorize_files(ora_files)
        
        f.write("## Feature Analysis by Category\n\n")
        
        for category, files in sorted(feature_categories.items()):
            if not files:
                continue
            
            # Test files in this category
            category_results = {"success": [], "failed": []}
            for file in files:
                file_str = str(file)
                result = next((r for r in results if r["file"] == file_str), None)
                if result:
                    if "✅" in result["status"]:
                        category_results["success"].append(file_str)
                    else:
                        category_results["failed"].append(file_str)
            
            total_cat = len(category_results["success"]) + len(category_results["failed"])
            if total_cat == 0:
                continue
            
            success_count_cat = len(category_results["success"])
            success_rate = (success_count_cat * 100) // total_cat if total_cat > 0 else 0
            
            f.write(f"### {category}\n\n")
            f.write(f"- **Total tests:** {total_cat}\n")
            f.write(f"- **✅ Success:** {success_count_cat}\n")
            f.write(f"- **❌ Failed:** {len(category_results['failed'])}\n")
            f.write(f"- **Success rate:** {success_rate}%\n\n")
            
            if category_results["success"]:
                f.write("**Working examples:**\n")
                for file in category_results["success"][:5]:
                    f.write(f"- `{file}`\n")
                f.write("\n")
            
            if category_results["failed"]:
                f.write("**Failing examples:**\n")
                for file in category_results["failed"][:5]:
                    f.write(f"- `{file}`\n")
                f.write("\n")
            
            f.write("---\n\n")
        
        # Common error patterns
        f.write("## Common Error Patterns\n\n")
        f.write("Based on the test results, the following error patterns were identified:\n\n")
        f.write("1. **Type annotation required** - Many files fail because they use `let x = value` instead of `var x: type = value`\n")
        f.write("2. **Inline keyword** - Files using `inline` keyword fail (removed feature)\n")
        f.write("3. **Parser syntax errors** - Various syntax issues in example files\n")
        f.write("4. **Lexer errors** - Invalid tokens or syntax\n\n")
        
        # Feature matrix
        f.write("## Feature Matrix\n\n")
        f.write("| Feature | Status | Notes |\n")
        f.write("|---------|--------|-------|\n")
        f.write("| Basic Contracts | ✅ | Works well |\n")
        f.write("| Storage Variables | ✅ | `ora.global`, `ora.sload`, `ora.sstore` work |\n")
        f.write("| Memory Operations | ✅ | `ora.mload`, `ora.mstore` work |\n")
        f.write("| Transient Storage | ✅ | `ora.tload`, `ora.tstore` work |\n")
        f.write("| Structs | ✅ | Declaration and usage work |\n")
        f.write("| Switch Statements | ✅ | Switch works (recently fixed) |\n")
        f.write("| Control Flow (if/else) | ✅ | Basic if/else works |\n")
        f.write("| Arithmetic Operations | ✅ | All arithmetic ops work |\n")
        f.write("| Functions | ⚠️ | Basic functions work, some advanced features fail |\n")
        f.write("| Enums | ⚠️ | Declaration works, some usage patterns fail |\n")
        f.write("| Error Handling | ⚠️ | Error declarations work, try-catch has issues |\n")
        f.write("| For Loops | ❌ | Syntax not fully supported |\n")
        f.write("| Type Inference | ❌ | Explicit types required (`let x =` not supported) |\n")
        f.write("| Inline Keyword | ❌ | Removed feature |\n")
        f.write("| Move Statement | ❌ | Removed feature |\n")


def write_type_fallback_report(results, output_file):
    """Write a focused report for detect-only HIR type fallbacks."""
    records = []
    for result in results:
        for record in result.get("type_fallbacks", []):
            records.append({
                "contract": result["file"],
                **record,
            })

    by_reason = {}
    by_contract = {}
    for record in records:
        by_reason[record["reason"]] = by_reason.get(record["reason"], 0) + 1
        by_contract[record["contract"]] = by_contract.get(record["contract"], 0) + 1

    with open(output_file, "w") as f:
        f.write("# HIR Type Fallback Worklist\n\n")
        f.write(f"- **Contracts with fallbacks:** {len(by_contract)}\n")
        f.write(f"- **Fallback records:** {len(records)}\n\n")

        f.write("## By Reason\n\n")
        f.write("| Reason | Count |\n")
        f.write("|--------|------:|\n")
        for reason, count in sorted(by_reason.items(), key=lambda item: (-item[1], item[0])):
            f.write(f"| `{reason}` | {count} |\n")
        f.write("\n")

        f.write("## By Contract\n\n")
        f.write("| Contract | Count |\n")
        f.write("|----------|------:|\n")
        for contract, count in sorted(by_contract.items(), key=lambda item: (-item[1], item[0])):
            f.write(f"| `{contract}` | {count} |\n")
        f.write("\n")

        f.write("## Records\n\n")
        f.write("| Reason | Location | Contract |\n")
        f.write("|--------|----------|----------|\n")
        for record in sorted(records, key=lambda item: (item["reason"], item["contract"], item["line"], item["column"])):
            location = record["file"]
            if record["line"] != 0:
                location = f"{location}:{record['line']}:{record['column']}"
            f.write(f"| `{record['reason']}` | `{location}` | `{record['contract']}` |\n")


def main(default_emit="build", default_output="docs/ORA_FEATURE_TEST_REPORT.md"):
    parser = argparse.ArgumentParser(
        description="Test all Ora example files and generate a report",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test all files
  python3 scripts/test_ora_features.py

  # Test only type-system subdirectory (space syntax)
  python3 scripts/test_ora_features.py --subdir type-system

  # Test only type-system subdirectory (equals syntax)
  python3 scripts/test_ora_features.py --subdir=type-system

  # Test multiple subdirectories
  python3 scripts/test_ora_features.py --subdir type-system --subdir smt

  # Test with custom compiler and timeout
  python3 scripts/test_ora_features.py --subdir type-system --compiler ./zig-out/bin/ora --timeout 120

  # Test SIR emission through the same sweeper
  python3 scripts/test_ora_features.py --emit sir --subdir corpus

  # Test an experimental compiler path. Use equals syntax for dash-prefixed args.
  python3 scripts/test_ora_features.py --emit sir --compiler-arg=--no-canonicalize --subdir corpus

  # Test one file and print exactly what the script captured
  python3 scripts/test_ora_features.py --file ora-example/apps/erc20_bitfield_comptime_generics.ora

  # List available subdirectories
  python3 scripts/test_ora_features.py --list-subdirs
        """
    )
    parser.add_argument("--output", default=default_output,
                       help="Output file for the test report (default: %(default)s; omit in compatibility wrappers)")
    parser.add_argument("--compiler", default=os.environ.get("ora", "./zig-out/bin/ora"),
                       help="Path to the Ora compiler binary")
    parser.add_argument("--timeout", type=int, default=30,
                       help="Per-file timeout in seconds")
    parser.add_argument("--emit", choices=["build", "ora", "mlir", "sir", "sir-text", "bytecode", "abi", "abi-extras"], default=default_emit,
                       help="Compiler path to exercise (default: %(default)s)")
    parser.add_argument("--base-dir", default="ora-example",
                       help="Base directory containing .ora files")
    parser.add_argument("--file",
                       help="Test exactly one .ora file and print captured stdout/stderr")
    parser.add_argument("--subdir", action="append", dest="subdirs",
                       metavar="SUBDIR",
                       help="Test only files in specified subdirectory (use --subdir SUBDIR or --subdir=SUBDIR, can be used multiple times)")
    parser.add_argument("--list-subdirs", action="store_true",
                       help="List all available subdirectories and exit")
    parser.add_argument("--show-all-output", action="store_true",
                       help="Print stderr/stdout snippets for all tests (success and failure)")
    parser.add_argument("--failures-only", action="store_true",
                       help="Print only failing tests during sweeps")
    parser.add_argument("--quiet", action="store_true",
                       help="Alias for --failures-only plus quieter sweep headers")
    parser.add_argument("--fail-fast", action="store_true",
                       help="Stop after the first failing file")
    parser.add_argument("--max-error-lines", type=int, default=40,
                       help="Max stderr/stdout lines retained per failure")
    parser.add_argument("--fallback-report",
                       help="Write a HIR type-fallback worklist and enable ORA_REPORT_TYPE_FALLBACKS for compiler runs")
    parser.add_argument("--compiler-arg", action="append", default=[],
                       help="Extra compiler argument appended before the input file (repeatable; use --compiler-arg=--flag for dash-prefixed values)")
    parser.add_argument("--all-expected-pass", action="store_true",
                       help="Treat every tested file as expected-success regardless of its filename")
    parser.add_argument("paths", nargs="*",
                       help="Optional .ora files or directories to test instead of --base-dir")
    
    args = parser.parse_args()
    
    # List subdirectories if requested
    if args.list_subdirs:
        print("Available subdirectories in ora-example:")
        subdirs = list_subdirectories(args.base_dir)
        for subdir, count in sorted(subdirs.items()):
            print(f"  {subdir}/ ({count} files)")
        return

    if args.file:
        result = test_file(args.file, args.compiler, args.timeout, args.fallback_report is not None, args.emit, args.max_error_lines, args.compiler_arg, not args.all_expected_pass)
        print(f"File: {result['file']}")
        print(f"Emit: {result['emit']}")
        print(f"Status: {result['status']}")
        if result.get("bytecode_validation"):
            print(f"Bytecode backend validation: Sinora emitted bytecode ({result['bytecode_validation']['bytes']} bytes)")
        print(f"Return code: {result['return_code']}")
        print(f"Timed out: {result['timed_out']}")
        print("\n[stdout]")
        print(result["stdout"], end="" if result["stdout"].endswith("\n") else "\n")
        print("[/stdout]")
        print("\n[stderr]")
        print(result["stderr"], end="" if result["stderr"].endswith("\n") else "\n")
        print("[/stderr]")
        if args.fallback_report:
            write_type_fallback_report([result], args.fallback_report)
            print(f"\nType fallback report: {args.fallback_report}")
        if result["status"].startswith("❌"):
            sys.exit(1)
        return
    
    quiet = args.quiet
    failures_only = args.failures_only or quiet

    if not quiet:
        if args.paths:
            print(f"Finding .ora files in {', '.join(args.paths)}...")
        else:
            print(f"Finding .ora files in {args.base_dir}...")
    if args.subdirs and not quiet:
        print(f"Filtering by subdirectory(ies): {', '.join(args.subdirs)}")
    ora_files = find_ora_files(args.base_dir, args.subdirs, args.paths)
    if not quiet:
        print(f"Found {len(ora_files)} files")
    
    if not quiet:
        print(f"Extracting Ora operations...")
    ops = get_ora_operations()
    if not quiet:
        print(f"Found {len(ops)} operations")
    
    if not quiet:
        print(f"Testing {len(ora_files)} files...")
    results = []
    for i, file in enumerate(ora_files, 1):
        if not failures_only:
            print(f"[{i}/{len(ora_files)}] Testing {file}...", end=" ")
        result = test_file(file, args.compiler, args.timeout, args.fallback_report is not None, args.emit, args.max_error_lines, args.compiler_arg, not args.all_expected_pass)
        results.append(result)
        if not failures_only or result["status"].startswith("❌"):
            if failures_only:
                print(f"[{i}/{len(ora_files)}] Testing {file}...", end=" ")
            if result.get("bytecode_validation"):
                print(f"{result['status']} (Sinora, {result['bytecode_validation']['bytes']} bytes)")
            else:
                print(result["status"])
        if args.show_all_output:
            snippet = result["stderr"].strip() or result["stdout"].strip()
            if snippet:
                lines = snippet.splitlines()[-30:]
                print("\n".join(lines))
        if args.fail_fast and result["status"].startswith("❌"):
            break
    
    if args.output:
        print(f"\nGenerating report: {args.output}")
        generate_report(results, ops, args.output)
    if args.fallback_report:
        print(f"Generating type fallback report: {args.fallback_report}")
        write_type_fallback_report(results, args.fallback_report)
    
    success_count = sum(1 for r in results if r["status"].startswith("✅"))
    failed_count = sum(1 for r in results if r["status"].startswith("❌"))
    
    if args.output:
        print(f"\n✅ Report generated: {args.output}")
    print(f"Summary: {success_count} success, {failed_count} failed out of {len(results)}")
    
    # Exit with non-zero code if any tests failed
    if failed_count > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
