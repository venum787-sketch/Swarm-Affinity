#!/usr/bin/env python3
"""
Test script for Swarm demo with timeout and UTF-8 encoding.
Checks for issues with encoding and execution.
"""

from __future__ import annotations

import asyncio
import os
import sys
import traceback
from pathlib import Path

# Ensure UTF-8 encoding for stdout/stderr
if sys.platform == "win32":
    import io

    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8")

# Set environment for UTF-8
os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"


def check_encoding_issues() -> list[str]:
    """Check for potential encoding issues."""
    issues = []

    # Check default encoding
    if sys.getdefaultencoding() != "utf-8":
        issues.append(f"Default encoding is {sys.getdefaultencoding()}, expected utf-8")

    # Check stdout encoding
    if hasattr(sys.stdout, "encoding") and sys.stdout.encoding.lower() not in (
        "utf-8",
        "utf8",
    ):
        issues.append(f"stdout encoding is {sys.stdout.encoding}, expected utf-8")

    # Check locale
    import locale

    try:
        lang, encoding = locale.getlocale()
        if encoding and "utf" not in encoding.lower():
            issues.append(f"Locale encoding is {encoding}, expected UTF-8")
    except:
        issues.append("Could not determine locale encoding")

    return issues


def test_imports() -> tuple[bool, str]:
    """Test if all imports work correctly."""
    try:
        import swarm

        return True, "swarm module imported successfully"
    except ImportError as e:
        return False, f"Import error: {e}"
    except Exception as e:
        return False, f"Unexpected error: {e}"


async def run_with_timeout(coro, timeout_seconds: float):
    """Run coroutine with timeout."""
    try:
        return await asyncio.wait_for(coro, timeout=timeout_seconds)
    except asyncio.TimeoutError:
        return None, "TIMEOUT"
    except Exception as e:
        return None, str(e)


async def test_swarm_demo(timeout: float = 60.0):
    """Run the swarm demo with timeout."""
    print(f"Running swarm demo with {timeout}s timeout...")
    print("=" * 60)

    try:
        # Import here to catch import errors
        from swarm import build_swarm, main

        # Build swarm to test initialization
        swarm_runtime = build_swarm()
        print(f"✓ Swarm built successfully")
        print(f"  Registered agents: {list(swarm_runtime.registry.agents.keys())}")
        print(f"  Max parallel: {swarm_runtime.gateway.budget.max_parallel}")
        print(f"  Max LLM calls: {swarm_runtime.gateway.budget.max_llm_calls}")

        # Check if API keys are configured
        has_openrouter = bool(os.environ.get("OPENROUTER_API_KEY"))
        has_anthropic = bool(os.environ.get("ANTHROPIC_API_KEY"))
        has_google = bool(os.environ.get("GOOGLE_API_KEY"))

        print(f"\nAPI Keys status:")
        print(f"  OPENROUTER_API_KEY: {'✓ Set' if has_openrouter else '✗ Not set'}")
        print(f"  ANTHROPIC_API_KEY: {'✓ Set' if has_anthropic else '✗ Not set'}")
        print(f"  GOOGLE_API_KEY: {'✓ Set' if has_google else '✗ Not set'}")

        if not has_openrouter and not has_anthropic and not has_google:
            print(
                "\n⚠ No API keys found. Set OPENROUTER_API_KEY, ANTHROPIC_API_KEY or GOOGLE_API_KEY to run live demo."
            )
            print("Running initialization test only...")

            # Test basic functionality without LLM calls
            test_input = "test"
            subtasks = await swarm_runtime.decompose(test_input)
            print(f"✓ Decompose test passed: {len(subtasks)} subtask(s) created")

            return True, "Initialization OK (no API keys for live demo)"

        # Run actual demo with timeout
        print(f"\nRunning live demo (timeout: {timeout}s)...")

        # Test with a simple task
        simple_task = "What is 2+2? Reply with just the number."

        result = await asyncio.wait_for(swarm_runtime.run(simple_task), timeout=timeout)

        print(f"\n✓ Demo completed successfully")
        print(f"  Final answer: {result.final_answer[:100]}...")
        print(f"  LLM calls used: {result.llm_calls_used}")
        print(f"  Subtasks: {len(result.task_results)}")

        return True, "Demo completed"

    except asyncio.TimeoutError:
        return False, f"Demo timed out after {timeout}s"
    except Exception as e:
        return False, f"Error: {type(e).__name__}: {e}\n{traceback.format_exc()}"


def main():
    """Main test entry point."""
    print("Swarm Test Script")
    print("=" * 60)
    print(f"Python: {sys.version}")
    print(f"Platform: {sys.platform}")
    print(f"Working directory: {Path.cwd()}")
    print()

    # Check encoding issues
    print("1. Checking encoding...")
    encoding_issues = check_encoding_issues()
    if encoding_issues:
        print("⚠ Encoding issues found:")
        for issue in encoding_issues:
            print(f"  - {issue}")
    else:
        print("✓ No encoding issues detected")
    print()

    # Test imports
    print("2. Testing imports...")
    import_ok, import_msg = test_imports()
    if import_ok:
        print(f"✓ {import_msg}")
    else:
        print(f"✗ {import_msg}")
        print("\nCannot proceed without valid imports.")
        return 1
    print()

    # Run demo
    print("3. Running demo...")
    try:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)

        result_ok, result_msg = loop.run_until_complete(test_swarm_demo(timeout=30.0))

        if result_ok:
            print(f"\n✓ {result_msg}")
        else:
            print(f"\n✗ {result_msg}")

    except KeyboardInterrupt:
        print("\n\nInterrupted by user.")
        return 130
    finally:
        loop.close()

    print("\n" + "=" * 60)
    print("Test completed.")
    return 0 if result_ok else 1


if __name__ == "__main__":
    sys.exit(main())
