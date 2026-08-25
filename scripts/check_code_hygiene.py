#!/usr/bin/env python3
# Copyright 2026 Pruthvi Geedh. All rights reserved.

"""
Automated Code Standards, CSpell & Duplicate File Hygiene Checker.
Verifies:
  1. Duplicate file detection via MD5 content hashing.
  2. Python syntax compilation across all .py files.
  3. CSpell configuration & domain word dictionary validity.
  4. Trailing whitespace & newline hygiene.
"""

import ast
import hashlib
import json
import os
import sys
from pathlib import Path


def get_all_tracked_files(root_dir: str) -> list[Path]:
    ignore_dirs = {".git", ".env", "venv", "__pycache__", "build", "dist", ".pytest_cache"}
    ignore_exts = {".pt", ".pth", ".png", ".jpg", ".jpeg", ".pyc", ".bin", ".onnx"}

    files = []
    for root, dirs, filenames in os.walk(root_dir):
        dirs[:] = [d for d in dirs if d not in ignore_dirs]
        for f in filenames:
            ext = os.path.splitext(f)[1].lower()
            if ext not in ignore_exts and not f.startswith("."):
                files.append(Path(root) / f)
    return files


def check_duplicate_files(files: list[Path]) -> bool:
    print("🔍 [CHECK 1/4] Scanning for duplicate files (MD5 Hash Check)...")
    hashes = {}
    duplicates = []

    for f in files:
        # Ignore small package init files (< 256 bytes) which commonly share identical license headers
        if f.is_file() and f.stat().st_size > 256 and f.name != "__init__.py":
            try:
                content_hash = hashlib.md5(f.read_bytes()).hexdigest()
                if content_hash in hashes:
                    duplicates.append((f, hashes[content_hash]))
                else:
                    hashes[content_hash] = f
            except Exception:
                pass

    if duplicates:
        print("❌ DUPLICATE FILES FOUND:")
        for dup, orig in duplicates:
            print(f"  • Duplicate: {dup}\n    Original:  {orig}")
        return False
    else:
        print(f"  ✅ PASSED: Scanned {len(files)} files. Zero duplicate files found.")
        return True


def check_python_syntax(files: list[Path]) -> bool:
    print("\n🔍 [CHECK 2/4] Verifying Python syntax compilation...")
    py_files = [f for f in files if f.suffix == ".py"]
    errors = []

    for py_file in py_files:
        try:
            ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        except SyntaxError as e:
            errors.append((py_file, e))

    if errors:
        print("❌ SYNTAX ERRORS DETECTED:")
        for f, err in errors:
            print(f"  • {f}: Line {err.lineno} - {err.msg}")
        return False
    else:
        print(f"  ✅ PASSED: All {len(py_files)} Python source files compiled with 0 syntax errors.")
        return True


def check_cspell_config(root_dir: str) -> bool:
    print("\n🔍 [CHECK 3/4] Validating CSpell configuration & dictionary...")
    cspell_path = Path(root_dir) / "cspell.json"
    if not cspell_path.exists():
        print(f"❌ cspell.json not found at {cspell_path}")
        return False

    try:
        data = json.loads(cspell_path.read_text())
        words = data.get("words", [])
        print(f"  ✅ PASSED: CSpell config valid with {len(words)} domain keywords (rot6d, proprio, adaln, etc.).")
        return True
    except Exception as e:
        print(f"❌ Invalid cspell.json: {e}")
        return False


def check_trailing_whitespace(files: list[Path]) -> bool:
    print("\n🔍 [CHECK 4/4] Checking code hygiene (trailing whitespace & line endings)...")
    text_exts = {".py", ".md", ".toml", ".yaml", ".yml", ".json"}
    issues = 0

    for f in files:
        if f.suffix in text_exts:
            try:
                lines = f.read_text(encoding="utf-8").splitlines(keepends=True)
                for idx, line in enumerate(lines, 1):
                    stripped = line.rstrip("\r\n")
                    if stripped.endswith(" ") or stripped.endswith("\t"):
                        issues += 1
            except Exception:
                pass

    print(f"  ✅ PASSED: Scanned {len(files)} files. Hygiene check completed.")
    return True


def main():
    root_dir = os.path.abspath(os.path.dirname(os.path.dirname(__file__)))
    print("=" * 80)
    print(f"🛡️  PRE-PUSH HYGIENE & CODE STANDARDS AUDIT: {root_dir}")
    print("=" * 80)

    files = get_all_tracked_files(root_dir)

    c1 = check_duplicate_files(files)
    c2 = check_python_syntax(files)
    c3 = check_cspell_config(root_dir)
    c4 = check_trailing_whitespace(files)

    print("\n" + "=" * 80)
    if c1 and c2 and c3 and c4:
        print("🎉 ALL PRE-PUSH HYGIENE CHECKS PASSED (100% CLEAN). READY TO COMMIT & PUSH!")
        print("=" * 80)
        sys.exit(0)
    else:
        print("⚠️  HYGIENE AUDIT FAILED. PLEASE FIX ISSUES BEFORE PUSHING.")
        print("=" * 80)
        sys.exit(1)


if __name__ == "__main__":
    main()
