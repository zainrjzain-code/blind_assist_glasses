"""Push clean BlindAssist Cloud codebase to GitHub using pure GitHub REST API (zero `git` CLI required).

Usage:
    set GITHUB_TOKEN=ghp_xxxxxxxxxxxxxxxxx
    python scripts/push_to_github.py

Strictly excludes secrets (`.env`, `firmware/esp32_camera/secrets.h`), large binaries (`*.pt`, `*.onnx`),
virtualenvs, caches, and logs — keeping the GitHub repo tiny (~300 KB) while Render's `Dockerfile.render`
fetches trained models directly from free Hugging Face Model Hub (`Ammailah/blindassist-models`).
"""

from __future__ import annotations

import base64
import os
import sys
from pathlib import Path

import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INCLUDE_DIRS = [
    "api",
    "audio",
    "backend",
    "camera",
    "config",
    "detection",
    "docs",
    "firmware",
    "intelligence",
    "mobile",
    "scripts",
    "shared",
    "tests",
    "utils",
]

INCLUDE_ROOT_FILES = [
    "Dockerfile",
    "Dockerfile.render",
    "render.yaml",
    "vercel.json",
    "requirements.txt",
    ".env.example",
    ".gitignore",
    "README.md",
]

SKIP_NAMES = {
    ".env",
    "secrets.h",
    "__pycache__",
    ".build",
    "node_modules",
    ".expo",
    "logs",
    ".git",
}

SKIP_EXTS = {
    ".pt",
    ".onnx",
    ".pyc",
    ".pyo",
    ".db",
    ".wav",
    ".mp3",
    ".bin",
    ".elf",
    ".map",
    ".jpg",
    ".jpeg",
    ".png",
    ".zip",
}


def collect_files() -> list[Path]:
    files: list[Path] = []
    for name in INCLUDE_ROOT_FILES:
        p = PROJECT_ROOT / name
        if p.is_file():
            files.append(p)
    for d in INCLUDE_DIRS:
        root = PROJECT_ROOT / d
        if not root.is_dir():
            continue
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            parts = set(p.relative_to(PROJECT_ROOT).parts)
            if parts & SKIP_NAMES:
                continue
            if p.suffix.lower() in SKIP_EXTS:
                continue
            if p.stat().st_size > 1_000_000:
                continue
            files.append(p)
    return files


def gh(method: str, url: str, token: str, **kwargs) -> requests.Response:
    headers = kwargs.pop("headers", {})
    headers.update(
        {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
    )
    return requests.request(method, url, headers=headers, timeout=30, **kwargs)


def main() -> int:
    token = (os.environ.get("GITHUB_TOKEN") or "").strip()
    if not token:
        print("ERROR: Set GITHUB_TOKEN environment variable first.")
        return 1
    repo_name = os.environ.get("GITHUB_REPO_NAME", "BlindAssist-Cloud").strip()

    u = gh("GET", "https://api.github.com/user", token)
    if u.status_code != 200:
        print("GitHub auth failed:", u.status_code, u.text[:300])
        return 1
    owner = u.json()["login"]
    print(f"[1/4] Authenticated on GitHub as '{owner}'")

    # Create or reuse public repo (required for 1-click free Render Blueprint deploy)
    r_check = gh("GET", f"https://api.github.com/repos/{owner}/{repo_name}", token)
    if r_check.status_code == 404:
        r_create = gh(
            "POST",
            "https://api.github.com/user/repos",
            token,
            json={
                "name": repo_name,
                "description": "BlindAssist 24/7 Cloud AI (YOLO11s + Pakistani UVH-26 ONNX + Offline Urdu Piper TTS) for ESP32-CAM Smart Glasses",
                "private": False,
                "auto_init": True,
            },
        )
        if r_create.status_code not in (200, 201):
            print("Failed to create repo:", r_create.status_code, r_create.text[:400])
            return 1
        repo_info = r_create.json()
        print(f"[2/4] Created public repo: {repo_info['html_url']}")
    else:
        repo_info = r_check.json()
        print(f"[2/4] Using existing repo: {repo_info['html_url']}")

    branch = repo_info.get("default_branch") or "main"
    ref_r = gh("GET", f"https://api.github.com/repos/{owner}/{repo_name}/git/ref/heads/{branch}", token)
    if ref_r.status_code != 200:
        # Repo might be completely empty; seed README via contents API
        gh(
            "PUT",
            f"https://api.github.com/repos/{owner}/{repo_name}/contents/README.md",
            token,
            json={
                "message": "Initial commit",
                "content": base64.b64encode(b"# BlindAssist Cloud\n").decode("ascii"),
            },
        )
        ref_r = gh("GET", f"https://api.github.com/repos/{owner}/{repo_name}/git/ref/heads/{branch}", token)

    base_commit_sha = ref_r.json()["object"]["sha"]
    base_commit = gh("GET", f"https://api.github.com/repos/{owner}/{repo_name}/git/commits/{base_commit_sha}", token).json()
    base_tree_sha = base_commit["tree"]["sha"]

    files = collect_files()
    print(f"[3/4] Uploading {len(files)} clean source files (zero secrets, zero large binaries)...")
    tree_entries = []
    for f in files:
        rel = f.relative_to(PROJECT_ROOT).as_posix()
        raw = f.read_bytes()
        b_res = gh(
            "POST",
            f"https://api.github.com/repos/{owner}/{repo_name}/git/blobs",
            token,
            json={"content": base64.b64encode(raw).decode("ascii"), "encoding": "base64"},
        )
        if b_res.status_code not in (200, 201):
            print(f"Blob error on {rel}:", b_res.status_code, b_res.text[:200])
            return 1
        tree_entries.append({"path": rel, "mode": "100644", "type": "blob", "sha": b_res.json()["sha"]})

    new_tree = gh(
        "POST",
        f"https://api.github.com/repos/{owner}/{repo_name}/git/trees",
        token,
        json={"base_tree": base_tree_sha, "tree": tree_entries},
    )
    if new_tree.status_code not in (200, 201):
        print("Tree error:", new_tree.status_code, new_tree.text[:300])
        return 1

    new_commit = gh(
        "POST",
        f"https://api.github.com/repos/{owner}/{repo_name}/git/commits",
        token,
        json={
            "message": "Deploy BlindAssist 24/7 Cloud (ONNX YOLO11s + Pakistani UVH-26 + Urdu Piper TTS)",
            "tree": new_tree.json()["sha"],
            "parents": [base_commit_sha],
        },
    )
    if new_commit.status_code not in (200, 201):
        print("Commit error:", new_commit.status_code, new_commit.text[:300])
        return 1

    upd = gh(
        "PATCH",
        f"https://api.github.com/repos/{owner}/{repo_name}/git/refs/heads/{branch}",
        token,
        json={"sha": new_commit.json()["sha"], "force": False},
    )
    if upd.status_code != 200:
        print("Ref update error:", upd.status_code, upd.text[:300])
        return 1

    repo_url = f"https://github.com/{owner}/{repo_name}"
    render_deploy_url = f"https://render.com/deploy?repo={repo_url}"
    print(f"[4/4] SUCCESS! Repo pushed: {repo_url}")
    print(f"      1-Click Free Render Deploy URL: {render_deploy_url}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
