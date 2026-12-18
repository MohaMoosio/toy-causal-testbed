"""Reproducibility stamp utilities (Part B — CausAICA RR3).

Captures git commit hash + working-tree dirty state, Python and key package versions,
preset, all simulation/method settings, seed(s), and timestamp. Stamps are embedded in
saved workspaces (`stamp.json`), displayed in collapsible 'Run details' boxes, and
written as a one-line footer/header on exported PNGs and CSVs.
"""
from __future__ import annotations

import datetime as dt
import functools
import importlib.metadata
import platform
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd

from config import PROJECT_ROOT, SimSwitches

KEY_PACKAGES: Tuple[str, ...] = (
    "numpy",
    "pandas",
    "scipy",
    "statsmodels",
    "causal-learn",
    "lingam",
    "tigramite",
    "hmmlearn",
    "scikit-learn",
    "streamlit",
    "plotly",
    "matplotlib",
)


def _find_git_executable() -> Optional[str]:
    """Locate git on PATH or standard Windows WinGet install directories."""
    found = shutil.which("git")
    if found:
        return found
    # Check user WinGet portable Git (MinGit / Git.Git)
    winget_root = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet" / "Packages"
    if winget_root.exists():
        for cand in winget_root.glob("Git.*/*/cmd/git.exe"):
            if cand.is_file():
                return str(cand)
        for cand in winget_root.glob("Git.*/cmd/git.exe"):
            if cand.is_file():
                return str(cand)
    for std in (
        Path(r"C:\Program Files\Git\cmd\git.exe"),
        Path(r"C:\Program Files (x86)\Git\cmd\git.exe"),
    ):
        if std.is_file():
            return str(std)
    return None


def _read_git_head_fallback(repo_dir: Path) -> Optional[str]:
    """Read HEAD commit hash directly from .git/ when git CLI is unavailable."""
    git_dir = repo_dir / ".git"
    head_file = git_dir / "HEAD"
    if not head_file.is_file():
        return None
    try:
        head = head_file.read_text(encoding="utf-8").strip()
        if head.startswith("ref:"):
            ref_name = head.split(":", 1)[1].strip()
            ref_path = git_dir / ref_name
            if ref_path.is_file():
                return ref_path.read_text(encoding="utf-8").strip()
            packed = git_dir / "packed-refs"
            if packed.is_file():
                for line in packed.read_text(encoding="utf-8").splitlines():
                    if not line or line.startswith("#") or line.startswith("^"):
                        continue
                    parts = line.split()
                    if len(parts) == 2 and parts[1] == ref_name:
                        return parts[0]
        elif len(head) >= 7:
            return head
    except OSError:
        return None
    return None


def get_git_info(repo_dir: Path = PROJECT_ROOT) -> Dict[str, Any]:
    """Return current git commit hash, short hash, and dirty status."""
    git_exe = _find_git_executable()
    commit_full: Optional[str] = None
    dirty: Optional[bool] = None

    if git_exe:
        try:
            r_hash = subprocess.run(
                [git_exe, "-C", str(repo_dir), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if r_hash.returncode == 0 and r_hash.stdout.strip():
                commit_full = r_hash.stdout.strip()
            r_stat = subprocess.run(
                [git_exe, "-C", str(repo_dir), "status", "--porcelain", "--untracked-files=no"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if r_stat.returncode == 0:
                dirty = bool(r_stat.stdout.strip())
        except Exception:
            pass

    if commit_full is None:
        commit_full = _read_git_head_fallback(repo_dir)

    short = commit_full[:7] if commit_full else "unknown"
    status_text = (
        "uncommitted changes"
        if dirty is True
        else ("clean" if dirty is False else "status unknown")
    )
    return {
        "commit": commit_full or "unknown",
        "commit_short": short,
        "dirty": dirty,
        "status_text": status_text,
    }


@functools.lru_cache(maxsize=1)
def get_env_versions() -> Dict[str, Any]:
    """Return Python version, OS string, and installed versions of core packages."""
    pkgs: Dict[str, str] = {}
    for name in KEY_PACKAGES:
        try:
            pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pkgs[name] = "not installed"
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": pkgs,
    }


def build_stamp(
    workspace_name: str,
    switches: SimSwitches,
    *,
    method_overrides: Optional[Dict[str, Dict[str, Any]]] = None,
    seeds: Optional[Sequence[int]] = None,
    extra: Optional[Dict[str, Any]] = None,
    repo_dir: Path = PROJECT_ROOT,
) -> Dict[str, Any]:
    """Build a complete JSON-serializable reproducibility stamp dictionary."""
    git_info = get_git_info(repo_dir)
    env_info = get_env_versions()
    seed_list = [int(s) for s in seeds] if seeds is not None else [int(switches.seed)]
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    stamp: Dict[str, Any] = {
        "timestamp": now_str,
        "workspace_name": str(workspace_name),
        "preset": str(switches.step_id),
        "seeds": seed_list,
        "git": git_info,
        "python": env_info["python"],
        "platform": env_info["platform"],
        "packages": dict(env_info["packages"]),
        "settings": switches.to_dict(),
        "method_overrides": dict(method_overrides or {}),
    }
    if extra:
        stamp["extra"] = dict(extra)
    return stamp


def format_stamp_one_line(stamp: Dict[str, Any]) -> str:
    """Format a compact one-line reproducibility stamp for PNG footers and CSV headers."""
    git = stamp.get("git", {})
    c_short = git.get("commit_short", "unknown")
    dirty_tag = " (uncommitted changes)" if git.get("dirty") is True else ""
    py_ver = stamp.get("python", "?")
    preset = stamp.get("preset", "?")
    seeds = stamp.get("seeds", [])
    if len(seeds) == 1:
        seed_txt = f"seed={seeds[0]}"
    elif len(seeds) > 1:
        seed_txt = f"seeds={seeds[0]}..{seeds[-1]} (n={len(seeds)})"
    else:
        seed_txt = "seed=?"
    sw = stamp.get("settings", {})
    n_val = sw.get("N", "?")
    kp = sw.get("Kp", "?")
    ki = sw.get("Ki", "?")
    sig = sw.get("sigma", "?")
    ts = stamp.get("timestamp", "")
    ws_name = stamp.get("workspace_name", "")
    forb = (stamp.get("method_overrides", {}).get("_physics", {}) or {}).get("forbidden_targets") or []
    forb_tag = ""
    if forb:
        forb_joined = ",".join(str(x) for x in forb)
        if len(forb_joined) > 40:
            forb_joined = forb_joined[:37] + "..."
        forb_tag = f" | no_in={forb_joined}"
    if str(preset) == "csv":
        extra = stamp.get("extra", {})
        fname = extra.get("filename", "csv")
        diff_tag = " | Δx" if extra.get("use_diff") else ""
        return (
            f"CausAICA Test Bed | ws='{ws_name}' | CSV ({fname}{diff_tag}) | N={n_val}{forb_tag} | "
            f"git={c_short}{dirty_tag} | Py {py_ver} | {ts}"
        )
    return (
        f"CausAICA Toy Test Bed | ws='{ws_name}' | Step {preset} | {seed_txt} | "
        f"N={n_val}, Kp={kp}, Ki={ki}, sigma={sig}{forb_tag} | "
        f"git={c_short}{dirty_tag} | Py {py_ver} | {ts}"
    )


def format_compare_stamp_one_line(stamps: Sequence[Dict[str, Any]]) -> str:
    """One-line reproducibility footer covering multiple compared workspaces."""
    if not stamps:
        git = get_git_info()
        dirty_tag = " (uncommitted changes)" if git.get("dirty") is True else ""
        return f"CausAICA Toy Test Bed | git={git['commit_short']}{dirty_tag} | Py {get_env_versions()['python']}"
    first = stamps[0]
    git = first.get("git", {})
    c_short = git.get("commit_short", "unknown")
    dirty_tag = " (uncommitted changes)" if git.get("dirty") is True else ""
    py_ver = first.get("python", "?")
    now_str = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ws_parts = []
    for st in stamps:
        seeds = st.get("seeds", ["?"])
        s_str = str(seeds[0]) if len(seeds) == 1 else f"{seeds[0]}..{seeds[-1]}"
        ws_parts.append(f"{st.get('workspace_name', '?')}(Step {st.get('preset', '?')},s={s_str})")
    joined = "; ".join(ws_parts)
    if len(joined) > 130:
        joined = joined[:127] + "..."
    return f"CausAICA Compare | {joined} | git={c_short}{dirty_tag} | Py {py_ver} | {now_str}"


def dataframe_to_stamped_csv(df: pd.DataFrame, stamp_line: str) -> bytes:
    """Serialize a DataFrame to UTF-8 CSV bytes with a one-line reproducibility comment header."""
    header = f"# {stamp_line}\n"
    body = df.to_csv(index=False)
    return (header + body).encode("utf-8")
