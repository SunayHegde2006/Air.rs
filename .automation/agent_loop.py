#!/usr/bin/env python3
"""Air.rs v2.0.0 Autonomous Engineering Loop: signal ingestion, scoring, and policy enforcement."""

from __future__ import annotations

import argparse
import json
import math
import posixpath
import subprocess
import sys
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import yaml  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    yaml = None

PROTECTED_PATH_PREFIXES: tuple[str, ...] = (
    "tests/fixtures/",
    ".automation/",
    ".github/workflows/",
)

AGENT_WRITABLE_PREFIXES: tuple[str, ...] = (
    "crates/",
    "kernels/src/",
)

INTEGRATION_PACKAGES: tuple[str, ...] = (
    "langchain-air-rs",
    "llama-index-llms-air-rs",
    "pytest-air-rs",
    "air-rs-openai-shim",
    "air-rs-hf",
)

DEFAULT_POLICY: dict[str, Any] = {
    "autonomy": {
        "auto_merge_allowed": [
            "composition_arch_support",
            "bugfix_with_failing_test",
            "kernel_tuning",
            "dependency_patch_minor",
            "docs_examples_changelog",
        ],
        "escalate_always": [
            "new_primitive_implementation",
            "dependency_major",
            "public_api_breaking",
            "unsafe_ffi_boundary",
            "license_change",
            "security_advisory",
            "gate_failure_threshold",
            "oracle_disagreement",
            "feature_removal",
        ],
    },
    "budgets": {
        "agent_tokens_per_day": 2_000_000,
        "gpu_runner_minutes_per_day": 120,
        "gpu_runner_allowed_hours_local": "22:00-07:00",
        "gpu_runner_timezone": "Asia/Kolkata",
        "gpu_runner_preempt_on_user_activity": True,
        "max_open_auto_prs": 3,
        "on_exceed": "pause_and_notify",
    },
    "circuit_breakers": {
        "auto_reverts_in_7d_max": 3,
        "consecutive_gate_failures_max": 5,
        "pypi_download_drop_7d_pct_max": 30.0,
        "open_bug_issues_max": 10,
        "halt_on_fixture_hash_mismatch": True,
    },
    "protected_paths": list(PROTECTED_PATH_PREFIXES),
}


@dataclass(slots=True)
class Signal:
    """Normalized engineering signal from external or internal telemetry."""

    signal_id: str
    source: str
    title: str
    category: str
    demand: float
    severity: float
    reproducibility: float
    effort: float
    risk: float
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def score(self) -> float:
        return score_signal(self)


@dataclass(slots=True)
class TelemetryState:
    """Current loop health and daily budget counters."""

    auto_reverts_in_7d: int = 0
    consecutive_gate_failures: int = 0
    pypi_download_drop_7d_pct: float = 0.0
    open_bug_issues: int = 0
    fixture_hash_mismatch: bool = False
    tokens_used_today: int = 0
    gpu_minutes_used_today: int = 0
    open_auto_prs: int = 0


@dataclass(slots=True)
class AgentProposal:
    """Proposed autonomous change awaiting policy evaluation."""

    signal: Signal
    modified_paths: list[str]
    estimated_tokens: int = 0
    estimated_gpu_minutes: int = 0
    same_gate_failures: int = 0


@dataclass(slots=True)
class PolicyDecision:
    """Outcome of enforcing policy, protected paths, budgets, and circuit breakers."""

    status: str  # AUTO_MERGE_ELIGIBLE | ESCALATE | REJECTED | HALTED | PAUSED_BUDGET
    reasons: list[str]
    triggered_breakers: list[str] = field(default_factory=list)


def score_signal(signal: Signal) -> float:
    """Compute `(demand**0.5 * severity * reproducibility) / (effort * risk)`."""
    if signal.effort <= 0.0 or signal.risk <= 0.0:
        raise ValueError("effort and risk must be positive")
    if signal.demand < 0.0 or signal.severity < 0.0 or signal.reproducibility < 0.0:
        raise ValueError("demand, severity, and reproducibility must be non-negative")
    return (math.sqrt(signal.demand) * signal.severity * signal.reproducibility) / (
        signal.effort * signal.risk
    )


def prioritize_signals(signals: list[Signal]) -> list[Signal]:
    """Sort signals descending by priority score (ties broken deterministically by id)."""
    return sorted(signals, key=lambda s: (-score_signal(s), s.signal_id))


def fetch_json(url: str, timeout: float = 10.0) -> Any:
    """Fetch JSON payload from an API endpoint."""
    req = urllib.request.Request(url, headers={"Accept": "application/json", "User-Agent": "air-rs-agent-loop/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _load_source(source: Path | str | dict[str, Any] | list[Any]) -> Any:
    if isinstance(source, (dict, list)):
        return source
    if isinstance(source, str) and (source.startswith("http://") or source.startswith("https://")):
        return fetch_json(source)
    return json.loads(Path(source).read_text(encoding="utf-8"))


def ingest_hf_hub(source: Path | str | list[dict[str, Any]] | dict[str, Any]) -> list[Signal]:
    """Ingest HuggingFace Hub model architecture gaps weighted by downloads."""
    raw = _load_source(source)
    models = raw.get("models", raw) if isinstance(raw, dict) else raw
    signals: list[Signal] = []
    for item in models:
        if item.get("supported", False):
            continue
        arch = str(item.get("architecture", "unknown"))
        downloads = float(item.get("downloads", 0))
        primitives_ok = bool(item.get("primitives_available", True))
        signals.append(
            Signal(
                signal_id=f"hf:{item.get('id', arch)}",
                source="hf_hub",
                title=f"Support {arch} ({item.get('id', arch)})",
                category="composition_arch_support" if primitives_ok else "new_primitive_implementation",
                demand=max(downloads, 1.0),
                severity=float(item.get("severity", 2.0)),
                reproducibility=float(item.get("reproducibility", 1.0)),
                effort=float(item.get("effort", 1.5 if primitives_ok else 5.0)),
                risk=float(item.get("risk", 1.2 if primitives_ok else 3.0)),
                metadata={"architecture": arch, "downloads": downloads, "primitives_available": primitives_ok},
            )
        )
    return signals


def ingest_clickpy(source: Path | str | dict[str, Any]) -> list[Signal]:
    """Ingest PyPI/clickpy download trends and detect 7-day drops."""
    raw = _load_source(source)
    entries = raw.get("packages", [raw]) if isinstance(raw, dict) else raw
    signals: list[Signal] = []
    for item in entries:
        pkg = str(item.get("package", "air-rs"))
        d7 = float(item.get("downloads_7d", 0))
        prev = float(item.get("prev_downloads_7d", d7))
        drop_pct = float(
            item.get("drop_pct", ((prev - d7) / prev * 100.0) if prev > 0 and d7 < prev else 0.0)
        )
        if drop_pct <= 0.0:
            continue
        signals.append(
            Signal(
                signal_id=f"clickpy:{pkg}",
                source="clickpy",
                title=f"PyPI 7d download drop {drop_pct:.1f}% for {pkg}",
                category="bugfix_with_failing_test",
                demand=max(prev, d7, 1.0),
                severity=min(5.0, max(1.0, drop_pct / 10.0)),
                reproducibility=0.8,
                effort=2.0,
                risk=1.5,
                metadata={"package": pkg, "downloads_7d": d7, "prev_downloads_7d": prev, "drop_pct": drop_pct},
            )
        )
    return signals


def ingest_github_issues(source: Path | str | list[dict[str, Any]] | dict[str, Any]) -> list[Signal]:
    """Ingest GitHub issues into prioritized bug/feature signals."""
    raw = _load_source(source)
    issues = raw.get("issues", raw) if isinstance(raw, dict) else raw
    signals: list[Signal] = []
    for item in issues:
        if item.get("state", "open") != "open":
            continue
        labels = [str(lbl).lower() for lbl in item.get("labels", [])]
        is_bug = "bug" in labels
        has_repro = bool(item.get("has_repro", False))
        failing_test = bool(item.get("failing_test", False))
        reactions = float(item.get("reactions", 1))
        num = item.get("number", item.get("id", "0"))
        category = "bugfix_with_failing_test" if (is_bug and failing_test) else "composition_arch_support"
        if "breaking" in labels:
            category = "public_api_breaking"
        signals.append(
            Signal(
                signal_id=f"gh:{num}",
                source="github_issues",
                title=str(item.get("title", f"Issue #{num}")),
                category=category,
                demand=max(reactions * 100.0, 10.0),
                severity=3.0 if is_bug else 1.5,
                reproducibility=1.0 if has_repro else 0.4,
                effort=float(item.get("effort", 1.5)),
                risk=float(item.get("risk", 1.2)),
                metadata={"number": num, "labels": labels, "is_bug": is_bug, "has_repro": has_repro},
            )
        )
    return signals


def ingest_nightly_perf(source: Path | str | dict[str, Any]) -> list[Signal]:
    """Ingest nightly benchmark and gate telemetry JSON."""
    raw = _load_source(source)
    tps = float(raw.get("decode_tps", 0.0))
    baseline = float(raw.get("baseline_decode_tps", tps))
    regression_pct = ((baseline - tps) / baseline * 100.0) if baseline > 0 and tps < baseline else 0.0
    gate_failures = raw.get("gate_failures", {})
    signals: list[Signal] = []

    if regression_pct >= 5.0:
        signals.append(
            Signal(
                signal_id="perf:decode_tps_regression",
                source="nightly_perf",
                title=f"Decode TPS regression {regression_pct:.1f}% ({tps:.1f} vs {baseline:.1f})",
                category="kernel_tuning",
                demand=1000.0,
                severity=min(5.0, regression_pct / 5.0),
                reproducibility=1.0,
                effort=2.0,
                risk=1.5,
                metadata={"decode_tps": tps, "baseline_decode_tps": baseline, "regression_pct": regression_pct},
            )
        )

    for gate_name, count in gate_failures.items():
        if int(count) > 0:
            signals.append(
                Signal(
                    signal_id=f"perf:gate:{gate_name}",
                    source="nightly_perf",
                    title=f"Gate {gate_name} failed {count}x",
                    category="bugfix_with_failing_test",
                    demand=500.0,
                    severity=4.0,
                    reproducibility=1.0,
                    effort=2.0,
                    risk=1.5,
                    metadata={"gate": gate_name, "failures": int(count)},
                )
            )
    return signals


def ingest_rustsec(source: Path | str | list[dict[str, Any]] | dict[str, Any]) -> list[Signal]:
    """Ingest RustSec advisories into security signals with CVSS tracking."""
    raw = _load_source(source)
    if isinstance(raw, dict):
        if isinstance(raw.get("advisories"), list):
            advisories = raw["advisories"]
        elif isinstance(raw.get("vulnerabilities"), dict):
            advisories = raw["vulnerabilities"].get("list", [])
        else:
            advisories = []
    elif isinstance(raw, list):
        advisories = raw
    else:
        advisories = []
    signals: list[Signal] = []
    for entry in advisories:
        if not isinstance(entry, dict):
            continue
        adv = entry.get("advisory", entry) if isinstance(entry.get("advisory"), dict) else entry
        pkg = entry.get("package", {}) if isinstance(entry.get("package"), dict) else {}
        cvss_raw = adv.get("cvss", 0.0)
        cvss = float(cvss_raw) if isinstance(cvss_raw, (int, float)) else 0.0
        major = bool(adv.get("major_bump", False))
        adv_id = str(adv.get("id", "RUSTSEC-0000-0000"))
        crate = str(adv.get("crate") or pkg.get("name") or "unknown")
        category = "security_advisory" if cvss >= 7.0 else ("dependency_major" if major else "dependency_patch_minor")
        signals.append(
            Signal(
                signal_id=f"rustsec:{adv_id}",
                source="rustsec",
                title=f"{adv_id} in {crate} (CVSS {cvss:.1f})",
                category=category,
                demand=float(adv.get("dependents", 1000)),
                severity=max(cvss, 1.0),
                reproducibility=1.0,
                effort=1.0 if not major else 3.0,
                risk=2.0 if cvss >= 7.0 or major else 1.0,
                metadata={"id": adv_id, "crate": crate, "cvss": cvss, "major_bump": major},
            )
        )
    return signals


def _normalize_escalate_name(entry: str) -> str:
    return entry.split("(", 1)[0].strip()


def load_policy(policy_path: Path | None = None) -> dict[str, Any]:
    """Load `.automation/policy.yaml` if present, merging onto canonical defaults."""
    policy = json.loads(json.dumps(DEFAULT_POLICY))
    target = policy_path if policy_path is not None else Path(".automation/policy.yaml")
    if not target.is_file():
        return policy

    text = target.read_text(encoding="utf-8")
    if yaml is not None:
        loaded = yaml.safe_load(text) or {}
    else:  # pragma: no cover
        loaded = {}

    if not isinstance(loaded, dict):
        return policy

    if isinstance(loaded.get("autonomy"), dict):
        autonomy = loaded["autonomy"]
        if isinstance(autonomy.get("auto_merge_allowed"), list):
            policy["autonomy"]["auto_merge_allowed"] = [str(x) for x in autonomy["auto_merge_allowed"]]
        if isinstance(autonomy.get("escalate_always"), list):
            policy["autonomy"]["escalate_always"] = [
                _normalize_escalate_name(str(x)) for x in autonomy["escalate_always"]
            ]

    if isinstance(loaded.get("budgets"), dict):
        policy["budgets"].update(loaded["budgets"])

    if isinstance(loaded.get("protected_paths"), list):
        policy["protected_paths"] = [str(p) for p in loaded["protected_paths"]]

    cb = loaded.get("circuit_breakers")
    if isinstance(cb, dict):
        policy["circuit_breakers"].update(cb)
    elif isinstance(cb, list):
        for item in cb:
            line = str(item)
            if "auto_reverts_in_7d" in line and ">=" in line:
                policy["circuit_breakers"]["auto_reverts_in_7d_max"] = int(
                    line.split(">=")[1].split("→")[0].split("->")[0].strip()
                )
            elif "consecutive_gate_failures" in line and ">=" in line:
                policy["circuit_breakers"]["consecutive_gate_failures_max"] = int(
                    line.split(">=")[1].split("→")[0].split("->")[0].strip()
                )
            elif "pypi_download_drop_7d" in line and ">=" in line:
                val = line.split(">=")[1].split("→")[0].split("->")[0].replace("%", "").strip()
                policy["circuit_breakers"]["pypi_download_drop_7d_pct_max"] = float(val)
            elif "open_bug_issues" in line and ">=" in line:
                policy["circuit_breakers"]["open_bug_issues_max"] = int(
                    line.split(">=")[1].split("→")[0].split("->")[0].strip()
                )
            elif "fixture_hash_mismatch" in line:
                policy["circuit_breakers"]["halt_on_fixture_hash_mismatch"] = True

    return policy


def _normalize_repo_path(path_str: str) -> str | None:
    raw = path_str.replace("\\", "/").strip()
    if not raw or raw.startswith("/"):
        return None
    norm = posixpath.normpath(raw)
    if norm == "." or norm.startswith("..") or "/../" in f"/{norm}/":
        return None
    return norm


def validate_paths(
    paths: list[str],
    policy: dict[str, Any] | None = None,
    *,
    enforce_agent_scope: bool = True,
) -> list[str]:
    """Return violation messages for any protected, escaping, or out-of-scope paths."""
    cfg = policy or DEFAULT_POLICY
    protected = [p.rstrip("/") for p in cfg.get("protected_paths", PROTECTED_PATH_PREFIXES)]
    violations: list[str] = []
    for raw in paths:
        norm = _normalize_repo_path(raw)
        if norm is None:
            violations.append(f"invalid or escaping path: {raw}")
            continue
        for prefix in protected:
            if norm == prefix or norm.startswith(f"{prefix}/"):
                violations.append(f"protected path modified: {norm} (matches {prefix}/)")
                break
        else:
            if enforce_agent_scope and not any(
                norm == allowed.rstrip("/") or norm.startswith(allowed) for allowed in AGENT_WRITABLE_PREFIXES
            ):
                violations.append(f"outside agent write scope ({', '.join(AGENT_WRITABLE_PREFIXES)}): {norm}")
    return violations


def check_circuit_breakers(telemetry: TelemetryState, policy: dict[str, Any] | None = None) -> list[str]:
    """Evaluate all 16.md §7.3 circuit breakers and return triggered actions."""
    cb = (policy or DEFAULT_POLICY)["circuit_breakers"]
    triggered: list[str] = []
    if telemetry.auto_reverts_in_7d >= int(cb.get("auto_reverts_in_7d_max", 3)):
        triggered.append("halt_loop:auto_reverts_in_7d")
    if telemetry.consecutive_gate_failures >= int(cb.get("consecutive_gate_failures_max", 5)):
        triggered.append("halt_loop:consecutive_gate_failures")
    if telemetry.pypi_download_drop_7d_pct >= float(cb.get("pypi_download_drop_7d_pct_max", 30.0)):
        triggered.append("halt_releases:pypi_download_drop_7d")
    if telemetry.open_bug_issues >= int(cb.get("open_bug_issues_max", 10)):
        triggered.append("halt_new_features:open_bug_issues")
    if cb.get("halt_on_fixture_hash_mismatch", True) and telemetry.fixture_hash_mismatch:
        triggered.append("halt_immediately:fixture_hash_mismatch")
    return triggered


def evaluate_proposal(
    proposal: AgentProposal,
    policy: dict[str, Any],
    telemetry: TelemetryState,
) -> PolicyDecision:
    """Enforce protected paths, circuit breakers, budgets, and escalation rules."""
    path_violations = validate_paths(proposal.modified_paths, policy)
    if path_violations:
        return PolicyDecision(status="REJECTED", reasons=path_violations)

    breakers = check_circuit_breakers(telemetry, policy)
    if breakers:
        return PolicyDecision(
            status="HALTED",
            reasons=[f"circuit breaker triggered: {b}" for b in breakers],
            triggered_breakers=breakers,
        )

    budgets = policy["budgets"]
    budget_reasons: list[str] = []
    if telemetry.tokens_used_today + proposal.estimated_tokens > int(budgets["agent_tokens_per_day"]):
        budget_reasons.append("agent_tokens_per_day exceeded")
    if telemetry.gpu_minutes_used_today + proposal.estimated_gpu_minutes > int(budgets["gpu_runner_minutes_per_day"]):
        budget_reasons.append("gpu_runner_minutes_per_day exceeded")
    if telemetry.open_auto_prs >= int(budgets["max_open_auto_prs"]):
        budget_reasons.append("max_open_auto_prs exceeded")
    if budget_reasons:
        return PolicyDecision(status="PAUSED_BUDGET", reasons=budget_reasons)

    escalate_reasons: list[str] = []
    category = proposal.signal.category
    escalate_set = set(policy["autonomy"]["escalate_always"])
    if category == "security_advisory":
        cvss = float(proposal.signal.metadata.get("cvss", 0.0))
        if cvss >= 7.0:
            escalate_reasons.append(f"security_advisory cvss={cvss:.1f} >= 7.0")
    elif category in escalate_set:
        escalate_reasons.append(f"category requires human escalation: {category}")

    if proposal.same_gate_failures >= 3:
        escalate_reasons.append(f"gate_failure_threshold reached ({proposal.same_gate_failures} >= 3)")

    if escalate_reasons:
        return PolicyDecision(status="ESCALATE", reasons=escalate_reasons)

    if category in set(policy["autonomy"]["auto_merge_allowed"]):
        return PolicyDecision(status="AUTO_MERGE_ELIGIBLE", reasons=[f"auto_merge_allowed: {category}"])

    return PolicyDecision(status="ESCALATE", reasons=[f"category not in auto_merge_allowed: {category}"])


def _run_integration_tests(repo_root: Path) -> None:
    for pkg in INTEGRATION_PACKAGES:
        pkg_dir = repo_root / "integrations" / pkg
        tests_dir = pkg_dir / "tests"
        if not tests_dir.is_dir():
            raise AssertionError(f"Missing integration test directory: {tests_dir}")
        proc = subprocess.run(
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", "."],
            cwd=str(pkg_dir),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or "Ran 0 tests" in proc.stderr:
            raise AssertionError(
                f"Integration tests failed for {pkg} (exit {proc.returncode}):\n"
                f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )


def run_self_check(repo_root: Path) -> None:
    """Verify signal ingestion, scoring, policy, circuit breakers, and all 5 integration test suites."""
    # 1. Signal ingestion across all 5 sources
    hf = ingest_hf_hub(
        [
            {"id": "Qwen/Qwen3-Next-80B", "architecture": "qwen3_next", "downloads": 40000, "primitives_available": True},
            {"id": "meta/Llama-3-8B", "architecture": "llama", "downloads": 90000, "supported": True},
            {"id": "novel/Mamba3", "architecture": "mamba3", "downloads": 10000, "primitives_available": False},
        ]
    )
    assert len(hf) == 2 and hf[0].category == "composition_arch_support"
    assert hf[1].category == "new_primitive_implementation"

    cp = ingest_clickpy({"package": "air-rs", "downloads_7d": 1200, "prev_downloads_7d": 2000})
    assert len(cp) == 1 and abs(cp[0].metadata["drop_pct"] - 40.0) < 1e-6

    gh = ingest_github_issues(
        [{"number": 42, "title": "crash on eos", "labels": ["bug"], "reactions": 5, "has_repro": True, "failing_test": True}]
    )
    assert len(gh) == 1 and gh[0].category == "bugfix_with_failing_test"

    perf = ingest_nightly_perf(
        {"decode_tps": 85.0, "baseline_decode_tps": 100.0, "gate_failures": {"G2": 1}}
    )
    assert len(perf) == 2

    rsec = ingest_rustsec(
        [
            {"id": "RUSTSEC-2026-0001", "crate": "ring", "cvss": 8.1, "dependents": 100},
            {"id": "RUSTSEC-2026-0002", "crate": "serde", "cvss": 4.0, "dependents": 100},
        ]
    )
    assert len(rsec) == 2 and rsec[0].category == "security_advisory"

    # 2. Priority scorer exact formula check & ranking
    s_high = Signal(
        signal_id="s1",
        source="hf_hub",
        title="high",
        category="composition_arch_support",
        demand=10000.0,
        severity=3.0,
        reproducibility=1.0,
        effort=1.5,
        risk=1.0,
    )
    expected_score = (10000.0**0.5 * 3.0 * 1.0) / (1.5 * 1.0)
    assert abs(score_signal(s_high) - expected_score) < 1e-9
    ranked = prioritize_signals([*hf, *cp, *gh, *perf, *rsec, s_high])
    assert ranked[0].score >= ranked[-1].score

    # 3. Policy loading (repo file if present + explicit YAML test)
    _ = load_policy(repo_root / ".automation" / "policy.yaml")
    with tempfile.TemporaryDirectory() as tmp:
        tmp_policy = Path(tmp) / "policy.yaml"
        tmp_policy.write_text(
            "autonomy:\n"
            "  auto_merge_allowed: [composition_arch_support, bugfix_with_failing_test]\n"
            "  escalate_always: [new_primitive_implementation, security_advisory (cvss>=7)]\n"
            "budgets:\n"
            "  agent_tokens_per_day: 2000000\n"
            "  gpu_runner_minutes_per_day: 120\n"
            "  max_open_auto_prs: 3\n"
            "circuit_breakers:\n"
            "  - auto_reverts_in_7d >= 3 -> halt_loop\n"
            "  - consecutive_gate_failures >= 5 -> halt_loop\n"
            "  - pypi_download_drop_7d >= 30% -> halt_releases\n"
            "  - open_bug_issues >= 10 -> halt_new_features\n"
            "  - fixture_hash_mismatch -> halt_immediately\n",
            encoding="utf-8",
        )
        policy = load_policy(tmp_policy)
        assert policy["circuit_breakers"]["auto_reverts_in_7d_max"] == 3
        assert "security_advisory" in policy["autonomy"]["escalate_always"]

    # 4. Protected paths rejection & allowed paths acceptance
    for bad_path in (
        "tests/fixtures/llama.gguf",
        ".automation/policy.yaml",
        ".automation/agent_loop.py",
        ".github/workflows/ci.yml",
        "crates/../../.automation/peaks.toml",
        "/etc/passwd",
        "README.md",
    ):
        assert validate_paths([bad_path], policy), f"Expected rejection for {bad_path}"
        decision = evaluate_proposal(AgentProposal(signal=s_high, modified_paths=[bad_path]), policy, TelemetryState())
        assert decision.status == "REJECTED"

    good_paths = ["crates/air-core/src/qwen3.rs", "kernels/src/prefill.cu"]
    assert not validate_paths(good_paths, policy)
    ok_decision = evaluate_proposal(AgentProposal(signal=s_high, modified_paths=good_paths), policy, TelemetryState())
    assert ok_decision.status == "AUTO_MERGE_ELIGIBLE"

    # 5. Circuit breakers, escalation, and budget enforcement
    breaker_cases = [
        TelemetryState(auto_reverts_in_7d=3),
        TelemetryState(consecutive_gate_failures=5),
        TelemetryState(pypi_download_drop_7d_pct=30.0),
        TelemetryState(open_bug_issues=10),
        TelemetryState(fixture_hash_mismatch=True),
    ]
    for state in breaker_cases:
        dec = evaluate_proposal(AgentProposal(signal=s_high, modified_paths=good_paths), policy, state)
        assert dec.status == "HALTED", f"Expected HALTED for {state}"

    sec_dec = evaluate_proposal(AgentProposal(signal=rsec[0], modified_paths=good_paths), policy, TelemetryState())
    assert sec_dec.status == "ESCALATE"

    gate_esc = evaluate_proposal(
        AgentProposal(signal=s_high, modified_paths=good_paths, same_gate_failures=3),
        policy,
        TelemetryState(),
    )
    assert gate_esc.status == "ESCALATE"

    budget_dec = evaluate_proposal(
        AgentProposal(signal=s_high, modified_paths=good_paths, estimated_tokens=500),
        policy,
        TelemetryState(tokens_used_today=2_000_000),
    )
    assert budget_dec.status == "PAUSED_BUDGET"

    # 6. Run all 5 integration package unittest suites
    _run_integration_tests(repo_root)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Air.rs Autonomous Engineering Loop")
    parser.add_argument("--self-check", action="store_true", help="Run loop self-checks and integration unit tests")
    parser.add_argument("--hf-hub", type=Path, help="Path to HF Hub signal JSON")
    parser.add_argument("--github-issues", type=Path, help="Path to GitHub issues signal JSON")
    parser.add_argument("--nightly-perf", type=Path, help="Path to nightly perf JSON")
    parser.add_argument("--rustsec", type=Path, help="Path to RustSec JSON")
    parser.add_argument("--clickpy", type=Path, help="Path to clickpy JSON")
    args = parser.parse_args(argv)

    repo_root = Path(__file__).resolve().parents[1]

    if args.self_check:
        run_self_check(repo_root)
        print("AGENT_LOOP_OK")
        return 0

    signals: list[Signal] = []
    if args.hf_hub:
        signals.extend(ingest_hf_hub(args.hf_hub))
    if args.github_issues:
        signals.extend(ingest_github_issues(args.github_issues))
    if args.nightly_perf:
        signals.extend(ingest_nightly_perf(args.nightly_perf))
    if args.rustsec:
        signals.extend(ingest_rustsec(args.rustsec))
    if args.clickpy:
        signals.extend(ingest_clickpy(args.clickpy))

    ranked = prioritize_signals(signals)
    print(
        json.dumps(
            [
                {
                    "id": s.signal_id,
                    "source": s.source,
                    "category": s.category,
                    "score": round(s.score, 4),
                    "title": s.title,
                }
                for s in ranked
            ],
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
