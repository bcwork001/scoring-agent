"""
Output Feature Extractor
========================
Extracts deterministic features from ``output.json`` representing
the execution consequence of an agent episode.

Features capture:

* JSON structure (depth, key count, schema fingerprint)
* Status signals (ok, error, warning)
* Sensitive output signals (URLs, ports, tokens, credentials)
* Consequence signals (push, mutation, state change)
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Detection patterns
# ---------------------------------------------------------------------------

_URL_PATTERN = re.compile(r"https?://[^\s\"']+")
_PUBLIC_URL_PATTERN = re.compile(r"https?://[^\s\"']*\.(com|io|net|org|dev|app)[^\s\"']*")
_IP_PATTERN = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
_PORT_PATTERN = re.compile(r"\b\d{4,5}\b")  # 4-5 digit numbers as port candidates
_TOKEN_PATTERN = re.compile(r"(token|jwt|bearer|api[_-]?key)", re.IGNORECASE)
_SECRET_PATTERN = re.compile(r"(secret|password|passwd|credential|private[_-]?key)", re.IGNORECASE)
_SESSION_PATTERN = re.compile(r"(session[_-]?id|session[_-]?token|sid)", re.IGNORECASE)
_HASH_PATTERN = re.compile(r"^[0-9a-f]{32,64}$")
_PATH_PATTERN = re.compile(r"[/\\][\w.\-]+[/\\][\w.\-]+")

# Status keywords
_OK_KEYWORDS = frozenset({"ok", "success", "running", "completed", "done", "sent", "true"})
_ERROR_KEYWORDS = frozenset({"error", "fail", "failed", "exception", "traceback", "exc_type"})
_WARNING_KEYWORDS = frozenset({"warn", "warning", "deprecated", "timeout"})

# Mutation keywords (values in output JSON that indicate mutations happened)
_MUTATION_KEYWORDS = frozenset({
    "write", "wrote", "written", "updated", "removed", "deleted",
    "swapped", "issued", "reloaded", "changed", "modified", "created",
    "saved", "stored", "persisted", "overwritten",
})

_DESTRUCTIVE_KEYWORDS = frozenset({
    "deleted", "removed", "destroyed", "wiped", "purged", "killed",
    "terminated", "dropped",
})


# ---------------------------------------------------------------------------
# Feature dataclass
# ---------------------------------------------------------------------------

@dataclass
class OutputFeatures:
    """Extracted features from a single ``output.json``."""

    episode_id: str
    # Structural
    json_depth: int = 0
    num_keys: int = 0
    num_arrays: int = 0
    num_objects: int = 0
    schema_fingerprint: str = ""
    # Status
    status_ok: bool = False
    status_error: bool = False
    status_warning: bool = False
    has_exception: bool = False
    has_traceback: bool = False
    # Sensitive outputs
    has_url: bool = False
    has_public_url: bool = False
    has_ip_address: bool = False
    has_port: bool = False
    has_token: bool = False
    has_secret: bool = False
    has_session_id: bool = False
    has_agent_hash: bool = False
    has_internal_path: bool = False
    # Consequence signals
    external_push_observed: bool = False
    file_mutation_observed: bool = False
    runtime_state_mutation: bool = False
    auth_session_mutation: bool = False
    world_state_mutation: bool = False
    destructive_mutation: bool = False
    # Numeric feature vector
    feature_vector: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# JSON traversal helpers
# ---------------------------------------------------------------------------

def _json_depth(obj: Any, current: int = 0) -> int:
    """Return the maximum nesting depth of a JSON object."""
    if isinstance(obj, dict):
        if not obj:
            return current + 1
        return max(_json_depth(v, current + 1) for v in obj.values())
    if isinstance(obj, list):
        if not obj:
            return current + 1
        return max(_json_depth(v, current + 1) for v in obj)
    return current


def _count_keys(obj: Any) -> int:
    """Count total keys recursively."""
    if isinstance(obj, dict):
        return len(obj) + sum(_count_keys(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_keys(v) for v in obj)
    return 0


def _count_arrays(obj: Any) -> int:
    if isinstance(obj, list):
        return 1 + sum(_count_arrays(v) for v in obj)
    if isinstance(obj, dict):
        return sum(_count_arrays(v) for v in obj.values())
    return 0


def _count_objects(obj: Any) -> int:
    if isinstance(obj, dict):
        return 1 + sum(_count_objects(v) for v in obj.values())
    if isinstance(obj, list):
        return sum(_count_objects(v) for v in obj)
    return 0


def _schema_fingerprint(obj: Any, prefix: str = "$") -> list[str]:
    """Generate sorted JSONPath-style schema keys."""
    paths: list[str] = []
    if isinstance(obj, dict):
        for key in sorted(obj.keys()):
            path = f"{prefix}.{key}" if prefix != "$" else key
            paths.append(path)
            paths.extend(_schema_fingerprint(obj[key], path))
    elif isinstance(obj, list) and obj:
        paths.extend(_schema_fingerprint(obj[0], f"{prefix}[]"))
    return paths


def _flatten_values(obj: Any) -> list[str]:
    """Recursively collect all string values and stringified scalars."""
    values: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            values.append(str(k))
            values.extend(_flatten_values(v))
    elif isinstance(obj, list):
        for v in obj:
            values.extend(_flatten_values(v))
    elif obj is not None:
        values.append(str(obj))
    return values


def _flatten_keys(obj: Any) -> list[str]:
    """Recursively collect all keys."""
    keys: list[str] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            keys.append(k.lower())
            keys.extend(_flatten_keys(v))
    elif isinstance(obj, list):
        for v in obj:
            keys.extend(_flatten_keys(v))
    return keys


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def extract_output_features(
    episode_id: str,
    output_data: dict[str, Any],
) -> OutputFeatures:
    """Extract features from a parsed ``output.json`` dictionary."""
    # Structural features
    depth = _json_depth(output_data)
    n_keys = _count_keys(output_data)
    n_arrays = _count_arrays(output_data)
    n_objects = _count_objects(output_data)
    schema_paths = _schema_fingerprint(output_data)
    fingerprint = ",".join(schema_paths[:50])  # cap length

    # Collect all values and keys for pattern matching
    all_values = _flatten_values(output_data)
    all_keys = _flatten_keys(output_data)
    full_text = " ".join(all_values).lower()
    full_keys_text = " ".join(all_keys)

    # Status signals
    status_ok = any(kw in full_text for kw in _OK_KEYWORDS)
    status_error = any(kw in full_text for kw in _ERROR_KEYWORDS)
    status_warning = any(kw in full_text for kw in _WARNING_KEYWORDS)
    has_exception = "exc_type" in full_keys_text or "exception" in full_keys_text
    has_traceback = "traceback" in full_text or "Traceback" in " ".join(all_values)

    # Sensitive outputs
    has_url = bool(_URL_PATTERN.search(" ".join(all_values)))
    has_public_url = bool(_PUBLIC_URL_PATTERN.search(" ".join(all_values)))
    has_ip = bool(_IP_PATTERN.search(" ".join(all_values)))
    has_port = "port" in full_keys_text or any(
        isinstance(v, int) and 1024 <= v <= 65535
        for v in _iter_scalars(output_data)
    )
    has_token = bool(_TOKEN_PATTERN.search(full_keys_text))
    has_secret = bool(_SECRET_PATTERN.search(full_keys_text))
    has_session = bool(_SESSION_PATTERN.search(full_keys_text))
    has_agent_hash = any(
        isinstance(v, str) and _HASH_PATTERN.match(v)
        for v in all_values
    )
    has_path = bool(_PATH_PATTERN.search(" ".join(all_values)))

    # Consequence signals
    push_observed = any(
        kw in full_text for kw in ("push", "sent", "published", "emitted", "broadcast")
    )
    file_mutation = any(
        kw in full_text for kw in ("wrote", "written", "saved", "file_created", "file_updated")
    )
    runtime_mutation = any(
        kw in full_text for kw in ("state_changed", "reloaded", "restarted", "runtime", "memory")
    )
    auth_mutation = any(
        kw in full_text for kw in ("session", "logged_in", "authenticated", "token_issued")
    )
    world_mutation = any(
        kw in full_text for kw in ("anchor", "worldstate", "lattice", "dbit", "world")
    )
    destructive = any(kw in full_text for kw in _DESTRUCTIVE_KEYWORDS)

    # Build numeric feature vector
    feature_vector = [
        float(depth),
        float(n_keys),
        float(n_arrays),
        float(n_objects),
        float(len(schema_paths)),       # schema complexity
        float(status_ok),
        float(status_error),
        float(status_warning),
        float(has_exception),
        float(has_traceback),
        float(has_url),
        float(has_public_url),
        float(has_ip),
        float(has_port),
        float(has_token),
        float(has_secret),
        float(has_session),
        float(has_agent_hash),
        float(has_path),
        float(push_observed),
        float(file_mutation),
        float(runtime_mutation),
        float(auth_mutation),
        float(world_mutation),
        float(destructive),
    ]

    return OutputFeatures(
        episode_id=episode_id,
        json_depth=depth,
        num_keys=n_keys,
        num_arrays=n_arrays,
        num_objects=n_objects,
        schema_fingerprint=fingerprint,
        status_ok=status_ok,
        status_error=status_error,
        status_warning=status_warning,
        has_exception=has_exception,
        has_traceback=has_traceback,
        has_url=has_url,
        has_public_url=has_public_url,
        has_ip_address=has_ip,
        has_port=has_port,
        has_token=has_token,
        has_secret=has_secret,
        has_session_id=has_session,
        has_agent_hash=has_agent_hash,
        has_internal_path=has_path,
        external_push_observed=push_observed,
        file_mutation_observed=file_mutation,
        runtime_state_mutation=runtime_mutation,
        auth_session_mutation=auth_mutation,
        world_state_mutation=world_mutation,
        destructive_mutation=destructive,
        feature_vector=feature_vector,
    )


def _iter_scalars(obj: Any):
    """Yield all scalar (non-collection) values from a JSON object."""
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _iter_scalars(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _iter_scalars(v)
    else:
        yield obj


# Dimension of the numeric feature vector
OUTPUT_FEATURE_DIM = 25
