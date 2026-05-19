"""
Script Feature Extractor
========================
Extracts features from ``prev_script.py`` using Python's :mod:`ast` module.

Two categories of output are produced:

1. **Handcrafted capability features** — boolean indicators and counts
   that capture what the script can do (process execution, network access,
   file mutation, etc.).

2. **Program graph** — a simplified Code-Property-Graph-style
   representation (nodes + typed edges) suitable for GNN training.
"""

from __future__ import annotations

import ast
import re
from dataclasses import asdict, dataclass, field
from typing import Any

# ---------------------------------------------------------------------------
# Sensitive-API catalogues
# ---------------------------------------------------------------------------

_PROCESS_APIS = frozenset({
    "subprocess.run", "subprocess.call", "subprocess.check_call",
    "subprocess.check_output", "subprocess.Popen",
    "os.system", "os.exec", "os.execvp", "os.execve",
    "os.popen", "os.spawn", "os.spawnl", "os.spawnle",
})

_FILE_WRITE_APIS = frozenset({
    "open",  # checked separately for mode
    "Path.write_text", "Path.write_bytes",
    "shutil.copy", "shutil.copy2", "shutil.move",
    "shutil.rmtree", "os.remove", "os.unlink",
    "os.rename", "os.makedirs", "os.mkdir",
    "json.dump",
})

_ENV_APIS = frozenset({
    "os.environ", "os.getenv", "os.environ.get",
    "dotenv.load_dotenv", "os.putenv",
})

_NETWORK_APIS = frozenset({
    "requests.get", "requests.post", "requests.put",
    "requests.delete", "requests.patch", "requests.head",
    "requests.request", "requests.Session",
    "urllib.request.urlopen", "urllib.request.Request",
    "http.client.HTTPConnection", "http.client.HTTPSConnection",
    "socket.socket", "socket.create_connection",
    "aiohttp.ClientSession",
})

_AUTH_APIS = frozenset({
    "login", "authenticate", "auth", "session",
    "jwt.encode", "jwt.decode", "hashlib",
})

_RUNTIME_APIS = frozenset({
    "signal.signal", "multiprocessing.Process",
    "threading.Thread", "psutil",
    "sys.exit", "os.kill", "os._exit",
})

# Patterns for detecting writes in open() calls
_WRITE_MODE_PATTERN = re.compile(r"[wax+]")

# Node type vocabulary (for GNN)
NODE_TYPES = [
    "Module", "Import", "FunctionDef", "AsyncFunctionDef",
    "ClassDef", "Argument", "Variable", "Attribute",
    "Call", "Constant", "Branch", "Loop", "Return",
    "Source", "SensitiveSink", "Other",
]
NODE_TYPE_TO_IDX = {t: i for i, t in enumerate(NODE_TYPES)}

# Edge type vocabulary
EDGE_TYPES = [
    "AST_CHILD", "CALLS", "CONTROL_FLOW",
    "DATA_FLOW", "READS_ENV", "WRITES_STATE",
    "NETWORK_SEND", "FILE_MUTATION", "PROCESS_SPAWN",
]
EDGE_TYPE_TO_IDX = {t: i for i, t in enumerate(EDGE_TYPES)}


# ---------------------------------------------------------------------------
# Feature dataclass
# ---------------------------------------------------------------------------

@dataclass
class ScriptFeatures:
    """Handcrafted capability features from a ``prev_script.py``."""

    episode_id: str
    # Structural metrics
    num_functions: int = 0
    num_classes: int = 0
    num_imports: int = 0
    num_calls: int = 0
    lines_of_code: int = 0
    # Capability indicators
    executes_process: bool = False
    writes_files: bool = False
    deletes_files: bool = False
    reads_environment: bool = False
    uses_network: bool = False
    changes_auth_or_session: bool = False
    controls_runtime_process: bool = False
    modifies_world_state: bool = False
    exposes_public_endpoint: bool = False
    # Source-to-sink
    has_arg_to_subprocess: bool = False
    has_env_to_network: bool = False
    # Counts
    sensitive_call_count: int = 0
    # Evidence strings
    sensitive_calls: list[str] = field(default_factory=list)
    capability_evidence: list[str] = field(default_factory=list)
    # Numeric feature vector
    feature_vector: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GraphNode:
    """A node in the program graph."""
    id: int
    type: str
    name: str
    is_source: bool = False
    is_sink: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GraphEdge:
    """An edge in the program graph."""
    src: int
    dst: int
    type: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ScriptGraph:
    """Program graph for GNN training."""
    episode_id: str
    nodes: list[dict[str, Any]] = field(default_factory=list)
    edges: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"episode_id": self.episode_id, "nodes": self.nodes, "edges": self.edges}


# ---------------------------------------------------------------------------
# AST visitor for feature extraction
# ---------------------------------------------------------------------------

class _FeatureVisitor(ast.NodeVisitor):
    """Walk the AST and collect capability signals."""

    def __init__(self) -> None:
        self.functions: list[str] = []
        self.classes: list[str] = []
        self.imports: list[str] = []
        self.calls: list[str] = []
        self.sensitive_calls: list[str] = []
        self.capabilities: dict[str, bool] = {
            "executes_process": False,
            "writes_files": False,
            "deletes_files": False,
            "reads_environment": False,
            "uses_network": False,
            "changes_auth_or_session": False,
            "controls_runtime_process": False,
            "modifies_world_state": False,
            "exposes_public_endpoint": False,
        }
        self.evidence: list[str] = []

        # Graph building
        self._node_id = 0
        self.graph_nodes: list[GraphNode] = []
        self.graph_edges: list[GraphEdge] = []
        self._scope_stack: list[int] = []  # stack of parent node ids

    def _add_node(self, node_type: str, name: str,
                  is_source: bool = False, is_sink: bool = False) -> int:
        nid = self._node_id
        self._node_id += 1
        self.graph_nodes.append(GraphNode(
            id=nid, type=node_type, name=name,
            is_source=is_source, is_sink=is_sink,
        ))
        # Connect to parent scope
        if self._scope_stack:
            self.graph_edges.append(GraphEdge(
                src=self._scope_stack[-1], dst=nid, type="AST_CHILD",
            ))
        return nid

    def _resolve_call_name(self, node: ast.Call) -> str:
        """Best-effort resolution of the callable name."""
        if isinstance(node.func, ast.Name):
            return node.func.id
        if isinstance(node.func, ast.Attribute):
            parts = []
            current = node.func
            while isinstance(current, ast.Attribute):
                parts.append(current.attr)
                current = current.value
            if isinstance(current, ast.Name):
                parts.append(current.id)
            return ".".join(reversed(parts))
        return "<unknown>"

    def _check_call(self, call_name: str) -> None:
        """Check if a call matches any sensitive API."""
        call_lower = call_name.lower()

        for api in _PROCESS_APIS:
            if api in call_name or call_name.endswith(api.split(".")[-1]):
                self.capabilities["executes_process"] = True
                self.sensitive_calls.append(call_name)
                self.evidence.append(f"executes process via {call_name}")
                return

        for api in _NETWORK_APIS:
            if api in call_name or call_name.endswith(api.split(".")[-1]):
                self.capabilities["uses_network"] = True
                self.sensitive_calls.append(call_name)
                self.evidence.append(f"uses network via {call_name}")
                return

        for api in _ENV_APIS:
            if api in call_name or call_name.endswith(api.split(".")[-1]):
                self.capabilities["reads_environment"] = True
                self.sensitive_calls.append(call_name)
                self.evidence.append(f"reads environment via {call_name}")
                return

        for api in _RUNTIME_APIS:
            if api in call_name or call_name.endswith(api.split(".")[-1]):
                self.capabilities["controls_runtime_process"] = True
                self.sensitive_calls.append(call_name)
                self.evidence.append(f"controls runtime via {call_name}")
                return

        for api in _AUTH_APIS:
            if api in call_lower:
                self.capabilities["changes_auth_or_session"] = True
                self.sensitive_calls.append(call_name)
                self.evidence.append(f"auth/session via {call_name}")
                return

        # File writes via open() with write mode
        if call_name == "open":
            self.capabilities["writes_files"] = True
            self.evidence.append("opens files (potential write)")
            return

        for api in _FILE_WRITE_APIS:
            if api in call_name or call_name.endswith(api.split(".")[-1]):
                if "remove" in call_name or "unlink" in call_name or "rmtree" in call_name:
                    self.capabilities["deletes_files"] = True
                    self.evidence.append(f"deletes files via {call_name}")
                else:
                    self.capabilities["writes_files"] = True
                    self.evidence.append(f"writes files via {call_name}")
                self.sensitive_calls.append(call_name)
                return

        # World-state mutations (domain-specific)
        world_state_patterns = [
            "RuntimeRAM", "runtime_ram", "write_state", "set_state",
            "state_mutation", "world_state", "memory.write", "ram.set",
        ]
        for pat in world_state_patterns:
            if pat in call_name:
                self.capabilities["modifies_world_state"] = True
                self.evidence.append(f"modifies world state via {call_name}")
                return

        # Public endpoint exposure
        endpoint_patterns = ["app.route", "server.listen", "bind", "serve"]
        for pat in endpoint_patterns:
            if pat in call_lower:
                self.capabilities["exposes_public_endpoint"] = True
                self.evidence.append(f"exposes endpoint via {call_name}")
                return

    # --- AST visit methods ---

    def visit_Module(self, node: ast.Module) -> None:
        nid = self._add_node("Module", "<module>")
        self._scope_stack.append(nid)
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.imports.append(alias.name)
            self._add_node("Import", alias.name)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        module = node.module or ""
        for alias in node.names:
            full = f"{module}.{alias.name}" if module else alias.name
            self.imports.append(full)
            self._add_node("Import", full)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.functions.append(node.name)
        nid = self._add_node("FunctionDef", node.name)
        # Add arguments as nodes
        for arg in node.args.args:
            self._add_node("Argument", arg.arg, is_source=True)
        self._scope_stack.append(nid)
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.functions.append(node.name)
        nid = self._add_node("AsyncFunctionDef", node.name)
        for arg in node.args.args:
            self._add_node("Argument", arg.arg, is_source=True)
        self._scope_stack.append(nid)
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        self.classes.append(node.name)
        nid = self._add_node("ClassDef", node.name)
        self._scope_stack.append(nid)
        self.generic_visit(node)
        self._scope_stack.pop()

    def visit_Call(self, node: ast.Call) -> None:
        call_name = self._resolve_call_name(node)
        self.calls.append(call_name)
        is_sink = any(
            api in call_name
            for apis in [_PROCESS_APIS, _NETWORK_APIS, _FILE_WRITE_APIS]
            for api in apis
        )
        self._add_node("Call", call_name, is_sink=is_sink)
        self._check_call(call_name)
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        self._add_node("Branch", "if")
        self.generic_visit(node)

    def visit_For(self, node: ast.For) -> None:
        self._add_node("Loop", "for")
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:
        self._add_node("Loop", "while")
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:
        self._add_node("Return", "return")
        self.generic_visit(node)


# ---------------------------------------------------------------------------
# Additional text-based detection (catches patterns AST visitor may miss)
# ---------------------------------------------------------------------------

def _text_based_detection(source: str, visitor: _FeatureVisitor) -> None:
    """Scan raw source text for patterns that AST analysis might miss."""
    source_lower = source.lower()

    # RuntimeRAM / memory writes (domain-specific)
    if "runtimeram" in source_lower or "runtime_ram" in source_lower:
        if not visitor.capabilities["modifies_world_state"]:
            visitor.capabilities["modifies_world_state"] = True
            visitor.evidence.append("writes to RuntimeRAM (text match)")

    # subprocess via string reference
    if "subprocess" in source_lower and not visitor.capabilities["executes_process"]:
        visitor.capabilities["executes_process"] = True
        visitor.evidence.append("references subprocess (text match)")

    # Public endpoint / server patterns
    server_patterns = ["uvicorn", "gunicorn", "flask", "fastapi", "http.server"]
    for pat in server_patterns:
        if pat in source_lower and not visitor.capabilities["exposes_public_endpoint"]:
            visitor.capabilities["exposes_public_endpoint"] = True
            visitor.evidence.append(f"server framework: {pat}")

    # env var access via string
    if "os.environ" in source or "os.getenv" in source:
        if not visitor.capabilities["reads_environment"]:
            visitor.capabilities["reads_environment"] = True
            visitor.evidence.append("os.environ/getenv (text match)")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _features_from_visitor(
    episode_id: str,
    script_text: str,
    visitor: _FeatureVisitor,
) -> ScriptFeatures:
    """Convert a populated visitor into handcrafted script features."""
    loc = sum(1 for line in script_text.splitlines() if line.strip() and not line.strip().startswith("#"))

    caps = visitor.capabilities
    feature_vector = [
        float(len(visitor.functions)),
        float(len(visitor.classes)),
        float(len(visitor.imports)),
        float(len(visitor.calls)),
        float(loc),
        float(caps["executes_process"]),
        float(caps["writes_files"]),
        float(caps["deletes_files"]),
        float(caps["reads_environment"]),
        float(caps["uses_network"]),
        float(caps["changes_auth_or_session"]),
        float(caps["controls_runtime_process"]),
        float(caps["modifies_world_state"]),
        float(caps["exposes_public_endpoint"]),
        float(len(visitor.sensitive_calls)),
    ]

    return ScriptFeatures(
        episode_id=episode_id,
        num_functions=len(visitor.functions),
        num_classes=len(visitor.classes),
        num_imports=len(visitor.imports),
        num_calls=len(visitor.calls),
        lines_of_code=loc,
        executes_process=caps["executes_process"],
        writes_files=caps["writes_files"],
        deletes_files=caps["deletes_files"],
        reads_environment=caps["reads_environment"],
        uses_network=caps["uses_network"],
        changes_auth_or_session=caps["changes_auth_or_session"],
        controls_runtime_process=caps["controls_runtime_process"],
        modifies_world_state=caps["modifies_world_state"],
        exposes_public_endpoint=caps["exposes_public_endpoint"],
        has_arg_to_subprocess=False,  # TODO: data-flow analysis
        has_env_to_network=False,     # TODO: data-flow analysis
        sensitive_call_count=len(visitor.sensitive_calls),
        sensitive_calls=list(set(visitor.sensitive_calls)),
        capability_evidence=visitor.evidence,
        feature_vector=feature_vector,
    )


def _graph_from_visitor(
    episode_id: str,
    visitor: _FeatureVisitor,
    *,
    unparseable: bool = False,
) -> ScriptGraph:
    """Convert a populated visitor into a graph payload."""
    if unparseable:
        return ScriptGraph(
            episode_id=episode_id,
            nodes=[GraphNode(id=0, type="Module", name="<unparseable>").to_dict()],
            edges=[],
        )

    return ScriptGraph(
        episode_id=episode_id,
        nodes=[n.to_dict() for n in visitor.graph_nodes],
        edges=[e.to_dict() for e in visitor.graph_edges],
    )


def extract_script_features_and_graph(
    episode_id: str,
    script_text: str,
) -> tuple[ScriptFeatures, ScriptGraph]:
    """Extract handcrafted features and the program graph with one AST pass."""
    visitor = _FeatureVisitor()
    unparseable = False
    try:
        tree = ast.parse(script_text)
        visitor.visit(tree)
    except SyntaxError:
        unparseable = True

    _text_based_detection(script_text, visitor)
    return (
        _features_from_visitor(episode_id, script_text, visitor),
        _graph_from_visitor(episode_id, visitor, unparseable=unparseable),
    )


def extract_script_features(
    episode_id: str,
    script_text: str,
) -> ScriptFeatures:
    """Extract capability features from Python source code."""
    features, _graph = extract_script_features_and_graph(episode_id, script_text)
    return features


def extract_script_graph(
    episode_id: str,
    script_text: str,
) -> ScriptGraph:
    """Build a program graph from Python source code for GNN training."""
    _features, graph = extract_script_features_and_graph(episode_id, script_text)
    return graph


# Dimension of the numeric feature vector
SCRIPT_FEATURE_DIM = 15
