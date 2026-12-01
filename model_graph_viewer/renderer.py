"""Drawing the graph: ComputeGraph -> Graphviz DOT text -> SVG file.

Each node is drawn as a small HTML-style table: a row of input port cells,
a header with the op type and name, the attributes, and a row of output port
cells. Edges attach to the exact port cells, so the drawing shows which input
or output every arrow uses. Graphviz's `dot` program does the layout.
"""

from __future__ import annotations

import html
import re
import shutil
from pathlib import Path
from typing import Any

from .exceptions import RenderError
from .graph import ComputeGraph, Node

DEFAULT_NODE_FILLCOLOR = "#F5F5F5"  # light gray for op types not listed below

# Ops are colored by family so the shape of a model is visible at a glance:
# blue for heavy compute, purple for math, pink for activations, orange for
# reshaping data. To color a new op, add its name to a family.
_OP_FAMILY_COLORS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("#EDEADE", ("Input", "Parameter", "Output", "Result")),  # model inputs and outputs
    ("#FFE082", ("Constant",)),  # stored weights and fixed values
    ("#90CAF9", ("MatMul",)),
    ("#81D4FA", ("Convolution", "GroupConvolution")),
    ("#80DEEA", ("ScaledDotProductAttention",)),
    ("#CE93D8", ("Add",)),
    ("#B39DDB", ("Multiply", "Subtract", "Divide", "Power", "Sqrt")),
    ("#F48FB1", ("Relu", "Clamp", "Swish", "Gelu", "Sigmoid", "Tanh", "HSwish")),  # activations
    ("#EF9A9A", ("Softmax",)),
    ("#DCE775", ("ReduceMean", "ReduceSum", "ReduceProd", "ReduceMax", "MVN")),
    ("#A5D6A7", ("Split", "VariadicSplit")),
    ("#80CBC4", ("Concat",)),
    (
        "#FFCC80",  # ops that move or reshape data without doing arithmetic
        ("Reshape", "Transpose", "Squeeze", "Unsqueeze", "Broadcast", "ShapeOf", "Gather", "Slice",
         "StridedSlice"),
    ),
    ("#BCAAA4", ("ReadValue", "Assign")),  # LLM memory (KV cache) reads and writes
    ("#E0E0E0", ("Convert",)),  # type casts, e.g. fp16 -> fp32
)

# Flattened to op type -> color for direct lookup.
NODE_FILLCOLOR_BY_TYPE: dict[str, str] = {
    op_type: color for color, op_types in _OP_FAMILY_COLORS for op_type in op_types
}

# Finds a trailing ' (shared: 12)' so shortening a long label never cuts it off.
_SHARED_SUFFIX_RE = re.compile(r"( \(shared: \d+\))$")
_UNSAFE_DOT_ID_RE = re.compile(r"[^A-Za-z0-9_]")


def _escape_html_label_text(text: str) -> str:
    """Make text safe to put inside a node label.

    Characters like '<' or '&' would break the HTML markup, and Graphviz treats
    sequences like '\\N' as placeholders, so backslashes are escaped too.
    """
    escaped = html.escape(text, quote=True)
    return escaped.replace("\\", "&#92;&#92;")


def _sanitize_dot_graph_name(name: str) -> str:
    """Turn the model name into a valid DOT graph name (letters, digits, underscores)."""
    sanitized = _UNSAFE_DOT_ID_RE.sub("_", name).strip("_")
    if not sanitized or sanitized[0].isdigit():
        sanitized = f"graph_{sanitized}" if sanitized else "compute_graph"
    return sanitized


class GraphvizRenderer:
    """Turns a ComputeGraph into a top-to-bottom SVG diagram using Graphviz."""

    def __init__(
        self,
        *,
        rankdir: str = "TB",
        fontname: str = "Helvetica",
        fontsize: int = 10,
        max_name_len: int = 48,
        max_attr_len: int = 64,
        show_edge_tensors: bool = True,
        large_graph_threshold: int = 1000,
    ) -> None:
        self.rankdir = rankdir  # "TB" means top to bottom
        self.fontname = fontname
        self.fontsize = fontsize
        self.max_name_len = max_name_len
        self.max_attr_len = max_attr_len
        self.show_edge_tensors = show_edge_tensors
        # From this many nodes on, use faster layout settings (see to_digraph).
        self.large_graph_threshold = large_graph_threshold

    def _truncate(self, text: str, limit: int) -> str:
        """Cut text to `limit` characters, ending with '...' when shortened."""
        if len(text) <= limit:
            return text
        if limit <= 3:
            return text[:limit]
        return text[: limit - 3] + "..."

    def _format_attr_value(self, value: Any) -> str:
        """Turn an attribute value into short display text."""
        # Long lists show only their first few items plus a count.
        if isinstance(value, (list, tuple)) and len(value) > 8:
            preview = ", ".join(str(item) for item in value[:6])
            text = f"[{preview}, ... ({len(value)} items)]"
        else:
            text = str(value)

        if len(text) <= self.max_attr_len:
            return text

        # If the text ends with ' (shared: <id>)', shorten the part before it
        # and keep the marker whole.
        match = _SHARED_SUFFIX_RE.search(text)
        if match:
            suffix = match.group(1)
            prefix = text[: match.start()]
            prefix_budget = max(8, self.max_attr_len - len(suffix))
            return self._truncate(prefix, prefix_budget) + suffix

        return self._truncate(text, self.max_attr_len)

    @staticmethod
    def _build_port_row(prefix: str, ports: list[int]) -> str:
        """Build the row of port cells ('in 0', 'in 1', ... or 'out 0', ...) that edges attach to.

        Each cell draws only the line facing the header (B = bottom for inputs,
        T = top for outputs) plus a divider on its right. Full borders would
        poke out past the node's rounded corners.
        """
        header_side = "B" if prefix == "in" else "T"
        cells = "".join(
            f'<TD PORT="{prefix}_{p}" BGCOLOR="#FFFFFF" BORDER="1" COLOR="#BBBBBB" CELLPADDING="2" '
            f'SIDES="{header_side}{"R" if i < len(ports) - 1 else ""}">'
            f'<FONT POINT-SIZE="8" COLOR="#555555">{prefix} {p}</FONT></TD>'
            for i, p in enumerate(ports)
        )
        return (
            '<TR><TD BORDER="0" CELLPADDING="0">'
            '<TABLE BORDER="0" CELLBORDER="0" CELLSPACING="0">'
            f"<TR>{cells}</TR></TABLE></TD></TR>"
        )

    def _build_node_html_label(
        self,
        node: Node,
        in_ports: list[int],
        out_ports: list[int],
    ) -> str:
        """Build the HTML table that draws one node's box."""
        fill = node.visual.fill_color or NODE_FILLCOLOR_BY_TYPE.get(
            node.op_type, DEFAULT_NODE_FILLCOLOR
        )
        # A highlighted node has its own border color and width in node.visual.
        border_color = node.visual.border_color or "#4A4A4A"
        border_width = int(round(node.visual.border_width)) if node.visual.border_width else 1

        op_escaped = _escape_html_label_text(node.op_type or "(unknown)")
        display_name = self._truncate(node.name, self.max_name_len) if node.name else "(unnamed)"
        name_escaped = _escape_html_label_text(display_name)

        rows: list[str] = []

        # Input port cells (only if something is connected).
        if in_ports:
            rows.append(self._build_port_row("in", in_ports))

        # Header: op type, node ID, name. It has no color of its own and shows
        # the outer table's color, so it gets the rounded corners.
        rows.append(
            '<TR><TD BORDER="0" CELLPADDING="5">'
            f"<B>{op_escaped}</B>"
            f' <FONT POINT-SIZE="8" COLOR="#555555">(#{node.node_id})</FONT>'
            f'<BR/><FONT POINT-SIZE="8" COLOR="#333333">{name_escaped}</FONT>'
            "</TD></TR>"
        )

        # Attributes, one per line, including '[1]: fp32[...]' from hidden Constants.
        if node.attributes:
            attr_lines: list[str] = []
            for key, val in node.attributes.items():
                key_s = _escape_html_label_text(str(key))
                val_s = _escape_html_label_text(self._format_attr_value(val))
                attr_lines.append(f'<FONT POINT-SIZE="8">{key_s}: {val_s}</FONT>')
            body = '<BR ALIGN="LEFT"/>'.join(attr_lines) + '<BR ALIGN="LEFT"/>'
            rows.append(
                f'<TR><TD ALIGN="LEFT" BALIGN="LEFT" BGCOLOR="#FFFFFF" '
                f'BORDER="0" CELLPADDING="4">{body}</TD></TR>'
            )

        # Output port cells.
        if out_ports:
            rows.append(self._build_port_row("out", out_ports))

        # The << >> tells Graphviz this label is HTML, not plain text.
        return (
            f'<<TABLE BORDER="{border_width}" CELLBORDER="0" CELLSPACING="0" '
            f'CELLPADDING="0" STYLE="ROUNDED" COLOR="{html.escape(border_color, quote=True)}" '
            f'BGCOLOR="{html.escape(fill, quote=True)}">'
            + "".join(rows)
            + "</TABLE>>"
        )

    def to_digraph(self, graph: ComputeGraph) -> Any:
        """Build a graphviz.Digraph holding every node box and every edge."""
        # Imported here so the rest of the package works without graphviz installed.
        try:
            import graphviz
        except ImportError as exc:
            raise RenderError(
                "The 'graphviz' Python package is not installed. "
                "Install it with: pip install graphviz"
            ) from exc

        dg = graphviz.Digraph(
            name=_sanitize_dot_graph_name(graph.name),
            format="svg",
            engine="dot",
        )
        is_large = graph.num_nodes >= self.large_graph_threshold
        dg.graph_attr.update(
            {
                "rankdir": self.rankdir,
                "ranksep": "0.35",  # vertical gap between layers
                "nodesep": "0.25",  # horizontal gap between nodes
                # Straight edges are much faster to route than bent ones.
                "splines": "line" if is_large else "polyline",
                "fontname": self.fontname,
            }
        )
        if is_large:
            # In LLMs some edges skip across dozens of layers, and `dot` can spend
            # minutes trying to perfect the layout. These settings cap how hard it
            # tries (mclimit: fewer passes to reduce crossings, nslimit: fewer
            # placement iterations). The result is slightly less tidy but takes seconds.
            dg.graph_attr.update(
                {
                    "mclimit": "0.1",
                    "nslimit": "2",
                    "nslimit1": "2",
                }
            )
        dg.node_attr.update(
            {
                # "plain" means no shape of its own: the HTML table is the whole box.
                "shape": "plain",
                "fontname": self.fontname,
                "fontsize": str(self.fontsize),
            }
        )
        dg.edge_attr.update(
            {
                "arrowsize": "0.6",
                "fontname": self.fontname,
                "fontsize": "8",
                "color": "#555555",
                "fontcolor": "#333333",
            }
        )

        for node in graph.nodes():
            in_ports = sorted(
                {e.dst_port for e in graph.in_edges(node.node_id, sorted_order=False)}
            )
            # Also show output ports that nothing is connected to (e.g. an unused
            # Split output), so the drawing matches the op's real outputs.
            out_ports = sorted(
                {e.src_port for e in graph.out_edges(node.node_id, sorted_order=False)}
                | set(node.output_tensors.keys())
            )
            label = self._build_node_html_label(node, in_ports, out_ports)
            tooltip_name = node.name if node.name else "(unnamed)"
            dg.node(
                str(node.node_id),
                label=label,
                id=f"node_{node.node_id}",
                # graphviz.escape keeps a backslash in a name from breaking the tooltip.
                tooltip=graphviz.escape(f"{node.op_type}: {tooltip_name} (id={node.node_id})"),
            )

        for edge in graph.edges():
            # "5:out_0:s" means node 5, port cell out_0, leaving from its bottom (south).
            # "7:in_1:n" means node 7, port cell in_1, entering at its top (north).
            src_endpoint = f"{edge.src_node}:out_{edge.src_port}:s"
            dst_endpoint = f"{edge.dst_node}:in_{edge.dst_port}:n"
            edge_label = ""
            if self.show_edge_tensors:
                tensor = edge.tensor
                if tensor is None:
                    tensor = graph.get_node(edge.src_node).output_tensors.get(edge.src_port)
                if tensor is not None:
                    edge_label = graphviz.escape(tensor.format())
            dg.edge(
                src_endpoint,
                dst_endpoint,
                label=edge_label,
                id=f"edge_{edge.edge_id}",
                tooltip=f"out {edge.src_port} -> in {edge.dst_port}",
            )

        return dg

    def to_dot(self, graph: ComputeGraph) -> str:
        """The DOT text Graphviz would receive. Used by tests and for debugging."""
        return str(self.to_digraph(graph).source)

    def render_svg(self, graph: ComputeGraph, output_path: str | Path) -> Path:
        """Draw the graph to an SVG file and return its path."""
        # The graphviz Python package only writes DOT text. The `dot` program
        # does the actual layout, so check it is installed before doing any work.
        if shutil.which("dot") is None:
            raise RenderError(
                "Graphviz 'dot' executable was not found on PATH. "
                "Install Graphviz (e.g., 'conda install -c conda-forge graphviz' or 'brew install graphviz')."
            )

        out = Path(output_path)
        if out.suffix.lower() != ".svg":
            out = out.with_suffix(".svg")

        if out.exists() and out.is_dir():
            raise RenderError(f"Output path '{out}' is a directory, expected an SVG file path.")

        try:
            out.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise RenderError(
                f"Failed to create output directory for '{out}': {exc}"
            ) from exc

        dg = self.to_digraph(graph)
        try:
            # pipe() sends the DOT text to `dot` and gets the SVG back in memory.
            # render() would write a scratch '<name>.gv' next to the output first,
            # which overwrites (and then deletes) a user's file with that name.
            svg_bytes = dg.pipe(format="svg")
        except Exception as exc:
            raise RenderError(f"Failed to render SVG to '{out}': {exc}") from exc

        try:
            out.write_bytes(svg_bytes)
        except OSError as exc:
            raise RenderError(f"Failed to write SVG to '{out}': {exc}") from exc

        return out
