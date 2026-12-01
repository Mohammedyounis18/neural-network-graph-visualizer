"""
Unit and end-to-end tests for the model_graph_viewer package.

How this test file is organized (written for pytest):
    - Unit tests (Sections 1-5, 7) build tiny fake ("synthetic") 2-to-6 node
      ComputeGraph objects directly in Python. That way we test graph rules,
      transformation passes, and SVG rendering independently of OpenVINO.
    - Parser & End-to-End tests (Section 6) build real small OpenVINO models,
      save them to temporary .xml/.bin files (using pytest's built-in `tmp_path`
      folder, which gets cleaned up automatically), parse them, run passes,
      and verify the generated SVG XML structure.

Run all tests with:
    pytest -v test_model_graph_viewer.py
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from model_graph_viewer import (
    ComputeGraph,
    ConstantHidingPass,
    GraphIntegrityError,
    GraphvizRenderer,
    ModelLoadError,
    NodeHighlightingPass,
    OpenVINOParser,
    TensorInfo,
    TensorShape,
    TransformationPass,
    TransformationPipeline,
    WeightDecompressionFoldingPass,
    load_model,
    main,
    visualize_model,
)


def _find_svg_group(svg_text: str, group_id: str) -> ET.Element:
    """Locate a specific <g id='...'> element inside a Graphviz-generated SVG."""
    root = ET.fromstring(svg_text)
    for elem in root.iter():
        if elem.tag.endswith("g") and elem.attrib.get("id") == group_id:
            return elem
    raise AssertionError(f"SVG group id={group_id!r} not found.")


def _svg_element_texts(elem: ET.Element) -> list[str]:
    """Return all non-empty <text> strings inside an SVG element."""
    return [el.text for el in elem.iter() if el.tag.endswith("text") and el.text is not None]


# =============================================================================
# 1. Intermediate Graph Representation Tests
# =============================================================================


def test_graph_nodes_edges_ports_and_parallel_connections() -> None:
    """Verify node/edge creation, port preservation, and parallel edges between two nodes."""
    g = ComputeGraph("parallel_test")
    split = g.add_node("split_0", "Split")
    add = g.add_node("add_0", "Add")

    # Two distinct connections between the exact same pair of nodes on different ports.
    e0 = g.add_edge(split.node_id, 0, add.node_id, 0, TensorInfo("fp32", TensorShape((1, 8))))
    e1 = g.add_edge(split.node_id, 1, add.node_id, 1, TensorInfo("fp32", TensorShape((1, 8))))

    assert g.num_nodes == 2
    assert g.num_edges == 2
    assert e0.edge_id != e1.edge_id

    out_edges = g.out_edges(split.node_id)
    assert [(e.src_port, e.dst_port) for e in out_edges] == [(0, 0), (1, 1)]

    in_edges = g.in_edges(add.node_id)
    assert [(e.src_port, e.dst_port) for e in in_edges] == [(0, 0), (1, 1)]
    g.validate()


def test_graph_duplicate_names_and_dynamic_shapes() -> None:
    """Duplicate display names get distinct IDs; direct and factory TensorShape agree."""
    g = ComputeGraph("edge_cases")
    n1 = g.add_node("shared_name", "MatMul")
    n2 = g.add_node("shared_name", "Add")

    assert n1.node_id != n2.node_id
    assert [n.node_id for n in g.get_nodes_by_name("shared_name")] == [n1.node_id, n2.node_id]

    direct_dyn = TensorShape((-1, 768))
    factory_dyn = TensorShape.from_iterable([-1, 768])
    assert direct_dyn == factory_dyn
    assert direct_dyn.is_dynamic
    assert direct_dyn.format() == "[?, 768]"

    unknown_rank = TensorShape(None)
    assert unknown_rank.is_dynamic
    assert unknown_rank.format() == "[...]"

    bounded = TensorShape(("1..16", 64))
    assert bounded.is_dynamic
    assert bounded.format() == "[1..16, 64]"

    # Edge with missing tensor metadata (None)
    edge = g.add_edge(n1.node_id, 0, n2.node_id, 0, tensor=None)
    assert edge.tensor is None
    g.validate()


def test_graph_index_protection_and_safe_rename() -> None:
    """Indexed node/edge fields must be read-only; rename_node keeps indexes consistent."""
    g = ComputeGraph()
    a = g.add_node("old_name", "MatMul")
    b = g.add_node("out", "Result")
    edge = g.add_edge(a.node_id, 0, b.node_id, 0)

    with pytest.raises(AttributeError):
        a.name = "corrupt"  # type: ignore[misc]
    with pytest.raises(AttributeError):
        a.node_id = 999  # type: ignore[misc]
    with pytest.raises(AttributeError):
        edge.dst_port = 5  # type: ignore[misc]

    g.rename_node(a.node_id, "new_name")
    assert g.get_nodes_by_name("old_name") == []
    assert [n.node_id for n in g.get_nodes_by_name("new_name")] == [a.node_id]
    g.validate()

    g.remove_node(a.node_id, remove_incident_edges=True)
    assert g.get_nodes_by_name("new_name") == []
    g.validate()


def test_graph_remove_node_guards_dangling_edges() -> None:
    """Removing a node that still has edges should raise unless remove_incident_edges=True."""
    g = ComputeGraph()
    a = g.add_node("a", "Input")
    b = g.add_node("b", "Output")
    g.add_edge(a.node_id, 0, b.node_id, 0)

    with pytest.raises(GraphIntegrityError):
        g.remove_node(a.node_id)

    g.remove_node(a.node_id, remove_incident_edges=True)
    assert g.num_nodes == 1
    assert g.num_edges == 0
    g.validate()


# =============================================================================
# 2. Node Highlighting Pass Tests
# =============================================================================


def test_node_highlighting_pass_only_marks_matching_names() -> None:
    g = ComputeGraph()
    n0 = g.add_node("input_0", "Parameter")
    n1 = g.add_node("target_op", "MatMul")
    n2 = g.add_node("target_op", "MatMul")  # Duplicate name: both should be highlighted
    n3 = g.add_node("other_op", "Add")

    result = NodeHighlightingPass(["target_op", "nonexistent"]).apply(g)
    assert result is g

    assert n0.visual.border_color is None
    assert n1.visual.border_color == "red"
    assert n2.visual.border_color == "red"
    assert n3.visual.border_color is None
    assert "border_color" not in n1.attributes


# =============================================================================
# 3. Constant Hiding Pass Tests
# =============================================================================


def test_constant_hiding_single_consumer() -> None:
    g = ComputeGraph()
    inp = g.add_node("x", "Input")
    weight = g.add_node("w", "Constant", attributes={"dtype": "fp32"})
    matmul = g.add_node("mm", "MatMul")
    out = g.add_node("y", "Output")

    g.add_edge(inp.node_id, 0, matmul.node_id, 0, TensorInfo("fp32", TensorShape((1, 1024))))
    g.add_edge(weight.node_id, 0, matmul.node_id, 1, TensorInfo("fp32", TensorShape((1024, 768))))
    g.add_edge(matmul.node_id, 0, out.node_id, 0, TensorInfo("fp32", TensorShape((1, 768))))

    ConstantHidingPass().apply(g)
    g.validate()

    assert not g.has_node(weight.node_id)
    assert matmul.attributes["[1]"] == "fp32[1024, 768]"
    assert "shared" not in matmul.attributes["[1]"]

    assert g.num_edges == 2
    assert [(e.src_node, e.dst_node, e.dst_port) for e in g.edges()] == [
        (inp.node_id, matmul.node_id, 0),
        (matmul.node_id, out.node_id, 0),
    ]


def test_constant_hiding_shared_consumers() -> None:
    g = ComputeGraph()
    inp = g.add_node("x", "Input")
    shared_w = g.add_node("shared_w", "Constant")
    mm1 = g.add_node("mm1", "MatMul")
    mm2 = g.add_node("mm2", "MatMul")

    tensor = TensorInfo("fp16", TensorShape((512, 512)))
    g.add_edge(inp.node_id, 0, mm1.node_id, 0)
    g.add_edge(inp.node_id, 0, mm2.node_id, 0)
    g.add_edge(shared_w.node_id, 0, mm1.node_id, 1, tensor)
    g.add_edge(shared_w.node_id, 0, mm2.node_id, 2, tensor)

    ConstantHidingPass().apply(g)
    g.validate()

    assert not g.has_node(shared_w.node_id)
    expected = f"fp16[512, 512] (shared: {shared_w.node_id})"
    assert mm1.attributes["[1]"] == expected
    assert mm2.attributes["[2]"] == expected
    assert g.num_edges == 2


def test_constant_kept_when_visible_connection_remains_and_preserves_shared_across_passes() -> None:
    """A Constant stays until all connections are hidden, and a 2nd pass preserves shared ID."""
    g = ComputeGraph()
    const = g.add_node("c", "Constant")
    mm = g.add_node("mm", "MatMul")
    res = g.add_node("res", "Result")

    t = TensorInfo("fp16", TensorShape((4,)))
    g.add_edge(const.node_id, 0, mm.node_id, 1, t)
    g.add_edge(const.node_id, 0, res.node_id, 0, t)

    # Pass 1 skips Result -> Constant stays with 1 remaining edge, mm gets shared marker.
    ConstantHidingPass(skip_consumer_op_types=("Result",)).apply(g)
    g.validate()
    assert g.has_node(const.node_id)
    expected = f"fp16[4] (shared: {const.node_id})"
    assert mm.attributes["[1]"] == expected
    assert len(g.out_edges(const.node_id)) == 1

    # Pass 2 is unrestricted -> Result ALSO gets the shared marker and Constant is removed.
    ConstantHidingPass().apply(g)
    g.validate()
    assert not g.has_node(const.node_id)
    assert res.attributes["[0]"] == expected


def test_weight_decompression_folding_and_constant_hiding() -> None:
    """Verify Constant(fp16)->Convert(fp32)->MatMul folds cleanly while regular Converts stay."""
    g = ComputeGraph("decompression_test")
    inp = g.add_node("x", "Parameter")
    # Non-constant Convert (activation cast) must NOT be folded.
    act_conv = g.add_node("act_cast", "Convert", attributes={"destination_type": "f32"})
    # Shared fp16 weight decompressed to fp32 and consumed by two MatMuls.
    w_const = g.add_node("w_fp16", "Constant", attributes={"dtype": "fp16", "shape": "[64, 64]"})
    w_conv = g.add_node("w_decomp", "Convert", attributes={"destination_type": "f32"})
    mm1 = g.add_node("mm1", "MatMul")
    mm2 = g.add_node("mm2", "MatMul")

    g.add_edge(inp.node_id, 0, act_conv.node_id, 0, TensorInfo("fp16", TensorShape((1, 64))))
    g.add_edge(act_conv.node_id, 0, mm1.node_id, 0, TensorInfo("fp32", TensorShape((1, 64))))
    g.add_edge(act_conv.node_id, 0, mm2.node_id, 0, TensorInfo("fp32", TensorShape((1, 64))))
    g.add_edge(w_const.node_id, 0, w_conv.node_id, 0, TensorInfo("fp16", TensorShape((64, 64))))
    g.add_edge(w_conv.node_id, 0, mm1.node_id, 1, TensorInfo("fp32", TensorShape((64, 64))))
    g.add_edge(w_conv.node_id, 0, mm2.node_id, 1, TensorInfo("fp32", TensorShape((64, 64))))

    TransformationPipeline([WeightDecompressionFoldingPass(), ConstantHidingPass()]).run(g)
    g.validate()

    # Activation Convert stays; weight Constant + weight Convert are both gone.
    assert g.has_node(act_conv.node_id)
    assert not g.has_node(w_conv.node_id)
    assert not g.has_node(w_const.node_id)

    expected = f"fp16->fp32[64, 64] (shared: {w_const.node_id})"
    assert mm1.attributes["[1]"] == expected
    assert mm2.attributes["[1]"] == expected


# =============================================================================
# 4. Transformation Pipeline Order & Config Tests
# =============================================================================


class _AppendTagPass(TransformationPass):
    def __init__(self, tag: str, *, enabled: bool = True) -> None:
        super().__init__(enabled=enabled)
        self.tag = tag

    def apply(self, graph: ComputeGraph) -> ComputeGraph:
        for node in graph.nodes():
            history = node.attributes.setdefault("order", [])
            history.append(self.tag)
        return graph


def test_pipeline_runs_enabled_passes_in_order() -> None:
    g = ComputeGraph()
    n = g.add_node("op", "Add")

    pipeline = TransformationPipeline(
        [
            _AppendTagPass("first"),
            _AppendTagPass("disabled", enabled=False),
            _AppendTagPass("second"),
            NodeHighlightingPass(["op"]),
        ]
    )
    out = pipeline.run(g)
    out.validate()

    assert n.attributes["order"] == ["first", "second"]
    assert n.visual.border_color == "red"


# =============================================================================
# 5. Graph Rendering Tests
# =============================================================================


def test_renderer_svg_highlighting_ports_escaping_and_shared_id_preservation(tmp_path: Path) -> None:
    """Verify valid SVG, exact border on highlighted node, escaping, ports, and shared IDs."""
    # Graph name ending in backslash must not break DOT syntax.
    g = ComputeGraph("model_with_trailing\\")

    # Tricky names: literal '\N' (Graphviz substitution trap) and empty name.
    inp = g.add_node(r"a\Nb", "Parameter")
    empty_named = g.add_node("", "BrandNewUnknownOp", attributes={"alpha": 0.5})

    # Three-output Split where output 0 is NOT connected, only outputs 1 and 2 are.
    split = g.add_node(
        "split_3",
        "Split",
        output_tensors={
            0: TensorInfo("fp32", TensorShape((1, 4))),
            1: TensorInfo("fp32", TensorShape((1, 4))),
            2: TensorInfo("fp32", TensorShape((1, 4))),
        },
    )

    # Shared 9D Constant whose shape exceeds max_attr_len -> shared ID must NOT be cut off.
    huge_shape = TensorShape((1024,) * 9)
    shared_c = g.add_node("big_const", "Constant")
    mm1 = g.add_node("mm_1", "MatMul")
    mm2 = g.add_node("mm_2", "MatMul")

    g.add_edge(inp.node_id, 0, empty_named.node_id, 0, TensorInfo("fp32", TensorShape(("?", 12))))
    g.add_edge(empty_named.node_id, 0, split.node_id, 0, TensorInfo("fp32", TensorShape(("?", 12))))
    # Edge with tensor=None should fall back to split's declared output_tensors metadata.
    g.add_edge(split.node_id, 1, mm1.node_id, 0, tensor=None)
    g.add_edge(split.node_id, 2, mm2.node_id, 0, tensor=None)
    g.add_edge(shared_c.node_id, 0, mm1.node_id, 1, TensorInfo("fp32", huge_shape))
    g.add_edge(shared_c.node_id, 0, mm2.node_id, 1, TensorInfo("fp32", huge_shape))

    ConstantHidingPass().apply(g)
    NodeHighlightingPass(["mm_1"]).apply(g)

    svg_path = GraphvizRenderer().render_svg(g, tmp_path / "tricky.svg")
    assert svg_path.exists()
    svg_text = svg_path.read_text(encoding="utf-8")
    root = ET.fromstring(svg_text)
    assert root.tag.endswith("svg")

    # 1. Exact literal '\N' survived into SVG text without turning into 'a0b'.
    inp_group = _find_svg_group(svg_text, f"node_{inp.node_id}")
    assert r"a\Nb" in _svg_element_texts(inp_group)

    # 2. Empty node name rendered cleanly with placeholder and unknown op type.
    empty_group = _find_svg_group(svg_text, f"node_{empty_named.node_id}")
    empty_texts = _svg_element_texts(empty_group)
    assert "BrandNewUnknownOp" in empty_texts
    assert "(unnamed)" in empty_texts

    # 3. Unconnected Split out 0 is still rendered alongside out 1 and out 2.
    split_group = _find_svg_group(svg_text, f"node_{split.node_id}")
    split_texts = _svg_element_texts(split_group)
    assert {"out 0", "out 1", "out 2"}.issubset(set(split_texts))

    # 4. Highlighted node's OWN SVG group has a red border; unhighlighted node does not.
    mm1_group = _find_svg_group(svg_text, f"node_{mm1.node_id}")
    mm2_group = _find_svg_group(svg_text, f"node_{mm2.node_id}")
    mm1_strokes = {el.attrib.get("stroke") for el in mm1_group.iter() if "stroke" in el.attrib}
    mm2_strokes = {el.attrib.get("stroke") for el in mm2_group.iter() if "stroke" in el.attrib}
    assert "red" in mm1_strokes
    assert "red" not in mm2_strokes

    # 5. Full shared ID appears in BOTH consumers despite the huge 9D shape.
    shared_marker = f"(shared: {shared_c.node_id})"
    assert any(shared_marker in t for t in _svg_element_texts(mm1_group))
    assert any(shared_marker in t for t in _svg_element_texts(mm2_group))

    # 6. Edge with tensor=None fell back to split's output_tensors label 'fp32[1, 4]'.
    assert "fp32[1, 4]" in svg_text


def test_renderer_every_edge_lands_on_a_numbered_port_cell() -> None:
    """Port information stays visible on every edge, including single-port nodes and port 1."""
    g = ComputeGraph()
    inp = g.add_node("x", "Parameter")
    relu = g.add_node("relu", "Relu")
    add = g.add_node("add", "Add")
    late = g.add_node("only_port_1", "MatMul")
    g.add_edge(inp.node_id, 0, relu.node_id, 0)
    g.add_edge(relu.node_id, 0, add.node_id, 0)
    g.add_edge(inp.node_id, 0, add.node_id, 1)
    g.add_edge(add.node_id, 0, late.node_id, 1)

    dot = GraphvizRenderer().to_dot(g)
    assert f"{inp.node_id}:out_0:s -> {relu.node_id}:in_0:n" in dot
    assert f"{relu.node_id}:out_0:s -> {add.node_id}:in_0:n" in dot
    assert f"{inp.node_id}:out_0:s -> {add.node_id}:in_1:n" in dot
    assert f"{add.node_id}:out_0:s -> {late.node_id}:in_1:n" in dot


# =============================================================================
# 6. OpenVINO Parsing & End-to-End Tests
# =============================================================================


def _build_sample_openvino_model(xml_path: Path) -> None:
    """Build a small OpenVINO IR model exercising dynamic shapes, Split, shared Constant."""
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    param = ops.parameter(ov.PartialShape([ov.Dimension.dynamic(), 8]), np.float32, name="input_x")
    axis = ops.constant(np.int64(1), name="split_axis")
    split = ops.split(param, axis, num_splits=2, name="split_features")

    shared_w = ops.constant(np.ones((4, 4), dtype=np.float32), name="shared_weight")
    mm0 = ops.matmul(split.output(0), shared_w, transpose_a=False, transpose_b=False, name="mm_left")
    mm1 = ops.matmul(split.output(1), shared_w, transpose_a=False, transpose_b=False, name="mm_right")

    add = ops.add(mm0, mm1, name="merge_add")
    result = ops.result(add, name="output_y")

    model = ov.Model([result], [param], "sample_small_model")
    # Disable fp16 compression so shared_weight stays wired directly to both MatMuls.
    ov.save_model(model, str(xml_path), compress_to_fp16=False)


def test_openvino_parser_preserves_full_attributes_and_control_flow() -> None:
    """Verify 9D StridedSlice masks aren't lost and If control-flow bodies are flagged."""
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    # 1. 9D StridedSlice with distinct 9-element begin_mask and end_mask
    x = ops.parameter([2] * 9, np.float32, name="x9d")
    begin = ops.constant(np.zeros(9, dtype=np.int64), name="begin")
    end = ops.constant(np.ones(9, dtype=np.int64), name="end")
    strides = ops.constant(np.ones(9, dtype=np.int64), name="strides")
    begin_mask = [1, 0, 1, 0, 1, 0, 1, 0, 1]
    end_mask = [0] * 9
    sliced = ops.strided_slice(x, begin, end, strides, begin_mask=begin_mask, end_mask=end_mask, name="slice9")
    slice_model = ov.Model([ops.result(sliced)], [x], "slice_model")

    slice_graph = OpenVINOParser().parse(slice_model)
    slice_node = slice_graph.get_nodes_by_name("slice9")[0]
    assert slice_node.attributes["begin_mask"] == begin_mask
    assert slice_node.attributes["end_mask"] == end_mask

    # 2. Control-flow If op with Relu / Negative subgraphs
    cond = ops.parameter([], bool, name="cond")
    inp = ops.parameter([2], np.float32, name="if_in")
    xt = ops.parameter([2], np.float32, name="xt")
    xe = ops.parameter([2], np.float32, name="xe")
    then_body = ov.Model([ops.result(ops.relu(xt))], [xt], "then_body")
    else_body = ov.Model([ops.result(ops.negative(xe))], [xe], "else_body")
    if_op = ops.if_op(cond)
    if_op.set_friendly_name("branch_if")
    if_op.set_then_body(then_body)
    if_op.set_else_body(else_body)
    if_op.set_input(inp.output(0), xt, xe)
    if_op.set_output(then_body.results[0], else_body.results[0])
    if_model = ov.Model([ops.result(if_op.output(0))], [cond, inp], "if_model")

    if_graph = OpenVINOParser().parse(if_model)
    if_node = if_graph.get_nodes_by_name("branch_if")[0]
    assert "subgraphs" in if_node.attributes
    assert "2 unexpanded" in if_node.attributes["subgraphs"]


def test_openvino_parser_and_end_to_end_cli(tmp_path: Path) -> None:
    xml_path = tmp_path / "sample.xml"
    _build_sample_openvino_model(xml_path)

    # 1. Parse directly and check exact edge/port topology + dynamic shapes + no raw weights.
    graph = OpenVINOParser().parse(xml_path)
    graph.validate()

    edge_tuples = {
        (
            graph.get_node(e.src_node).name,
            e.src_port,
            graph.get_node(e.dst_node).name,
            e.dst_port,
        )
        for e in graph.edges()
    }
    assert {
        ("input_x", 0, "split_features", 0),
        ("split_axis", 0, "split_features", 1),
        ("split_features", 0, "mm_left", 0),
        ("split_features", 1, "mm_right", 0),
        ("shared_weight", 0, "mm_left", 1),
        ("shared_weight", 0, "mm_right", 1),
        ("mm_left", 0, "merge_add", 0),
        ("mm_right", 0, "merge_add", 1),
        ("merge_add", 0, "output_y", 0),
    }.issubset(edge_tuples)

    split_node = graph.get_nodes_by_name("split_features")[0]
    split_outs = graph.out_edges(split_node.node_id)
    assert all(e.tensor is not None and e.tensor.shape is not None for e in split_outs)
    assert split_outs[0].tensor.shape.is_dynamic

    for cn in (n for n in graph.nodes() if n.op_type == "Constant"):
        assert "value" not in cn.attributes
        assert "data" not in cn.attributes

    # Parameter shows the same normalized notation as edges, not raw 'f32' / '-1'.
    param_node = graph.get_nodes_by_name("input_x")[0]
    assert param_node.attributes == {"dtype": "fp32", "shape": "[?, 8]"}

    # 2. End-to-end Python API + passes
    svg_api = tmp_path / "api_out.svg"
    res = visualize_model(
        xml_path,
        svg_api,
        passes=[ConstantHidingPass(), NodeHighlightingPass(["merge_add"])],
    )
    assert res.output_path.exists()
    assert res.final_nodes < res.initial_nodes

    mm_left = res.graph.get_nodes_by_name("mm_left")[0]
    mm_right = res.graph.get_nodes_by_name("mm_right")[0]
    assert "shared:" in mm_left.attributes["[1]"]
    assert mm_left.attributes["[1]"] == mm_right.attributes["[1]"]

    # 3. End-to-end CLI invocation (including --highlight-exact)
    svg_cli = tmp_path / "cli_out.svg"
    exit_code = main(
        [
            "--model",
            str(xml_path),
            "--output",
            str(svg_cli),
            "--passes",
            "hide-constants,highlight",
            "--highlight-exact",
            "merge_add",
            "--profile",
        ]
    )
    assert exit_code == 0
    assert svg_cli.exists()
    cli_svg = svg_cli.read_text(encoding="utf-8")
    merge_id = res.graph.get_nodes_by_name("merge_add")[0].node_id
    merge_group = _find_svg_group(cli_svg, f"node_{merge_id}")
    assert any(el.attrib.get("stroke") == "red" for el in merge_group.iter())


def test_cli_highlight_exact_handles_commas_and_spaces(tmp_path: Path) -> None:
    """--highlight-exact preserves literal commas and whitespace in node names."""
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    tricky_name = " layer, 0 "
    x = ops.parameter([2, 2], np.float32, name="x")
    y = ops.relu(x, name=tricky_name)
    xml_path = tmp_path / "comma.xml"
    ov.save_model(ov.Model([ops.result(y)], [x], "comma_model"), str(xml_path))

    svg_path = tmp_path / "comma.svg"
    code = main(
        [
            "--model",
            str(xml_path),
            "--output",
            str(svg_path),
            "--passes",
            "highlight",
            "--highlight-exact",
            tricky_name,
        ]
    )
    assert code == 0
    svg_text = svg_path.read_text(encoding="utf-8")
    # Find the Relu node's SVG group and confirm its own border is red.
    parsed = load_model(xml_path)
    relu_id = parsed.get_nodes_by_name(tricky_name)[0].node_id
    relu_group = _find_svg_group(svg_text, f"node_{relu_id}")
    assert any(el.attrib.get("stroke") == "red" for el in relu_group.iter())


def test_error_handling_for_invalid_inputs_and_filesystem_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(ModelLoadError):
        load_model(tmp_path / "does_not_exist.xml")

    bad_ext = tmp_path / "model.txt"
    bad_ext.write_text("not a model", encoding="utf-8")
    with pytest.raises(ModelLoadError):
        load_model(bad_ext)

    bad_xml = tmp_path / "broken.xml"
    bad_xml.write_text("<not-valid-openvino>", encoding="utf-8")
    with pytest.raises(ModelLoadError):
        load_model(bad_xml)

    # CLI returns non-zero cleanly on unknown pass
    assert main(["--model", str(bad_xml), "--output", str(tmp_path / "o.svg"), "--passes", "nope"]) == 1

    # CLI catches filesystem error cleanly when output path is a directory
    xml_path = tmp_path / "ok.xml"
    _build_sample_openvino_model(xml_path)
    out_dir = tmp_path / "already_a_dir.svg"
    out_dir.mkdir()
    capsys.readouterr()
    code = main(["--model", str(xml_path), "--output", str(out_dir)])
    captured = capsys.readouterr()
    assert code == 1
    assert str(out_dir) in captured.err

    # Rendering graph.svg must not touch an unrelated graph.gv in the same folder.
    users_file = tmp_path / "graph.gv"
    users_file.write_text("user's own notes", encoding="utf-8")
    assert main(["--model", str(xml_path), "--output", str(tmp_path / "graph.svg")]) == 0
    assert users_file.read_text(encoding="utf-8") == "user's own notes"
    assert (tmp_path / "graph.svg").read_text(encoding="utf-8").lstrip().startswith("<?xml")


def test_parsing_and_passes_never_modify_the_original_openvino_model() -> None:
    """The ComputeGraph is a detached copy: running every pass leaves the ov.Model untouched."""
    import numpy as np
    import openvino as ov
    from openvino import opset13 as ops

    x = ops.parameter([1, 4], np.float32, name="x")
    w = ops.constant(np.ones((4, 4), dtype=np.float16), name="w_fp16")
    w32 = ops.convert(w, "f32", name="w_decompress")
    y = ops.matmul(x, w32, False, False, name="mm")
    model = ov.Model([ops.result(y, name="out")], [x], "untouched")

    def snapshot(m: ov.Model) -> list[tuple[str, str, list[tuple[str, int]]]]:
        return [
            (
                op.get_friendly_name(),
                op.get_type_name(),
                sorted(
                    (t.get_node().get_friendly_name(), t.get_index())
                    for out in op.outputs()
                    for t in out.get_target_inputs()
                ),
            )
            for op in m.get_ordered_ops()
        ]

    before = snapshot(model)
    graph = OpenVINOParser().parse(model)
    TransformationPipeline(
        [WeightDecompressionFoldingPass(), ConstantHidingPass(), NodeHighlightingPass(["mm"])]
    ).run(graph)

    assert graph.num_nodes == 3  # x, mm, out: the weight chain is folded away in the IR...
    assert snapshot(model) == before  # ...while the original model still has all 5 ops.


def test_cli_pass_options_configure_any_pass(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """--pass-option reaches every pass's constructor, and mistakes give clear errors."""
    from model_graph_viewer import build_arg_parser
    from model_graph_viewer.cli import _build_passes_from_args

    xml_path = tmp_path / "sample.xml"
    _build_sample_openvino_model(xml_path)
    base = ["--model", str(xml_path), "--output", str(tmp_path / "o.svg")]

    args = build_arg_parser().parse_args(
        base
        + ["--passes", "hide-constants,highlight", "--highlight", "merge_add"]
        + ["--pass-option", "hide-constants.skip_consumer_op_types=Result"]
        + ["--pass-option", "highlight.border_width=4", "--pass-option", "highlight.enabled=false"]
    )
    hide, highlight = _build_passes_from_args(args)
    # A single string is one op type, not split into letters by frozenset("Result").
    assert isinstance(hide, ConstantHidingPass)
    assert hide.skip_consumer_op_types == frozenset({"Result"})
    assert isinstance(highlight, NodeHighlightingPass)
    assert highlight.border_width == 4
    assert highlight.enabled is False  # passes can be disabled from the CLI too

    capsys.readouterr()
    assert main(base + ["--passes", "hide-constants", "--pass-option", "hide-constants.bogus=1"]) == 1
    assert "Accepted options: constant_op_types, skip_consumer_op_types, enabled" in (
        capsys.readouterr().err
    )
    assert main(base + ["--passes", "hide-constants", "--highlight", "merge_add"]) == 1
    assert "'highlight', but it is not in --passes" in capsys.readouterr().err
    assert main(base + ["--pass-option", "missing-dot=1"]) == 1
    assert "Expected PASS.OPTION=VALUE" in capsys.readouterr().err
    # A bad option value is caught by the pass itself, not as a crash in the renderer.
    for bad in ("wide", "-3", "true"):
        hl = ["--passes", "highlight", "--highlight", "merge_add"]
        assert main(base + hl + ["--pass-option", f"highlight.border_width={bad}"]) == 1
        assert "'border_width' must be a positive number" in capsys.readouterr().err


# =============================================================================
# 7. Scalability Test (5,000+ nodes)
# =============================================================================


def test_scalability_5000_nodes_fast_passes() -> None:
    """Verify graph construction and passes scale cleanly to 5,000+ nodes."""
    g = ComputeGraph("large_synthetic")
    prev = g.add_node("input", "Parameter")

    # 2,500 MatMul + 2,500 Constant + Parameter + Result = 5,002 nodes
    for i in range(2500):
        const = g.add_node(f"w_{i}", "Constant")
        mm = g.add_node(f"mm_{i}", "MatMul")
        g.add_edge(prev.node_id, 0, mm.node_id, 0, TensorInfo("fp16", TensorShape((1, 2048))))
        g.add_edge(const.node_id, 0, mm.node_id, 1, TensorInfo("fp16", TensorShape((2048, 2048))))
        prev = mm

    out = g.add_node("output", "Result")
    g.add_edge(prev.node_id, 0, out.node_id, 0, TensorInfo("fp16", TensorShape((1, 2048))))

    assert g.num_nodes == 5002

    pipeline = TransformationPipeline(
        [
            ConstantHidingPass(),
            NodeHighlightingPass(["mm_0", "mm_1250", "mm_2499"]),
        ]
    )
    pipeline.run(g)
    g.validate()

    assert g.num_nodes == 2502
    assert g.get_nodes_by_name("mm_1250")[0].visual.border_color == "red"
    assert g.get_nodes_by_name("mm_1250")[0].attributes["[1]"] == "fp16[2048, 2048]"
