# Model Graph Visualization with Transformation Passes

A lightweight, extensible Python library and CLI tool for visualizing neural network computational graphs (starting with OpenVINO IR) as browser-viewable SVG diagrams, with pluggable transformation passes to simplify and annotate large graphs.

The codebase is organized as a modular Python package ([`model_graph_viewer/`](./model_graph_viewer)) with one focused module per stage (`exceptions.py`, `graph.py`, `parsers.py`, `passes.py`, `renderer.py`, `api.py`, and `cli.py`).

### Before and After

The small example model, drawn as-is (left) and after `--passes hide-constants,highlight --highlight merge_add,matmul_left` (right). The three yellow Constant boxes are gone, and their type and shape now sit on the boxes that use them. The shared weight shows `[1]: fp32[8, 8] (shared: 3)` on both MatMuls, and the highlighted nodes have red borders. 10 boxes become 7.

<table>
  <tr>
    <th>Before: no passes</th>
    <th>After: hide-constants, highlight</th>
  </tr>
  <tr>
    <td align="center"><img src="./examples/small_raw.svg" alt="Small model before simplifying" height="560"></td>
    <td align="center"><img src="./examples/small_transformed.svg" alt="Small model after hiding Constants and highlighting two nodes" height="560"></td>
  </tr>
</table>

Larger before-and-after examples for MobileNetV2 and TinyLlama are in [`examples/`](./examples) (see [section 7](#7-example-svgs--performance-benchmarks)).

---

## 1. Getting Started

### Quick Start

After installing the dependencies below, this builds the small example model (it needs only OpenVINO, no extra packages) and draws it with Constants hidden:

```bash
python export_models.py --models small
python -m model_graph_viewer \
  --model models/small_split_shared/openvino_model.xml \
  --output small.svg \
  --passes hide-constants
```

Open `small.svg` in a web browser. Run `python -m model_graph_viewer --help` to see every option.

### Prerequisites
- Python 3.10+ (tested on Python 3.14)
- Graphviz system binary (`dot` on your `PATH`)

### Installation (Conda, recommended)

```bash
conda create -y -n nncf_viz -c conda-forge python=3.14 graphviz python-graphviz pytest
conda activate nncf_viz
pip install openvino
```

Or using `pip` (make sure the Graphviz `dot` executable is installed via Homebrew / apt / conda):

```bash
pip install -r requirements.txt
```

### Export the 3 Example Models

Large model weights (`.bin` / `.xml`) are intentionally excluded from Git, so export them once before running the examples below (every CLI and API example uses `models/`). This creates `models/small_split_shared`, `models/mobilenet_v2`, and `models/tinyllama` (`TinyLlama-1.1B-Chat-v1.0`). The extra packages are only needed for MobileNetV2 and TinyLlama:

```bash
pip install "optimum-intel[openvino]" torchvision
python export_models.py                      # all three (or: --models small mobilenet)
```

Then regenerate every SVG in `examples/` with the exact commands used (also printed as copy-pasteable `python -m model_graph_viewer ...` lines):

```bash
python make_examples.py                      # all 8 (or e.g.: python make_examples.py small)
```

Or export TinyLlama directly with `optimum-cli`:

```bash
optimum-cli export openvino \
  --model TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --weight-format fp16 \
  models/tinyllama
```

---

## 2. Usage Examples

### Command-Line Interface (CLI)

```bash
# 1. Visualize a raw OpenVINO model with NO transformation passes
python -m model_graph_viewer \
  --model models/small_split_shared/openvino_model.xml \
  --output examples/small_raw.svg

# 2. Hide Constant nodes and highlight specific nodes in red (with stage timings)
python -m model_graph_viewer \
  --model models/small_split_shared/openvino_model.xml \
  --output examples/small_transformed.svg \
  --passes hide-constants,highlight \
  --highlight merge_add,matmul_left \
  --profile

# 3. Simplify TinyLlama-1.1B (fold fp16 weight Converts + hide Constants + highlight exact names)
python -m model_graph_viewer \
  --model models/tinyllama/openvino_model.xml \
  --output examples/tinyllama_simplified.svg \
  --passes fold-weight-converts,hide-constants,highlight \
  --highlight-exact "__module.model.layers.0.self_attn.q_proj/ov_ext::linear/MatMul" \
  --highlight-exact "__module.model.layers.0.self_attn/aten::scaled_dot_product_attention/ScaledDotProductAttention" \
  --hide-edge-tensors \
  --profile

# 4. Configure any pass with --pass-option PASS.OPTION=VALUE (repeatable)
python -m model_graph_viewer \
  --model models/small_split_shared/openvino_model.xml \
  --output out.svg \
  --passes hide-constants,highlight \
  --highlight merge_add \
  --pass-option hide-constants.skip_consumer_op_types=Split \
  --pass-option highlight.border_width=4
```

Key CLI flags:
- `--model`: Path to input `.xml` OpenVINO IR model.
- `--output`: Destination `.svg` path.
- `--passes`: Comma-separated ordered list of passes (`hide-constants`, `highlight`, `fold-weight-converts`). Omit to render the raw graph.
- `--pass-option PASS.OPTION=VALUE`: Repeatable; passed as a keyword argument to that pass's constructor, so every pass (including newly registered ones) is configurable without CLI changes. Values are parsed as JSON when possible (`4`, `false`, `["Result","Concat"]`), otherwise as a comma list (`Result,Concat`) or plain text. `PASS.enabled=false` disables a listed pass. A wrong option name prints the options that pass accepts.
- `--highlight`: Comma-separated (or repeated) node names for the `highlight` pass (shortcut for `highlight.node_names`).
- `--highlight-exact`: Repeatable exact node name (never split on commas or stripped).
- `--highlight-color`: Border color for highlighted nodes (default: `red`; shortcut for `highlight.border_color`).
- `--hide-edge-tensors`: Omit edge tensor shape/dtype labels on very large graphs.
- `--profile`: Print before/after node & edge counts and load/pass/render timings.

### Python API

```python
from model_graph_viewer import (
    ConstantHidingPass,
    GraphvizRenderer,
    NodeHighlightingPass,
    WeightDecompressionFoldingPass,
    visualize_model,
)

result = visualize_model(
    "models/small_split_shared/openvino_model.xml",
    "examples/small_transformed.svg",
    passes=[
        ConstantHidingPass(),
        NodeHighlightingPass(["merge_add", "matmul_left"], border_color="red"),
    ],
    renderer=GraphvizRenderer(show_edge_tensors=True),
)

print(f"Saved: {result.output_path}")
print(f"Nodes: {result.initial_nodes} -> {result.final_nodes}")
print(f"Timings: load={result.timings.load_seconds:.3f}s, "
      f"passes={result.timings.transform_seconds:.3f}s, "
      f"render={result.timings.render_seconds:.3f}s")
```

You can also compose each stage manually:

```python
from model_graph_viewer import (
    ConstantHidingPass,
    GraphvizRenderer,
    OpenVINOParser,
    TransformationPipeline,
)

graph = OpenVINOParser().parse("models/small_split_shared/openvino_model.xml")
pipeline = TransformationPipeline([ConstantHidingPass()])
graph = pipeline.run(graph)
GraphvizRenderer().render_svg(graph, "out.svg")
```

---

## 3. Architecture & Key Design Decisions

The tool is structured as four decoupled stages:

```text
OpenVINO Model (.xml/.bin)
   |
   v  1. Model Loading (OpenVINOParser.parse -> ov.Core().read_model)
   v  2. Graph Construction (OpenVINOParser._convert_ov_model copies ops and connections)
ComputeGraph (framework-independent IR: Node, Edge, TensorInfo, VisualMetadata)
   |
   v  3. Graph Transformation (TransformationPipeline -> ordered passes)
Transformed ComputeGraph
   |
   v  4. Graph Rendering (GraphvizRenderer -> DOT -> SVG on disk)
SVG Diagram (.svg)
```

Key design choices:
- **Framework-independent `ComputeGraph`**: Nodes and edges have zero dependency on OpenVINO or Graphviz. Adding ONNX or PyTorch later only requires a new parser.
- **Unique IDs + read-only indexed fields**: `Node.node_id` (unique int) is completely separate from `Node.name` (so duplicate display names never collide). Indexed structural fields (`node.node_id`, `node.name`, and all `Edge` endpoints/ports) are read-only so passes cannot silently corrupt adjacency tables; renaming goes through `graph.rename_node(...)`.
- **Port-accurate multigraph with $O(1)$ lookups**: `ComputeGraph` maintains `_nodes`, `_edges`, `_in_edges`, `_out_edges`, and `_nodes_by_name` dictionaries. Each edge records `(src_node, src_port) -> (dst_node, dst_port)` with its own `edge_id`, naturally supporting parallel edges between the same pair of nodes and $O(V + E)$ transformation passes.
- **Stable OpenVINO op keys**: `OpenVINOParser` keys ops by `op.get_name()` (OpenVINO's internal unique C++ name) rather than `id(op)` (Python wrappers can be recreated across calls) or `get_friendly_name()` (can be duplicated). Raw `Constant` tensor buffers are never read or copied.
- **Deterministic output**: OpenVINO's `get_target_inputs()` returns a set, so the parser sorts each output's consumers by (node ID, input port). Edge IDs and generated SVGs are therefore identical across runs.
- **In-place passes**: Passes mutate `ComputeGraph` in place (avoiding full-graph deep copies on 5,000+ node models) while leaving the original OpenVINO model untouched (covered by a test that snapshots the `ov.Model` before and after all passes).
- **Uniform pass configuration**: The CLI builds every pass the same way, `build_pass(name, **options)`, from `--pass-option` values, so no pass is special-cased in `cli.py`.
- **Safe Graphviz HTML-like labels**: Node boxes use HTML-like `<TABLE>` labels with explicit `in <p>` and `out <p>` port cells on every node so each arrow visibly lands on its exact port, family-based op colors, normalized `Parameter` dtype/shape, backslash-safe escaping (`&#92;&#92;`), and preserved `(shared: <id>)` suffixes during truncation. `dg.pipe(format="svg")` gets the SVG back from Graphviz in memory, so no temporary `.gv` file is written next to the output (and a user's own file with that name is never touched).

---

## 4. Built-in Passes (Including Bonus Custom Pass)

1. **`highlight` (`NodeHighlightingPass`)**: Matches all nodes whose names appear in the provided list and stores red border styling in `node.visual` without mutating operation attributes.
2. **`hide-constants` (`ConstantHidingPass`)**: Folds `Constant` nodes into `[<dst_port>]: <dtype>[<shape>]` attributes on their consumers, tags multi-consumer constants with `(shared: <const_id>)` (preserved even across sequential partial-hiding passes), removes hidden edges, and deletes a Constant node only once zero visible connections remain. "Shared" means used by more than one consuming *operation*: a Constant wired into two input ports of the same op is listed under both ports (`[0]` and `[1]`) without a shared marker, since no other op references it.
3. **`fold-weight-converts` (`WeightDecompressionFoldingPass`, optional bonus)**:
   - **Problem identified on `TinyLlama-1.1B-Chat-v1.0`**: When exported with `--weight-format fp16`, OpenVINO stores weights as `fp16` `Constant` nodes followed by `Convert` (`fp16 -> fp32`) decompression nodes before nearly every `MatMul` and `Multiply`. In TinyLlama, `Constant` (1,257) and `Convert` (388) account for **52% of all nodes**. Hiding only `Constant` nodes still leaves 388 noisy `Convert` boxes cluttering the diagram.
   - **Solution**: `WeightDecompressionFoldingPass` collapses `Constant -> Convert -> Consumer` into a direct `Constant -> Consumer` edge annotated with `fp16->fp32[shape]` while leaving real activation `Convert` ops untouched. Chaining `fold-weight-converts,hide-constants` removes **both** the `Constant` and weight `Convert` boxes, shrinking TinyLlama from **3,168 nodes to 1,528 nodes (-51.8%)** and cutting SVG render time by **about 7x** (13.2s -> 1.8s, see the benchmark table).

---

## 5. Extensibility

### Adding a New Transformation Pass

Subclass `TransformationPass` and register it with `register_pass` (no parser or renderer edits required):

```python
from model_graph_viewer import ComputeGraph, TransformationPass, register_pass

class HighlightMatMulsPass(TransformationPass):
    pass_name = "highlight-matmuls"

    def apply(self, graph: ComputeGraph) -> ComputeGraph:
        for node in graph.nodes():
            if node.op_type == "MatMul":
                node.visual.border_color = "blue"
                node.visual.border_width = 2.0
        return graph

register_pass(HighlightMatMulsPass)
```

A registered pass is immediately available to `build_pass("highlight-matmuls")` and to the CLI entry point, and its constructor arguments automatically become `--pass-option highlight-matmuls.<arg>=...` values. To expose it on the command line, register it and then call the CLI from your own script:

```python
import sys
from model_graph_viewer import main, register_pass

register_pass(HighlightMatMulsPass)

if __name__ == "__main__":
    sys.exit(main())  # python my_viewer.py --model m.xml --output o.svg --passes highlight-matmuls
```

### Adding a New Model Format (e.g., ONNX)

Subclass `ModelParser` and register its file extension with `register_parser` (no pass or renderer edits required):

```python
from model_graph_viewer import ComputeGraph, ModelParser, register_parser

class ONNXParser(ModelParser):
    def parse(self, source) -> ComputeGraph:
        graph = ComputeGraph(name="onnx_model")
        # Populate graph.add_node(...) and graph.add_edge(...)
        return graph

register_parser(".onnx", ONNXParser)
```

---

## 6. Testing

Run the full unit and end-to-end test suite (19 tests):

```bash
pytest -v test_model_graph_viewer.py
```

The tests do not need the exported models in `models/`. They build their own small OpenVINO models in memory and write any output to temporary folders.

The test suite covers:
- Intermediate graph representation (ports, parallel edges between the same two nodes, duplicate names, dynamic/bounded/unknown-rank shapes, read-only index protection, safe `rename_node`, dangling-edge guards).
- `OpenVINOParser` (exact port-to-port edge topology, full attribute preservation on 9D `StridedSlice`, unexpanded `If` control-flow annotations, no raw weight copying, invalid/missing file errors).
- `NodeHighlightingPass`, `ConstantHidingPass` (single consumer, shared consumer, retained visible connection, multi-pass shared ID preservation), and `WeightDecompressionFoldingPass`.
- `TransformationPipeline` execution order and enable/disable toggles.
- The original `ov.Model` is unchanged after parsing and running all passes.
- `GraphvizRenderer` (valid SVG XML, red border specifically on the highlighted node's `<g>` element, rendering of unknown op types, literal `\N` and trailing-backslash escaping, empty node names, unconnected output ports, every edge landing on a numbered port cell, non-truncation of `(shared: <id>)`, filesystem error handling).
- End-to-end CLI execution, `--pass-option` configuration and its error messages, and a 5,002-node scalability test.

---

## 7. Example SVGs & Performance Benchmarks

### Testing Environment
- **Hardware**: Apple M5, 16 GB RAM
- **OS**: macOS 27.2.1 (arm64)
- **Software**: Python 3.14.10, OpenVINO 2026.4.1, Graphviz 14.1.2 (`dot`), `python-graphviz` 0.21

### Benchmark Results

| Model | Passes Applied | Nodes (Before -> After) | Edges (Before -> After) | Load | Passes | Render (SVG) | Total | Output SVG |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `small_split_shared` | none | 10 -> 10 | 11 -> 11 | 0.156s | 0.000s | 0.085s | 0.240s | [`examples/small_raw.svg`](./examples/small_raw.svg) (30 KB) |
| `small_split_shared` | `hide-constants,highlight` | 10 -> 7 | 11 -> 7 | 0.066s | 0.000s | 0.050s | 0.116s | [`examples/small_transformed.svg`](./examples/small_transformed.svg) (20 KB) |
| `mobilenet_v2` | none | 210 -> 210 | 219 -> 219 | 0.087s | 0.000s | 0.089s | 0.176s | [`examples/mobilenet_v2_raw.svg`](./examples/mobilenet_v2_raw.svg) (682 KB) |
| `mobilenet_v2` | `hide-constants` | 210 -> 155 | 219 -> 164 | 0.083s | 0.000s | 0.080s | 0.164s | [`examples/mobilenet_v2_hide_constants.svg`](./examples/mobilenet_v2_hide_constants.svg) (516 KB) |
| `mobilenet_v2` | `fold-weight-converts,hide-constants,highlight` | 210 -> 102 | 219 -> 111 | 0.085s | 0.000s | 0.066s | 0.151s | [`examples/mobilenet_v2_simplified.svg`](./examples/mobilenet_v2_simplified.svg) (338 KB) |
| **`TinyLlama-1.1B-Chat-v1.0`** | none (`--hide-edge-tensors`) | 3,168 -> 3,168 | 3,741 -> 3,741 | 0.357s | 0.000s | 13.155s | 13.512s | [`examples/tinyllama_raw.svg`](./examples/tinyllama_raw.svg) (9.7 MB) |
| **`TinyLlama-1.1B-Chat-v1.0`** | `hide-constants` (`--hide-edge-tensors`) | 3,168 -> 1,911 | 3,741 -> 2,429 | 0.339s | 0.002s | 3.173s | 3.514s | [`examples/tinyllama_hide_constants.svg`](./examples/tinyllama_hide_constants.svg) (6.0 MB) |
| **`TinyLlama-1.1B-Chat-v1.0`** | `fold-weight-converts,hide-constants,highlight` (`--hide-edge-tensors`) | 3,168 -> 1,528 | 3,741 -> 2,025 | 0.333s | 0.003s | 1.834s | 2.171s | [`examples/tinyllama_simplified.svg`](./examples/tinyllama_simplified.svg) (4.9 MB) |
| Synthetic 5K residual chain ([`benchmark_synthetic.py`](./benchmark_synthetic.py)) | `fold-weight-converts,hide-constants,highlight` | 5,002 -> 2,502 | 6,251 -> 3,751 | 0.008s (build) | 0.005s | 0.701s (raw: 1.379s) | 0.714s | written to a temp folder (7.7 MB; raw 15.8 MB) |

Each example row is one separate `python -m model_graph_viewer ... --profile` process using the commands in [`make_examples.py`](./make_examples.py), measured on 2026-11-28. Absolute render times vary by a few seconds with machine load (an earlier run of the same code on the same machine measured raw TinyLlama at 8.9s); the node/edge counts and the relative speedups are the stable numbers. Run `python benchmark_synthetic.py --render-raw` to reproduce the synthetic row.

### Bottleneck Analysis
- **Graph construction & transformation passes are not the bottleneck**: Loading 3,168 TinyLlama ops into `ComputeGraph` takes ~0.35s (mostly OpenVINO XML parsing), and running all three passes takes **3 milliseconds** (5 ms on the 5,002-node synthetic graph) thanks to $O(1)$ adjacency and name indexes and in-place mutation.
- **Graph structure, not node count, drives layout time**: The 5,002-node synthetic graph renders raw in 1.4s, while the smaller 3,168-node TinyLlama takes ~13s. The synthetic graph only has short edges between neighboring blocks; TinyLlama has long edges that span dozens of layers, which is what makes `dot`'s crossing-minimization expensive.
- **Graphviz `dot` layout is the primary bottleneck**: With default unbounded `dot` settings (`splines=polyline`, unbounded `mclimit`/`nslimit`), `TinyLlama-1.1B` stalled for **>180 seconds** because global broadcast tensors (such as rotary embedding `cos`/`sin` and the causal attention mask feeding all 22 transformer layers) blow up `dot`'s crossing-minimization and spline-routing phases.
- **Mitigation implemented**: `GraphvizRenderer` automatically applies bounded layout parameters (`splines=line`, `mclimit=0.1`, `nslimit=2`, `nslimit1=2`) once a graph reaches `large_graph_threshold` (1,000 nodes), bringing raw TinyLlama rendering down from **>180s to roughly 9-13s** and simplified TinyLlama down to **under 2s**.

---

## 8. Known Limitations & Possible Improvements

1. **Nested OpenVINO control-flow subgraphs**: Operations such as `If`, `Loop`, and `TensorIterator` are traversed at the top-level graph and annotated with a `subgraphs` summary attribute (`2 unexpanded (then: 3 ops, else: 3 ops)`) rather than recursively expanding nested bodies as Graphviz `cluster` subgraphs.
2. **Browser rendering of huge SVGs**: Even after a 52% node reduction, `tinyllama_simplified.svg` is 4.9 MB (thousands of SVG DOM elements), which can feel sluggish to pan/zoom in a browser.
3. **One parse per rendered variant**: Passes mutate the graph in place, so rendering both a raw and a simplified SVG from the same parse requires parsing twice (cheap: ~0.35s for TinyLlama). A `ComputeGraph.copy()` would remove this at the cost of extra memory.
4. **Highlighting by exact name only**: Names that match no node are ignored silently, and the long PyTorch-traced names needed for highlighting appear in full only in node tooltips (box titles are truncated at 48 characters).
5. **Possible future improvements**:
   - Add a **hierarchical pattern-collapsing pass** (e.g., grouping each repeated `RMSNorm`, `RoPE`, or `LlamaDecoderLayer` block into a single collapsible node) to reduce TinyLlama from ~1,500 nodes to ~30 high-level blocks.
   - Add an optional **ELKjs / Dagre / WebGL** renderer backend for interactive pan/zoom on 10,000+ node models. The renderer only reads `ComputeGraph`, so this needs no parser or pass changes; a small `Renderer` interface would formalize the boundary.
   - Add an **ONNX parser** via `register_parser(".onnx", ONNXParser)`.
