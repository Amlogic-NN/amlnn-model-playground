#
# Copyright (C) 2026 Amlogic, Inc. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
"""Replace ONNX CumSum nodes with an equivalent constant-triangular MatMul.

Used as a library by ``export_adla.py`` (encoder only): call
``rewrite_cumsum_nodes(src, output_dir)``. Also usable standalone:

    python fix_cumsum.py --src encoder.onnx --dst encoder-nocumsum.onnx

CumSum along axis k:  y[j] = sum_i x[i] * M[j, i], with M built from the
exclusive/reverse flags, applied as y = move_axis_to_last(x) @ M^T.
"""

import argparse
from pathlib import Path

import numpy as np


def _dims_of(value_info):
    tensor_type = value_info.type.tensor_type
    if not tensor_type.HasField("shape"):
        return None
    dims = []
    for d in tensor_type.shape.dim:
        if d.HasField("dim_value"):
            dims.append(d.dim_value)
        elif d.HasField("dim_param") and d.dim_param:
            dims.append(None)
        else:
            dims.append(None)
    return dims


def _constant_value(initializers, constant_nodes, name):
    """Resolve a scalar from an initializer, a Constant node, or a pass-through of either."""
    from onnx import numpy_helper

    seen = set()
    while name is not None and name not in seen:
        seen.add(name)
        if name in initializers:
            return int(np.asarray(initializers[name]).reshape(-1)[0])
        node = constant_nodes.get(name)
        if node is None:
            return None
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    return int(numpy_helper.to_array(attr.t).reshape(-1)[0])
            return None
        if node.op_type in ("Cast", "Reshape", "Squeeze", "Unsqueeze"):
            name = node.input[0]
            continue
        return None
    return None


def _cumsum_matrix(total, exclusive, reverse):
    inclusive = not exclusive
    idx = np.arange(total)
    if reverse:
        mask = (idx[None, :] >= idx[:, None]) if inclusive else (idx[None, :] > idx[:, None])
    else:
        mask = (idx[None, :] <= idx[:, None]) if inclusive else (idx[None, :] < idx[:, None])
    return mask.astype(np.float32)


def _measure_shapes(src_path, tensor_names):
    """Run the model once and return {name: actual shape} for the given tensors."""
    import onnx
    import onnxruntime as ort
    from onnx import helper

    model = onnx.load(str(src_path))
    graph = model.graph
    extra = []
    for name in tensor_names:
        value_info = helper.make_empty_tensor_value_info(name)
        graph.output.append(value_info)
        extra.append(name)

    probe = str(src_path) + ".probe.onnx"
    onnx.save(model, probe)
    session = ort.InferenceSession(probe, providers=["CPUExecutionProvider"])
    feeds = {}
    rng = np.random.default_rng(0)
    for info in session.get_inputs():
        shape = [1 if (isinstance(d, str) or d is None) else d for d in info.shape]
        if "int" in info.type:
            feeds[info.name] = np.zeros(shape, dtype=np.int64)
        else:
            feeds[info.name] = rng.standard_normal(shape).astype(np.float32)
    outputs = session.run(extra, feeds)
    session = None
    Path(probe).unlink()
    return dict(zip(extra, [list(o.shape) for o in outputs]))


def _run_ort(path):
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    feeds = {}
    rng = np.random.default_rng(0)
    for info in session.get_inputs():
        shape = [1 if (isinstance(d, str) or d is None) else d for d in info.shape]
        if "int" in info.type:
            feeds[info.name] = np.zeros(shape, dtype=np.int64)
        else:
            feeds[info.name] = rng.standard_normal(shape).astype(np.float32)
    return session.run(None, feeds)


def rewrite_cumsum_nodes(src_path, output_dir, dst_path=None):
    """Rewrite CumSum nodes to constant-triangular MatMul and verify equivalence.

    Saves the rewritten graph (default ``<output_dir>/<stem>_nocumsum.onnx``)
    and returns its path, or None when the graph has no CumSum. Aborts if any
    CumSum cannot be rewritten.
    """
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(src_path))
    cumsums = [n for n in model.graph.node if n.op_type == "CumSum"]
    if not cumsums:
        return None

    print(f"    CumSum nodes: {len(cumsums)} -> rewriting as constant-triangular MatMul")
    graph = model.graph
    initializers = {init.name: numpy_helper.to_array(init) for init in graph.initializer}
    constant_nodes = {n.output[0]: n for n in graph.node if n.op_type == "Constant"}

    x_names = []
    for node in cumsums:
        if node.input[0] not in x_names:
            x_names.append(node.input[0])
    measured = _measure_shapes(src_path, x_names)
    for name, shape in measured.items():
        print(f"      measured {name}: {shape}")

    new_nodes = []
    new_inits = []
    replaced = 0
    skipped = []
    for index, node in enumerate(model.graph.node):
        if node.op_type != "CumSum":
            new_nodes.append(node)
            continue

        x_name = node.input[0]
        out_name = node.output[0]
        dims = measured.get(x_name)
        axis_raw = _constant_value(initializers, constant_nodes,
                                   node.input[1] if len(node.input) > 1 else "")
        axis = axis_raw if axis_raw is not None else (0 if len(node.input) <= 1 else None)
        exclusive = bool(_constant_value(initializers, constant_nodes,
                                         node.input[2] if len(node.input) > 2 else "") or 0)
        reverse = bool(_constant_value(initializers, constant_nodes,
                                       node.input[3] if len(node.input) > 3 else "") or 0)

        if not dims or axis is None or len(dims) <= axis or dims[axis] in (None, 0):
            skipped.append((out_name, dims, axis))
            new_nodes.append(node)
            continue

        rank = len(dims)
        total = dims[axis]
        matrix = _cumsum_matrix(total, exclusive, reverse)
        suffix = f"_cs{index}"

        perm = [d for d in range(rank) if d != axis] + [axis]
        inverse = [perm.index(d) for d in range(rank)]

        moved = f"{out_name}_moved{suffix}"
        weight = f"{out_name}_tri{suffix}"
        product = f"{out_name}_prod{suffix}"
        result = f"{out_name}_res{suffix}"

        new_nodes.append(helper.make_node(
            "Transpose", [x_name], [moved], perm=perm, name=f"cumsum_move_in{suffix}"))
        new_inits.append(numpy_helper.from_array(np.ascontiguousarray(matrix.T), weight))
        new_nodes.append(helper.make_node(
            "MatMul", [moved, weight], [product], name=f"cumsum_matmul{suffix}"))
        new_nodes.append(helper.make_node(
            "Transpose", [product], [result], perm=inverse, name=f"cumsum_move_out{suffix}"))
        new_nodes.append(helper.make_node(
            "Identity", [result], [out_name], name=f"cumsum_alias{suffix}"))
        replaced += 1
        print(f"      replaced {out_name}: x{dims} axis={axis} T={total} "
              f"exclusive={exclusive} reverse={reverse}")

    if skipped:
        for out_name, dims, axis in skipped:
            print(f"      left as CumSum (could not measure): {out_name} x{dims} axis={axis}")
        raise SystemExit("some CumSum nodes could not be rewritten; aborting")

    del graph.node[:]
    graph.node.extend(new_nodes)
    for init in new_inits:
        graph.initializer.append(init)

    if dst_path is None:
        dst_path = Path(output_dir) / f"{src_path.stem}_nocumsum.onnx"
    onnx.save(model, str(dst_path))
    print(f"      wrote {dst_path}")

    base = _run_ort(src_path)
    fixed = _run_ort(dst_path)
    worst = 0.0
    for a, b in zip(base, fixed):
        worst = max(worst, float(np.max(np.abs(a - b))))
    print(f"      verify: {len(base)} outputs, max abs diff {worst:.3e}")
    return dst_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", required=True, help="Input ONNX containing CumSum nodes")
    parser.add_argument("--dst", required=True, help="Output ONNX path")
    args = parser.parse_args()
    rewrite_cumsum_nodes(Path(args.src), Path(args.dst).parent, Path(args.dst))


if __name__ == "__main__":
    main()
