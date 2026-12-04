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
"""Export a zipformer streaming ASR ONNX model (encoder / decoder / joiner) to ADLA.

Zipformer transducer deploys as THREE models:

  encoder  : 103-frame window of 80-dim fbank -> 24 encoder_out frames + new cache states
  decoder  : last two emitted token ids (y)   -> predictor hidden state
  joiner   : [encoder_frame, decoder_state]   -> vocab logits

Run once per component, e.g.:

  python export_adla.py --component encoder --onnx ../model/encoder.onnx \
      --target-platform 007 --adla ../model
  python export_adla.py --component decoder --onnx ../model/decoder.onnx \
      --target-platform 007 --adla ../model
  python export_adla.py --component joiner  --onnx ../model/joiner.onnx \
      --target-platform 007 --adla ../model

Encoder note: the streaming encoder ONNX contains CumSum nodes; this script
uses fix_cumsum.py to rewrite them into constant-triangular MatMul (outputs
verified equivalent with onnxruntime) before handing the graph to the toolkit.
"""

import argparse
from pathlib import Path

from amlnn.api import AMLNN

from fix_cumsum import rewrite_cumsum_nodes

DEFAULT_QUANT = "w8a16"


def read_onnx_inputs(model_path):
    """Best-effort input name/shape discovery from the ONNX graph.

    Dynamic dimensions are pinned to 1, which matches the exported streaming
    zipformer graphs (batch = 1, window length is already fixed in the graph).
    """
    import onnx

    model = onnx.load(str(model_path))
    names, shapes = [], []
    for info in model.graph.input:
        names.append(info.name)
        dims = []
        for d in info.type.tensor_type.shape.dim:
            dims.append(d.dim_value if d.dim_value > 0 else 1)
        shapes.append(dims)
    return names, shapes


def main():
    parser = argparse.ArgumentParser(description="Export zipformer ONNX to ADLA")
    parser.add_argument("--component", required=True, choices=["encoder", "decoder", "joiner"],
                        help="Which zipformer component this ONNX is")
    parser.add_argument("--onnx", required=True, help="Path to the component ONNX model")
    parser.add_argument("--target-platform", required=True,
                        help="Platform ID, for example: 003, 005, 006, 007")
    parser.add_argument("--adla", default="../model", help="Output directory for the generated ADLA model (default: ../model)")
    parser.add_argument("--quantized-dtype", default=DEFAULT_QUANT,
                        choices=["w8a16", "w16a16", "w8a8"],
                        help="Weight quantization (default: w8a16)")
    parser.add_argument("--quantized-method", default="perchannel",
                        choices=["perchannel", "perlayer"],
                        help="Weight quantization granularity (default: perchannel)")
    parser.add_argument("--activation-dtype", default="f16",
                        help="Activation dtype (default: f16)")
    parser.add_argument("--weight-quant-algo", default="normal",
                        help="Weight quantization algorithm (default: normal). "
                        "Use sinq on decoder when quant accuracy is poor (toolkit whl must support sinq).")
    args = parser.parse_args()

    model_path = Path(args.onnx).resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")

    quantized_dtype = args.quantized_dtype

    inputs, input_shapes = read_onnx_inputs(model_path)

    output_dir = Path(args.adla).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"==> exporting {args.component}: {model_path.name}")
    print(f"    inputs ({len(inputs)}): {list(zip(inputs, input_shapes))}")
    print(f"    quantized_dtype={quantized_dtype}, activation_dtype={args.activation_dtype}, "
          f"weight_quant_algo={args.weight_quant_algo}")

    # Only the encoder carries CumSum nodes.
    onnx_for_load = model_path
    if args.component == "encoder":
        onnx_for_load = rewrite_cumsum_nodes(model_path, output_dir) or model_path

    amlnn = AMLNN(log_level="INFO")
    amlnn.load_onnx(
        model=str(onnx_for_load),
        inputs=inputs,
        input_shapes=input_shapes,
    )
    amlnn.config(
        quantized_dtype=quantized_dtype,
        activation_dtype=args.activation_dtype,
        quantized_method=args.quantized_method,
        weight_quant_algo=args.weight_quant_algo,
        target_platform=f"PRODUCT_PID0XA{args.target_platform.zfill(3)}",
        output_dir=str(output_dir),
    )
    amlnn.compile()
    amlnn.export_adla()
    amlnn.uninit()

    if onnx_for_load != model_path:
        # intermediate CumSum-free ONNX: only kept if the export failed above
        Path(onnx_for_load).unlink(missing_ok=True)

    adla_path = output_dir / f"{model_path.stem}_{quantized_dtype}.adla"
    print(f"done. ADLA model written to: {adla_path}")


if __name__ == "__main__":
    main()
