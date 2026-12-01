#!/usr/bin/env python3
"""Classify one image with the bundled A311Y3 MobileNetV2 via nnserver2."""
import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image
from amlnn_link.nnclient import NNServerClient

EXAMPLE = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = EXAMPLE / "model" / "mobilenetv2_int8.adla"
DEFAULT_LABELS = EXAMPLE / "model" / "imagenet_labels_1001.txt"
DEFAULT_IMAGE = EXAMPLE / "input" / "cat_224x224.jpg"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Board IP running nnserver2")
    parser.add_argument("--port", type=int, default=8308)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--image", type=Path, default=DEFAULT_IMAGE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--topk", type=int, default=5)
    args = parser.parse_args()

    for label, path in (("model", args.model), ("image", args.image), ("labels", args.labels)):
        if not path.is_file():
            parser.error(f"{label} file not found: {path}")
    if args.topk < 1:
        parser.error("--topk must be positive")
    labels = args.labels.read_text(encoding="utf-8").splitlines()
    if len(labels) != 1001:
        parser.error(f"expected 1001 labels, got {len(labels)}")

    client = NNServerClient(args.host, args.port, transport="socket")
    try:
        remote = dict(client.list_files())
        name = args.model.name
        if name in remote and remote[name] != args.model.stat().st_size:
            raise ValueError(f"board has a different {name}; choose another model name")
        if not client.load_model(str(args.model)):
            raise RuntimeError("board rejected this ADLA model; check chip and runtime compatibility")
        info = client.get_model_info(name)
        if not info or len(info["inputs"]) != 1 or len(info["outputs"]) != 1:
            raise RuntimeError("expected a loaded model with one input and one output")
        input_meta, output_meta = info["inputs"][0], info["outputs"][0]
        shape = tuple(input_meta["shape"])
        if len(shape) != 4 or shape[0] != 1 or shape[3] != 3 or input_meta["dtype"] != 2:
            raise ValueError(f"unsupported input shape/type: {shape}, {input_meta['dtype']}")
        if output_meta["dtype"] != 2 or output_meta["n_elems"] != len(labels):
            raise ValueError("model output does not match the 1001-class int8 labels")
        height, width = shape[1:3]
        with Image.open(args.image) as image:
            pixels = np.asarray(image.convert("RGB").resize((width, height), Image.Resampling.BILINEAR),
                                dtype=np.float32)
        scale, zero_point = float(input_meta["scale"]), int(input_meta["zero_point"])
        if scale <= 0:
            raise ValueError("invalid model input scale")
        tensor = np.clip(np.rint((pixels / 255.0) / scale + zero_point),
                         -128, 127).astype(np.int8)[None, ...]
        payloads = client.infer_model(name, [tensor])
        if not payloads or not isinstance(payloads[0], (bytes, bytearray)):
            raise RuntimeError("inference returned no classification tensor")
        raw = np.frombuffer(payloads[0], dtype=np.int8)
        if raw.size != len(labels):
            raise RuntimeError(f"expected {len(labels)} scores, got {raw.size}")
        scores = (raw.astype(np.float32) - int(output_meta["zero_point"])) * float(output_meta["scale"])
        print(f"image: {args.image}")
        for rank, index in enumerate(np.argsort(scores)[-args.topk:][::-1], 1):
            print(f"{rank}. {labels[index]} (class {index}, score {scores[index]:.4f})")
        return 0
    finally:
        client.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, RuntimeError) as error:
        print(f"link_classify: {error}", file=sys.stderr)
        sys.exit(1)
