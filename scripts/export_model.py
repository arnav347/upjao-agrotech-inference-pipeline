"""
Export YOLOv8n to ONNX format for Triton Inference Server.

Downloads the pretrained YOLOv8n model, exports it to ONNX with a dynamic
batch axis, verifies the exported model with both single and batch inputs,
and copies it to the Triton model repository.
"""

import shutil
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

TRITON_MODEL_DIR = Path(__file__).resolve().parent.parent / "triton_models" / "yolov8n" / "1"
EXPORT_NAME = "yolov8n.onnx"


def export_model() -> Path:
    """Download YOLOv8n and export to ONNX with dynamic batch axis."""
    print("[1/4] Downloading YOLOv8n and exporting to ONNX...")
    model = YOLO("yolov8n.pt")
    export_path = model.export(format="onnx", dynamic=True, simplify=True, opset=17)
    print(f"       Exported to: {export_path}")
    return Path(export_path)


def verify_model(onnx_path: Path) -> None:
    """Verify ONNX model shapes with both single and batch inputs."""
    print("[2/4] Verifying ONNX model...")
    session = ort.InferenceSession(str(onnx_path))

    inp = session.get_inputs()[0]
    out = session.get_outputs()[0]
    print(f"       Input  -> name: '{inp.name}', shape: {inp.shape}, dtype: {inp.type}")
    print(f"       Output -> name: '{out.name}', shape: {out.shape}, dtype: {out.type}")

    # Single image inference
    dummy_single = np.random.randn(1, 3, 640, 640).astype(np.float32)
    result_single = session.run([out.name], {inp.name: dummy_single})
    assert result_single[0].shape == (1, 84, 8400), (
        f"Single inference shape mismatch: expected (1, 84, 8400), got {result_single[0].shape}"
    )
    print("       Single inference (1, 3, 640, 640) -> (1, 84, 8400) OK")

    # Batch inference
    dummy_batch = np.random.randn(4, 3, 640, 640).astype(np.float32)
    result_batch = session.run([out.name], {inp.name: dummy_batch})
    assert result_batch[0].shape == (4, 84, 8400), (
        f"Batch inference shape mismatch: expected (4, 84, 8400), got {result_batch[0].shape}"
    )
    print("       Batch  inference (4, 3, 640, 640) -> (4, 84, 8400) OK")

    if inp.name != "images":
        print(f"  WARNING: Input tensor name is '{inp.name}', expected 'images'.")
        print("           Update config.pbtxt accordingly!")
    if out.name != "output0":
        print(f"  WARNING: Output tensor name is '{out.name}', expected 'output0'.")
        print("           Update config.pbtxt accordingly!")


def copy_to_triton(onnx_path: Path) -> None:
    """Copy verified ONNX model to the Triton model repository."""
    print("[3/4] Copying to Triton model repository...")
    TRITON_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    dest = TRITON_MODEL_DIR / "model.onnx"
    shutil.copy2(onnx_path, dest)
    print(f"       Copied to: {dest}")


def cleanup(onnx_path: Path) -> None:
    """Remove intermediate export files."""
    print("[4/4] Cleaning up...")
    if onnx_path.exists():
        onnx_path.unlink()
    pt_path = onnx_path.with_suffix(".pt")
    if pt_path.exists():
        pt_path.unlink()
    print("       Done!")


def main() -> None:
    print("=" * 60)
    print("YOLOv8n ONNX Export for Triton Inference Server")
    print("=" * 60)

    onnx_path = export_model()
    verify_model(onnx_path)
    copy_to_triton(onnx_path)
    cleanup(onnx_path)

    print("\n" + "=" * 60)
    print("SUCCESS: Model ready at triton_models/yolov8n/1/model.onnx")
    print("Next: docker-compose up --build")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"\nERROR: {e}", file=sys.stderr)
        sys.exit(1)
