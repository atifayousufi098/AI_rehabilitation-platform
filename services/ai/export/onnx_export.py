"""ONNX and TFLite export pipeline for rehab AI models.

Exports:
  - RehabClassifier (LSTM)              → ONNX  → TFLite
  - TransformerRehabMultimodalModel     → ONNX

Usage (CLI):
    python -m services.ai.export.onnx_export --checkpoint path/to/rehab_model.pth
    python -m services.ai.export.onnx_export --model transformer --checkpoint path/to/transformer.pth
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class ExportConfig:
    checkpoint_path: str
    output_dir: str = "services/ai/exports"
    model_type: str = "lstm"          # "lstm" | "transformer" | "fusion"
    seq_len: int = 30
    feature_dim: int = 99             # camera features
    imu_feature_dim: int = 10         # IMU features (fusion/transformer only)
    opset_version: int = 17
    simplify: bool = True             # requires onnxsim if True
    export_tflite: bool = True


def _load_lstm(checkpoint_path: str, feature_dim: int) -> nn.Module:
    from services.ai.training.model import RehabClassifier
    device = torch.device("cpu")
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
        mc   = ckpt.get("config", {})
        model = RehabClassifier(
            input_size=int(mc.get("input_size", feature_dim)),
            hidden_size=int(mc.get("hidden_size", 128)),
            num_classes=int(mc.get("num_classes", 2)),
        )
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model = RehabClassifier(input_size=feature_dim)
    return model.eval()


def _load_transformer(checkpoint_path: str) -> Tuple[nn.Module, object]:
    from services.ai.improvement.transformer_model import (
        TransformerRehabMultimodalModel,
        TransformerFusionConfig,
    )
    cfg   = TransformerFusionConfig()
    model = TransformerRehabMultimodalModel(cfg)
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    return model.eval(), cfg


def _load_fusion(checkpoint_path: str, feature_dim: int, imu_dim: int) -> nn.Module:
    from services.ai.fusion.fusion_model import MultiModalFusionModel
    model = MultiModalFusionModel(
        camera_input_size=feature_dim,
        imu_input_size=imu_dim,
    )
    if checkpoint_path and os.path.exists(checkpoint_path):
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt), strict=False)
    return model.eval()


def export_onnx(cfg: ExportConfig) -> str:
    """Export model to ONNX. Returns path to saved .onnx file."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    out_path = str(Path(cfg.output_dir) / f"rehab_{cfg.model_type}.onnx")

    with torch.no_grad():
        if cfg.model_type == "lstm":
            model = _load_lstm(cfg.checkpoint_path, cfg.feature_dim)
            dummy = torch.randn(1, cfg.seq_len, cfg.feature_dim)
            input_names  = ["camera_sequence"]
            output_names = ["correctness_logits"]
            dynamic_axes = {
                "camera_sequence":    {0: "batch"},
                "correctness_logits": {0: "batch"},
            }
            torch.onnx.export(
                model, dummy, out_path,
                opset_version=cfg.opset_version,
                input_names=input_names,
                output_names=output_names,
                dynamic_axes=dynamic_axes,
            )

        elif cfg.model_type == "transformer":
            model, t_cfg = _load_transformer(cfg.checkpoint_path)
            dummy_cam = torch.randn(1, cfg.seq_len, t_cfg.camera_input_dim)
            dummy_imu = torch.randn(1, cfg.seq_len, t_cfg.imu_input_dim)

            # Transformer forward returns dict — wrap for ONNX compatibility
            class _Wrapper(nn.Module):
                def __init__(self, m):
                    super().__init__()
                    self.m = m
                def forward(self, cam, imu):
                    out = self.m(cam, imu)
                    return out["correctness_logits"], out["confidence"]

            wrapped = _Wrapper(model)
            torch.onnx.export(
                wrapped, (dummy_cam, dummy_imu), out_path,
                opset_version=cfg.opset_version,
                input_names=["camera_sequence", "imu_sequence"],
                output_names=["correctness_logits", "confidence"],
                dynamic_axes={
                    "camera_sequence":    {0: "batch"},
                    "imu_sequence":       {0: "batch"},
                    "correctness_logits": {0: "batch"},
                    "confidence":         {0: "batch"},
                },
            )

        elif cfg.model_type == "fusion":
            model = _load_fusion(cfg.checkpoint_path, cfg.feature_dim, cfg.imu_feature_dim)
            dummy_cam = torch.randn(1, cfg.seq_len, cfg.feature_dim)
            dummy_imu = torch.randn(1, cfg.seq_len, cfg.imu_feature_dim)
            torch.onnx.export(
                model, (dummy_cam, dummy_imu), out_path,
                opset_version=cfg.opset_version,
                input_names=["camera_sequence", "imu_sequence"],
                output_names=["correctness_logits"],
                dynamic_axes={
                    "camera_sequence":    {0: "batch"},
                    "imu_sequence":       {0: "batch"},
                    "correctness_logits": {0: "batch"},
                },
            )
        else:
            raise ValueError(f"Unknown model_type: {cfg.model_type!r}")

    # Optional: simplify with onnxsim
    if cfg.simplify:
        try:
            import onnx
            from onnxsim import simplify as onnx_simplify  # type: ignore
            model_onnx = onnx.load(out_path)
            simplified, ok = onnx_simplify(model_onnx)
            if ok:
                onnx.save(simplified, out_path)
                print(f"[ONNX] Simplified model saved: {out_path}")
        except ImportError:
            print("[ONNX] onnxsim not installed — skipping simplification")
        except Exception as e:
            print(f"[ONNX] Simplification failed (non-fatal): {e}")

    size_kb = os.path.getsize(out_path) / 1024
    print(f"[ONNX] Exported {cfg.model_type} → {out_path}  ({size_kb:.1f} KB)")
    return out_path


def export_tflite(onnx_path: str, output_dir: str) -> Optional[str]:
    """Convert ONNX → TFLite via onnx-tf + TensorFlow Lite converter.

    Requires: pip install onnx-tf tensorflow
    Falls back gracefully if TF is not installed.
    """
    tflite_path = str(Path(output_dir) / (Path(onnx_path).stem + ".tflite"))
    try:
        import onnx
        import onnx_tf  # type: ignore
        import tensorflow as tf  # type: ignore

        onnx_model  = onnx.load(onnx_path)
        tf_rep      = onnx_tf.backend.prepare(onnx_model)
        tf_model_dir = tflite_path + "_saved_model"
        tf_rep.export_graph(tf_model_dir)

        converter = tf.lite.TFLiteConverter.from_saved_model(tf_model_dir)
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        tflite_model = converter.convert()

        with open(tflite_path, "wb") as f:
            f.write(tflite_model)

        size_kb = os.path.getsize(tflite_path) / 1024
        print(f"[TFLite] Exported → {tflite_path}  ({size_kb:.1f} KB)")
        return tflite_path

    except ImportError:
        print("[TFLite] onnx-tf or tensorflow not installed — skipping TFLite export.")
        print("         Install with: pip install onnx-tf tensorflow")
        return None
    except Exception as e:
        print(f"[TFLite] Export failed: {e}")
        return None


def run_export(cfg: ExportConfig) -> dict:
    """Run full export pipeline. Returns paths dict."""
    results = {}
    onnx_path = export_onnx(cfg)
    results["onnx"] = onnx_path

    if cfg.export_tflite and cfg.model_type == "lstm":
        tflite_path = export_tflite(onnx_path, cfg.output_dir)
        results["tflite"] = tflite_path

    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Export rehab AI model to ONNX / TFLite")
    parser.add_argument("--checkpoint",   default="services/ai/training/checkpoints/rehab_model.pth")
    parser.add_argument("--model",        default="lstm", choices=["lstm", "transformer", "fusion"])
    parser.add_argument("--output-dir",   default="services/ai/exports")
    parser.add_argument("--no-tflite",    action="store_true")
    parser.add_argument("--no-simplify",  action="store_true")
    parser.add_argument("--seq-len",      type=int, default=30)
    parser.add_argument("--feature-dim",  type=int, default=99)
    args = parser.parse_args()

    cfg = ExportConfig(
        checkpoint_path=args.checkpoint,
        model_type=args.model,
        output_dir=args.output_dir,
        export_tflite=not args.no_tflite,
        simplify=not args.no_simplify,
        seq_len=args.seq_len,
        feature_dim=args.feature_dim,
    )
    results = run_export(cfg)
    print("Export complete:", results)
