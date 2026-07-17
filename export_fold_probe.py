import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn


class ZKTorchFoldProbe(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.w_static = nn.Parameter(torch.randn(in_dim, hidden) * 0.05)

    def forward(self, x, gate, dyn_rhs):
        # Constant RHS MatMul: expected CQLinBasicBlock in zkTorch MatMulLayer.
        h = torch.matmul(x, self.w_static)

        # Non-scalar elementwise Mul: expected MulBasicBlock.
        gated = h * gate

        # Dynamic RHS MatMul: expected MatMulBasicBlock.
        y = torch.matmul(gated, dyn_rhs)
        return y


def write_config(path: Path, onnx_path: Path, input_path: Path, task: str, pow_len_log: int):
    ptau_path = "challenge" if pow_len_log == 7 else f"challenge_{pow_len_log:04d}"
    config = f"""task: {task}
onnx:
  model_path: {onnx_path.as_posix()}
  input_path: {input_path.as_posix()}
ptau:
  ptau_path: {ptau_path}
  pow_len_log: {pow_len_log}
  loaded_pow_len_log: {pow_len_log}
sf:
  scale_factor_log: 3
  cq_range_log: 6
  cq_range_lower_log: 5
prover:
  model_path: {task}_models
  setup_path: {task}_setups
  enc_model_path: {task}_modelsEnc
  enc_input_path: {task}_inputsEnc
  enc_output_path: {task}_outputsEnc
  proof_path: {task}_proofs
  acc_proof_path: {task}_acc_proofs
  final_proof_path: {task}_final_proofs
  enable_layer_setup: true
verifier:
  enc_model_path: {task}_modelsEnc
  enc_input_path: {task}_inputsEnc
  enc_output_path: {task}_outputsEnc
  proof_path: {task}_proofs
"""
    path.write_text(config, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preset",
        choices=["small", "big"],
        default="small",
        help="small fits the repo's pow_len_log=7 challenge; big matches the note but needs a larger ptau.",
    )
    args = parser.parse_args()

    if args.preset == "small":
        batch, in_dim, hidden, out_dim = 4, 8, 8, 8
        pow_len_log = 7
        task = "fold_probe"
    else:
        batch, in_dim, hidden, out_dim = 8, 64, 64, 64
        pow_len_log = 13
        task = "fold_probe_big"

    torch.manual_seed(0)
    model = ZKTorchFoldProbe(in_dim, hidden, out_dim).eval()
    with torch.no_grad():
        model.w_static.mul_(0.4)
    input_scale = 0.25 if args.preset == "small" else 0.05
    x = torch.randn(batch, in_dim) * input_scale
    gate = torch.randn(batch, hidden) * input_scale
    dyn_rhs = torch.randn(hidden, out_dim) * input_scale

    with torch.no_grad():
        y = model(x, gate, dyn_rhs)
    print(f"output shape: {tuple(y.shape)}")

    out_dir = Path("model")
    out_dir.mkdir(exist_ok=True)
    onnx_path = out_dir / f"{task}.onnx"
    input_path = out_dir / f"{task}_input.json"
    config_path = out_dir / f"config_{task}.yaml"

    torch.onnx.export(
        model,
        (x, gate, dyn_rhs),
        onnx_path.as_posix(),
        input_names=["x", "gate", "dyn_rhs"],
        output_names=["y"],
        opset_version=17,
        do_constant_folding=False,
        dynamic_axes=None,
    )

    input_data = {
        "input_data": [
            x.reshape(-1).tolist(),
            gate.reshape(-1).tolist(),
            dyn_rhs.reshape(-1).tolist(),
        ]
    }
    input_path.write_text(json.dumps(input_data), encoding="utf-8")
    write_config(config_path, onnx_path, input_path, task, pow_len_log)

    print(f"wrote {onnx_path}")
    print(f"wrote {input_path}")
    print(f"wrote {config_path}")
    print("expected zkTorch blocks: CQLinBasicBlock, MulBasicBlock, MatMulBasicBlock")


if __name__ == "__main__":
    main()
