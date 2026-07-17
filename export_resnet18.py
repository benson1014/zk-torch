import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torchvision.models import resnet18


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
  scale_factor_log: 6
  cq_range_log: 10
  cq_range_lower_log: 9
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


def fuse_resnet18_for_eval(model: nn.Module) -> nn.Module:
    model.conv1 = fuse_conv_bn_eval(model.conv1, model.bn1)
    model.bn1 = nn.Identity()

    for layer_name in ["layer1", "layer2", "layer3", "layer4"]:
        layer = getattr(model, layer_name)
        for block in layer:
            block.conv1 = fuse_conv_bn_eval(block.conv1, block.bn1)
            block.bn1 = nn.Identity()
            block.conv2 = fuse_conv_bn_eval(block.conv2, block.bn2)
            block.bn2 = nn.Identity()
            if block.downsample is not None:
                block.downsample[0] = fuse_conv_bn_eval(block.downsample[0], block.downsample[1])
                block.downsample[1] = nn.Identity()

    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-size", type=int, default=32)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--pow-len-log", type=int, default=23)
    args = parser.parse_args()

    if args.image_size != 32:
        raise ValueError("This exporter keeps avgpool as Identity, so use --image-size 32 first.")

    torch.manual_seed(0)
    model = resnet18(weights=None).eval()
    model = fuse_resnet18_for_eval(model)
    model.avgpool = nn.Identity()

    x = torch.randn(args.batch, 3, args.image_size, args.image_size) * 0.01

    out_dir = Path("model")
    out_dir.mkdir(exist_ok=True)
    task = "resnet18"
    onnx_path = out_dir / f"{task}.onnx"
    input_path = out_dir / f"{task}_input.json"
    config_path = out_dir / f"config_{task}.yaml"

    torch.onnx.export(
        model,
        x,
        onnx_path.as_posix(),
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        do_constant_folding=False,
        dynamic_axes=None,
    )

    input_path.write_text(json.dumps({"input_data": [x.reshape(-1).tolist()]}), encoding="utf-8")
    write_config(config_path, onnx_path, input_path, task, args.pow_len_log)

    print(f"wrote {onnx_path}")
    print(f"wrote {input_path}")
    print(f"wrote {config_path}")
    print("model: torchvision resnet18(weights=None), input [batch,3,32,32], avgpool=Identity")


if __name__ == "__main__":
    main()
