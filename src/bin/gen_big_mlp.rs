use prost::Message;
use std::fs;
use tract_onnx::pb::{
  tensor_proto, tensor_shape_proto, type_proto, GraphProto, ModelProto, NodeProto,
  OperatorSetIdProto, TensorProto, TensorShapeProto, TypeProto, ValueInfoProto,
};

const INPUT_DIM: usize = 16;
const HIDDEN_1: usize = 32;
const HIDDEN_2: usize = 32;
const HIDDEN_3: usize = 16;
const OUTPUT_DIM: usize = 8;

fn dim(value: i64) -> tensor_shape_proto::Dimension {
  tensor_shape_proto::Dimension {
    denotation: String::new(),
    value: Some(tensor_shape_proto::dimension::Value::DimValue(value)),
  }
}

fn value_info(name: &str, shape: &[i64]) -> ValueInfoProto {
  ValueInfoProto {
    name: name.to_string(),
    r#type: Some(TypeProto {
      denotation: String::new(),
      value: Some(type_proto::Value::TensorType(type_proto::Tensor {
        elem_type: tensor_proto::DataType::Float as i32,
        shape: Some(TensorShapeProto {
          dim: shape.iter().copied().map(dim).collect(),
        }),
      })),
    }),
    doc_string: String::new(),
  }
}

fn node(name: &str, op_type: &str, inputs: &[&str], outputs: &[&str]) -> NodeProto {
  NodeProto {
    input: inputs.iter().map(|x| x.to_string()).collect(),
    output: outputs.iter().map(|x| x.to_string()).collect(),
    name: name.to_string(),
    op_type: op_type.to_string(),
    domain: String::new(),
    attribute: vec![],
    doc_string: String::new(),
  }
}

fn weight_value(index: usize) -> f32 {
  match index % 7 {
    0 => -0.125,
    1 => -0.0625,
    2 => -0.03125,
    3 => 0.0,
    4 => 0.03125,
    5 => 0.0625,
    _ => 0.125,
  }
}

fn bias_value(index: usize) -> f32 {
  match index % 5 {
    0 => -0.0625,
    1 => -0.03125,
    2 => 0.0,
    3 => 0.03125,
    _ => 0.0625,
  }
}

fn tensor(name: &str, dims: &[i64], data: Vec<f32>) -> TensorProto {
  TensorProto {
    dims: dims.to_vec(),
    data_type: tensor_proto::DataType::Float as i32,
    segment: None,
    float_data: data,
    int32_data: vec![],
    string_data: vec![],
    int64_data: vec![],
    name: name.to_string(),
    doc_string: String::new(),
    raw_data: vec![],
    double_data: vec![],
    uint64_data: vec![],
    external_data: vec![],
    data_location: None,
  }
}

fn dense_weight(name: &str, rows: usize, cols: usize, offset: usize) -> TensorProto {
  let data = (0..rows * cols).map(|i| weight_value(i + offset)).collect();
  tensor(name, &[rows as i64, cols as i64], data)
}

fn dense_bias(name: &str, len: usize, offset: usize) -> TensorProto {
  let data = (0..len).map(|i| bias_value(i + offset)).collect();
  tensor(name, &[len as i64], data)
}

fn main() {
  let graph = GraphProto {
    name: "big_mlp_16_32_32_16_8".to_string(),
    node: vec![
      node("dense1_matmul", "MatMul", &["input", "w1"], &["dense1_mm"]),
      node("dense1_add", "Add", &["dense1_mm", "b1"], &["dense1_pre_relu"]),
      node("dense1_relu", "Relu", &["dense1_pre_relu"], &["dense1"]),
      node("dense2_matmul", "MatMul", &["dense1", "w2"], &["dense2_mm"]),
      node("dense2_add", "Add", &["dense2_mm", "b2"], &["dense2_pre_relu"]),
      node("dense2_relu", "Relu", &["dense2_pre_relu"], &["dense2"]),
      node("dense3_matmul", "MatMul", &["dense2", "w3"], &["dense3_mm"]),
      node("dense3_add", "Add", &["dense3_mm", "b3"], &["dense3_pre_relu"]),
      node("dense3_relu", "Relu", &["dense3_pre_relu"], &["dense3"]),
      node("output_matmul", "MatMul", &["dense3", "w4"], &["output_mm"]),
      node("output_add", "Add", &["output_mm", "b4"], &["output"]),
    ],
    initializer: vec![
      dense_weight("w1", INPUT_DIM, HIDDEN_1, 0),
      dense_bias("b1", HIDDEN_1, 0),
      dense_weight("w2", HIDDEN_1, HIDDEN_2, 13),
      dense_bias("b2", HIDDEN_2, 7),
      dense_weight("w3", HIDDEN_2, HIDDEN_3, 29),
      dense_bias("b3", HIDDEN_3, 11),
      dense_weight("w4", HIDDEN_3, OUTPUT_DIM, 43),
      dense_bias("b4", OUTPUT_DIM, 17),
    ],
    sparse_initializer: vec![],
    doc_string: "Deterministic larger MLP for zk-torch compatibility testing.".to_string(),
    input: vec![value_info("input", &[INPUT_DIM as i64])],
    output: vec![value_info("output", &[OUTPUT_DIM as i64])],
    value_info: vec![],
    quantization_annotation: vec![],
  };

  let model = ModelProto {
    ir_version: 8,
    opset_import: vec![OperatorSetIdProto {
      domain: String::new(),
      version: 13,
    }],
    producer_name: "zk-torch local generator".to_string(),
    producer_version: "1".to_string(),
    domain: String::new(),
    model_version: 1,
    doc_string: "MLP architecture: 16 -> 32 -> 32 -> 16 -> 8, with ReLU after the first three affine layers.".to_string(),
    graph: Some(graph),
    metadata_props: vec![],
    training_info: vec![],
    functions: vec![],
  };

  let mut bytes = Vec::new();
  model.encode(&mut bytes).expect("encode ONNX model");
  fs::write("big_mlp.onnx", bytes).expect("write big_mlp.onnx");

  let input_values = (0..INPUT_DIM)
    .map(|i| format!("{:.5}", ((i as f64 % 9.0) - 4.0) / 16.0))
    .collect::<Vec<_>>()
    .join(", ");
  fs::write(
    "big_mlp_input.json",
    format!("{{\"input_data\": [[{}]]}}\n", input_values),
  )
  .expect("write big_mlp_input.json");

  fs::write(
    "config_big_mlp.yaml",
    r#"task: big_mlp
onnx:
  model_path: big_mlp.onnx
  input_path: big_mlp_input.json
ptau:
  ptau_path: challenge
  pow_len_log: 7
  loaded_pow_len_log: 7
sf:
  scale_factor_log: 3
  cq_range_log: 6
  cq_range_lower_log: 5
prover:
  model_path: big_mlp_models
  setup_path: big_mlp_setups
  enc_model_path: big_mlp_modelsEnc
  enc_input_path: big_mlp_inputsEnc
  enc_output_path: big_mlp_outputsEnc
  proof_path: big_mlp_proofs
  acc_proof_path: big_mlp_acc_proofs
  final_proof_path: big_mlp_final_proofs
  enable_layer_setup: true
verifier:
  enc_model_path: big_mlp_modelsEnc
  enc_input_path: big_mlp_inputsEnc
  enc_output_path: big_mlp_outputsEnc
  proof_path: big_mlp_proofs
"#,
  )
  .expect("write config_big_mlp.yaml");

  println!("generated big_mlp.onnx");
  println!("generated big_mlp_input.json");
  println!("generated config_big_mlp.yaml");
}
