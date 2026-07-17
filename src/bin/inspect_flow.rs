use ark_bn254::{Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::bn::Bn;
use ark_ec::pairing::PairingOutput;
use ark_poly::univariate::DensePolynomial;
use ark_serialize::CanonicalDeserialize;
use ndarray::ArrayD;
use std::fmt::Write as _;
use std::fs;
use std::fs::File;
use std::fs::OpenOptions;
use std::io::Write as IoWrite;
use std::path::Path;
use tract_onnx::prelude::{DatumType, Framework};
use tract_onnx::tensor::load_tensor;
use zk_torch::basic_block::{Data, DataEnc};
use zk_torch::{onnx, util, CONFIG};

const LOG_PATH: &str = "inspect_flow.log";
const MAX_VALUES: usize = 128;
const MAX_DATA_CELLS: usize = 8;
const HEX_PREVIEW_BYTES: usize = 96;

type Proof = (Vec<G1Affine>, Vec<G2Affine>, Vec<Fr>);
type AccProof = (Vec<G1Affine>, Vec<G2Affine>, Vec<Fr>, Vec<PairingOutput<Bn<ark_bn254::Config>>>);
type Setup = (Vec<G1Projective>, Vec<G2Projective>, Vec<DensePolynomial<Fr>>);

fn fr_values(a: &ArrayD<Fr>) -> Vec<i128> {
  a.iter().map(|x| util::fr_to_int(*x)).collect()
}

fn shown_ints(values: &[i128]) -> String {
  let shown = values.iter().take(MAX_VALUES).map(|x| x.to_string()).collect::<Vec<_>>().join(", ");
  if values.len() > MAX_VALUES {
    format!("{shown} ... ({} more)", values.len() - MAX_VALUES)
  } else {
    shown
  }
}

fn push_array(log: &mut String, label: &str, a: &ArrayD<Fr>) {
  let values = fr_values(a);
  let _ = writeln!(log, "{label}");
  let _ = writeln!(log, "  shape: {:?}", a.shape());
  let _ = writeln!(log, "  len: {}", values.len());
  let _ = writeln!(log, "  values_as_signed_int: [{}]", shown_ints(&values));
}

fn push_f32_array(log: &mut String, label: &str, shape: &[usize], values: &[f32]) {
  let shown = values.iter().take(MAX_VALUES).map(|x| format!("{x:.8}")).collect::<Vec<_>>().join(", ");
  let suffix = if values.len() > MAX_VALUES {
    format!(" ... ({} more)", values.len() - MAX_VALUES)
  } else {
    String::new()
  };
  let _ = writeln!(log, "{label}");
  let _ = writeln!(log, "  shape: {:?}", shape);
  let _ = writeln!(log, "  len: {}", values.len());
  let _ = writeln!(log, "  raw_f32_values: [{shown}{suffix}]");
}

fn push_data_array(log: &mut String, label: &str, a: &ArrayD<Data>) {
  let _ = writeln!(log, "{label}");
  let _ = writeln!(log, "  shape: {:?}", a.shape());
  let _ = writeln!(log, "  cell_count: {}", a.len());
  for (i, data) in a.iter().take(MAX_DATA_CELLS).enumerate() {
    let raw = data.raw.iter().map(|x| util::fr_to_int(*x)).collect::<Vec<_>>();
    let _ = writeln!(log, "  cell[{i}]");
    let _ = writeln!(log, "    raw_len: {}", data.raw.len());
    let _ = writeln!(log, "    raw_values_as_signed_int: [{}]", shown_ints(&raw));
    let _ = writeln!(log, "    poly_coeff_count: {}", data.poly.coeffs.len());
    let _ = writeln!(log, "    hiding_r_as_signed_int: {}", util::fr_to_int(data.r));
    let _ = writeln!(log, "    g1_commitment_debug: {:?}", data.g1);
  }
  if a.len() > MAX_DATA_CELLS {
    let _ = writeln!(log, "  ... {} more Data cells", a.len() - MAX_DATA_CELLS);
  }
}

fn push_data_enc_array(log: &mut String, label: &str, a: &ArrayD<DataEnc>) {
  let _ = writeln!(log, "{label}");
  let _ = writeln!(log, "  shape: {:?}", a.shape());
  let _ = writeln!(log, "  cell_count: {}", a.len());
  for (i, enc) in a.iter().take(MAX_DATA_CELLS).enumerate() {
    let _ = writeln!(log, "  cell[{i}]");
    let _ = writeln!(log, "    committed_vector_len: {}", enc.len);
    let _ = writeln!(log, "    g1_affine_commitment_debug: {:?}", enc.g1);
  }
  if a.len() > MAX_DATA_CELLS {
    let _ = writeln!(log, "  ... {} more DataEnc cells", a.len() - MAX_DATA_CELLS);
  }
}

fn push_setup(log: &mut String, label: &str, setup: &Setup) {
  let _ = writeln!(log, "{label}");
  let _ = writeln!(log, "  g1_projective_count: {}", setup.0.len());
  let _ = writeln!(log, "  g2_projective_count: {}", setup.1.len());
  let _ = writeln!(log, "  polynomial_count: {}", setup.2.len());
  if let Some(x) = setup.0.first() {
    let _ = writeln!(log, "  first_g1_projective_debug: {:?}", x);
  }
  if let Some(x) = setup.1.first() {
    let _ = writeln!(log, "  first_g2_projective_debug: {:?}", x);
  }
  if let Some(poly) = setup.2.first() {
    let coeffs = poly.coeffs.iter().map(|x| util::fr_to_int(*x)).collect::<Vec<_>>();
    let _ = writeln!(log, "  first_poly_coeff_count: {}", poly.coeffs.len());
    let _ = writeln!(log, "  first_poly_coeffs_as_signed_int: [{}]", shown_ints(&coeffs));
  }
}

fn push_proof(log: &mut String, label: &str, proof: &Proof) {
  let fr = proof.2.iter().map(|x| util::fr_to_int(*x)).collect::<Vec<_>>();
  let _ = writeln!(log, "{label}");
  let _ = writeln!(log, "  g1_affine_count: {}", proof.0.len());
  let _ = writeln!(log, "  g2_affine_count: {}", proof.1.len());
  let _ = writeln!(log, "  fr_count: {}", proof.2.len());
  if let Some(x) = proof.0.first() {
    let _ = writeln!(log, "  first_g1_affine_debug: {:?}", x);
  }
  if let Some(x) = proof.1.first() {
    let _ = writeln!(log, "  first_g2_affine_debug: {:?}", x);
  }
  let _ = writeln!(log, "  fr_values_as_signed_int: [{}]", shown_ints(&fr));
}

fn push_acc_proof(log: &mut String, label: &str, proof: &AccProof) {
  let fr = proof.2.iter().map(|x| util::fr_to_int(*x)).collect::<Vec<_>>();
  let _ = writeln!(log, "{label}");
  let _ = writeln!(log, "  accumulator_g1_affine_count: {}", proof.0.len());
  let _ = writeln!(log, "  accumulator_g2_affine_count: {}", proof.1.len());
  let _ = writeln!(log, "  accumulator_fr_count: {}", proof.2.len());
  let _ = writeln!(log, "  accumulator_pairing_output_count: {}", proof.3.len());
  if let Some(x) = proof.0.first() {
    let _ = writeln!(log, "  first_acc_g1_affine_debug: {:?}", x);
  }
  if let Some(x) = proof.1.first() {
    let _ = writeln!(log, "  first_acc_g2_affine_debug: {:?}", x);
  }
  let _ = writeln!(log, "  accumulator_fr_values_as_signed_int: [{}]", shown_ints(&fr));
  if let Some(x) = proof.3.first() {
    let _ = writeln!(log, "  first_pairing_output_debug: {:?}", x);
  }
}

fn push_file_preview(log: &mut String, label: &str, path: &str) {
  let _ = writeln!(log, "{label}");
  if !Path::new(path).exists() {
    let _ = writeln!(log, "  path: {path}");
    let _ = writeln!(log, "  status: missing");
    return;
  }

  let bytes = fs::read(path).unwrap();
  let preview = bytes.iter().take(HEX_PREVIEW_BYTES).map(|b| format!("{b:02x}")).collect::<Vec<_>>().join(" ");
  let suffix = if bytes.len() > HEX_PREVIEW_BYTES {
    format!(" ... ({} more bytes)", bytes.len() - HEX_PREVIEW_BYTES)
  } else {
    String::new()
  };
  let _ = writeln!(log, "  path: {path}");
  let _ = writeln!(log, "  size_bytes: {}", bytes.len());
  let _ = writeln!(log, "  hex_preview: {preview}{suffix}");
}

fn read_bincode<T: serde::de::DeserializeOwned>(path: &str) -> Option<T> {
  fs::read(path).ok().and_then(|bytes| bincode::deserialize(&bytes).ok())
}

fn last_mira_trace_run(trace: &str) -> &str {
  const MARKER: &str = "MIRA TRACE RUN START";
  if let Some(marker_pos) = trace.rfind(MARKER) {
    let run_start = trace[..marker_pos]
      .rfind("================================================================================")
      .unwrap_or(marker_pos);
    &trace[run_start..]
  } else {
    trace
  }
}

fn read_ark_vec<T: CanonicalDeserialize>(path: &str) -> Option<T> {
  File::open(path).ok().and_then(|file| T::deserialize_uncompressed_unchecked(file).ok())
}

fn push_onnx_overview(log: &mut String) {
  let onnx_loader = tract_onnx::onnx();
  let graph = onnx_loader.proto_model_for_path(&CONFIG.onnx.model_path).unwrap().graph.unwrap();

  let _ = writeln!(log, "== 2. 原本輸入的 ONNX model 長怎樣 ==");
  let _ = writeln!(log, "model_path: {}", CONFIG.onnx.model_path);
  let _ = writeln!(log, "initializer_count: {}", graph.initializer.len());
  let _ = writeln!(log, "node_count: {}", graph.node.len());

  let _ = writeln!(log, "\nONNX inputs:");
  for input in graph.input.iter() {
    let tract_onnx::pb::type_proto::Value::TensorType(t) = input.r#type.as_ref().unwrap().value.as_ref().unwrap();
    let _ = writeln!(
      log,
      "  - name: {}, elem_type: {:?}, shape: {:?}",
      input.name,
      t.elem_type(),
      util::get_shape_from_onnx_tensor(t)
    );
  }

  let _ = writeln!(log, "\nONNX initializers with actual raw tensor values:");
  for tensor in graph.initializer.iter() {
    let dtype = tract_onnx::pb::tensor_proto::DataType::from_i32(tensor.data_type);
    let dims = tensor.dims.iter().map(|x| *x as usize).collect::<Vec<_>>();
    let _ = writeln!(log, "  - name: {}, data_type: {:?}, dims: {:?}", tensor.name, dtype, tensor.dims);
    let loaded = load_tensor(&*onnx_loader.provider, tensor, None).unwrap();
    match loaded.datum_type() {
      DatumType::F32 => {
        let arr = loaded.into_array::<f32>().unwrap();
        let values = arr.iter().copied().collect::<Vec<_>>();
        push_f32_array(log, &format!("      raw_initializer[{}]", tensor.name), &dims, &values);
      }
      other => {
        let _ = writeln!(log, "      raw dump for datum type {:?} is not implemented in this inspector", other);
      }
    }
  }

  let _ = writeln!(log, "\nONNX compute nodes:");
  for (i, node) in graph.node.iter().enumerate() {
    let name = if node.name.is_empty() { "<unnamed>" } else { &node.name };
    let _ = writeln!(log, "  [{i}] name: {name}, op_type: {}", node.op_type);
    let _ = writeln!(log, "      inputs: {:?}", node.input);
    let _ = writeln!(log, "      outputs: {:?}", node.output);
  }
  let _ = writeln!(log);
}

fn main() {
  let mut log = String::new();
  let (unix_secs, local_time) = util::run_timestamp();
  let _ = writeln!(log, "================================================================================");
  let _ = writeln!(log, "INSPECT FLOW RUN START");
  let _ = writeln!(log, "run_started_at: {local_time}");
  let _ = writeln!(log, "run_started_at_unix_secs: {unix_secs}");
  let _ = writeln!(log, "================================================================================");
  let _ = writeln!(log, "# zk-torch full inspect flow log");
  let _ = writeln!(log, "log_path: {LOG_PATH}");
  let _ = writeln!(log, "config_path: {}", *zk_torch::CONFIG_FILE);
  let _ = writeln!(log);

  let _ = writeln!(log, "== 0. 名詞對照 ==");
  let _ = writeln!(log, "- 原本模型: config.yaml 指到的 ONNX file，以及 sample.json input。");
  let _ = writeln!(log, "- BasicBlock lowering: src/onnx.rs 把 ONNX op 轉成 Graph nodes 與 BasicBlock。");
  let _ = writeln!(
    log,
    "- compile: 本 repo 的實際意思是 ONNX -> ZK-friendly graph/basic blocks + setup/model artifacts，不是 cargo build。"
  );
  let _ = writeln!(
    log,
    "- transpile: repo 沒有獨立 transpile 指令；這裡用來指 tensor/Data 轉成 prover/verifier 使用的 Data/DataEnc/commitment 形式。"
  );
  let _ = writeln!(log, "- prover: witness + setup + encoded inputs/outputs -> per-node proof。");
  let _ = writeln!(
    log,
    "- accumulator: fold feature 下，把相同/可折疊 BasicBlock 的 proof 累積成 acc_proofs/final_proofs。"
  );
  let _ = writeln!(
    log,
    "- verifier: 只吃 encoded model/input/output + proof/acc_proof，重建 Fiat-Shamir challenge 並做 pairing checks。"
  );
  let _ = writeln!(log);

  let _ = writeln!(log, "== 1. Config ==");
  let _ = writeln!(log, "{:#?}", *CONFIG);
  let _ = writeln!(log);

  push_onnx_overview(&mut log);

  let _ = writeln!(log, "== 3. 原始 input JSON ==");
  let input_json = fs::read_to_string(&CONFIG.onnx.input_path).unwrap_or_else(|_| "<missing input file>".to_string());
  let _ = writeln!(log, "input_path: {}", CONFIG.onnx.input_path);
  let _ = writeln!(log, "{input_json}");
  let _ = writeln!(log);

  let _ = writeln!(log, "== 4. 轉成 BasicBlock 後長怎樣 ==");
  let (graph, models) = onnx::load_file(&CONFIG.onnx.model_path);
  let _ = writeln!(log, "basic_block_count: {}", graph.basic_blocks.len());
  let _ = writeln!(log, "graph_node_count: {}", graph.nodes.len());
  let _ = writeln!(log, "graph_outputs: {:?}", graph.outputs);
  let _ = writeln!(log);

  let _ = writeln!(log, "BasicBlocks detailed content:");
  for (i, bb) in graph.basic_blocks.iter().enumerate() {
    let _ = writeln!(log, "  BasicBlock[{i}] {:?}", bb);
    let _ = writeln!(log, "    meaning: low-level proving block reused by one or more graph nodes");
    push_array(&mut log, &format!("    model_tensor_for_basic_block[{i}]"), &models[i].0);
  }
  let _ = writeln!(log);

  let _ = writeln!(log, "Graph nodes after lowering:");
  for (i, node) in graph.nodes.iter().enumerate() {
    let _ = writeln!(log, "  node[{i}] layer_name: {}", graph.layer_names[i]);
    let _ = writeln!(log, "      uses_basic_block_index: {}", node.basic_block);
    let _ = writeln!(log, "      uses_basic_block: {:?}", graph.basic_blocks[node.basic_block]);
    let _ = writeln!(log, "      inputs: {:?}", node.inputs);
    let _ = writeln!(
      log,
      "      input_rule: negative node index means external ONNX input; non-negative means previous graph node output"
    );
    let _ = writeln!(log, "      precomputable.setup: {:?}", graph.precomputable.setup.get(node.basic_block));
    let _ = writeln!(log, "      precomputable.prove_and_verify: {}", graph.precomputable.prove_and_verify[i]);
    let _ = writeln!(log, "      precomputable.encodeOutputs: {}", graph.precomputable.encodeOutputs[i]);
  }
  let _ = writeln!(log);

  let _ = writeln!(log, "== 5. Input tensor 量化後長怎樣 ==");
  let inputs = if Path::new(&CONFIG.onnx.input_path).exists() {
    util::load_inputs_from_json_for_onnx(&CONFIG.onnx.model_path, &CONFIG.onnx.input_path)
  } else {
    util::generate_fake_inputs_for_onnx(&CONFIG.onnx.model_path)
  };
  for (i, input) in inputs.iter().enumerate() {
    push_array(&mut log, &format!("input[{i}] after JSON loading and quantization"), input);
  }
  let _ = writeln!(
    log,
    "note: float inputs are multiplied by 2^scale_factor_log = {} before conversion into Fr.",
    1usize << CONFIG.sf.scale_factor_log
  );
  let _ = writeln!(log);

  let _ = writeln!(log, "== 6. compile 後長怎樣: setup/model artifacts ==");
  let compiled_models: Option<Vec<ArrayD<Data>>> = read_bincode(&CONFIG.prover.model_path);
  let compiled_setups: Option<Vec<Setup>> = read_ark_vec(&CONFIG.prover.setup_path);
  if let Some(compiled_models) = &compiled_models {
    let _ = writeln!(log, "compiled prover model artifact path: {}", CONFIG.prover.model_path);
    let _ = writeln!(log, "compiled model basic_block_count: {}", compiled_models.len());
    for (i, model) in compiled_models.iter().enumerate() {
      let _ = writeln!(log, "compiled_model_for_basic_block[{i}] {:?}", graph.basic_blocks[i]);
      push_data_array(&mut log, "  Data cells after compile", model);
    }
  } else {
    let _ = writeln!(
      log,
      "compiled prover model artifact missing or not decodable: {}",
      CONFIG.prover.model_path
    );
  }
  if let Some(compiled_setups) = &compiled_setups {
    let _ = writeln!(log, "compiled setup artifact path: {}", CONFIG.prover.setup_path);
    for (i, setup) in compiled_setups.iter().enumerate() {
      push_setup(&mut log, &format!("setup_for_basic_block[{i}] {:?}", graph.basic_blocks[i]), setup);
    }
  } else {
    let _ = writeln!(log, "compiled setup artifact missing or not decodable: {}", CONFIG.prover.setup_path);
  }
  let _ = writeln!(log);

  let _ = writeln!(log, "== 7. Witness / 每層實際運作內容 ==");
  let input_refs = inputs.iter().collect::<Vec<_>>();
  let model_refs = models.iter().map(|x| &x.0).collect::<Vec<_>>();
  let mut timing = plonky2::util::timing::TimingTree::default();
  let witness = util::witness_gen(&input_refs, &graph, &model_refs, &mut timing).unwrap();
  for (node_idx, node_outputs) in witness.iter().enumerate() {
    let node = &graph.nodes[node_idx];
    let _ = writeln!(log, "node[{node_idx}] {}", graph.layer_names[node_idx]);
    let _ = writeln!(log, "  operation_basic_block: {:?}", graph.basic_blocks[node.basic_block]);
    for (input_pos, (source_node, output_idx)) in node.inputs.iter().enumerate() {
      if *source_node < 0 {
        let external_idx = *output_idx + (-source_node - 1) as usize;
        push_array(
          &mut log,
          &format!("  input[{input_pos}] from external_input[{external_idx}]"),
          input_refs[external_idx],
        );
      } else {
        push_array(
          &mut log,
          &format!("  input[{input_pos}] from node[{source_node}].output[{output_idx}]"),
          &witness[*source_node as usize][*output_idx],
        );
      }
    }
    for (output_idx, output) in node_outputs.iter().enumerate() {
      push_array(&mut log, &format!("  output[{output_idx}]"), output);
    }
  }
  let _ = writeln!(log);

  let _ = writeln!(log, "== 8. transpile 後長怎樣: DataEnc commitments ==");
  let models_enc: Option<Vec<ArrayD<DataEnc>>> = read_bincode(&CONFIG.prover.enc_model_path);
  let inputs_enc: Option<Vec<ArrayD<DataEnc>>> = read_bincode(&CONFIG.prover.enc_input_path);
  let outputs_enc: Option<Vec<Vec<ArrayD<DataEnc>>>> = read_bincode(&CONFIG.prover.enc_output_path);
  if let Some(models_enc) = &models_enc {
    for (i, enc) in models_enc.iter().enumerate() {
      push_data_enc_array(&mut log, &format!("transpiled_model_commitments[{i}] {:?}", graph.basic_blocks[i]), enc);
    }
  } else {
    let _ = writeln!(log, "modelsEnc missing or not decodable");
  }
  if let Some(inputs_enc) = &inputs_enc {
    for (i, enc) in inputs_enc.iter().enumerate() {
      push_data_enc_array(&mut log, &format!("transpiled_input_commitments[{i}]"), enc);
    }
  } else {
    let _ = writeln!(log, "inputsEnc missing or not decodable");
  }
  if let Some(outputs_enc) = &outputs_enc {
    for (node_idx, enc_outputs) in outputs_enc.iter().enumerate() {
      for (output_idx, enc) in enc_outputs.iter().enumerate() {
        push_data_enc_array(
          &mut log,
          &format!(
            "transpiled_output_commitments[node {node_idx} output {output_idx}] {}",
            graph.layer_names[node_idx]
          ),
          enc,
        );
      }
    }
  } else {
    let _ = writeln!(log, "outputsEnc missing or not decodable");
  }
  let _ = writeln!(log);

  let _ = writeln!(log, "== 9. prover 長怎樣: 每層 proof 實際內容 ==");
  let proofs: Option<Vec<Proof>> = read_ark_vec(&CONFIG.prover.proof_path);
  if let Some(proofs) = &proofs {
    let _ = writeln!(log, "proof_path: {}", CONFIG.prover.proof_path);
    let _ = writeln!(
      log,
      "proof_count_should_match_graph_node_count: {} vs {}",
      proofs.len(),
      graph.nodes.len()
    );
    for (i, proof) in proofs.iter().enumerate() {
      let node = &graph.nodes[i];
      let _ = writeln!(log, "prover_layer[{i}] {}", graph.layer_names[i]);
      let _ = writeln!(log, "  basic_block: {:?}", graph.basic_blocks[node.basic_block]);
      let _ = writeln!(log, "  skipped_by_precomputable_rule: {}", graph.precomputable.prove_and_verify[i]);
      push_proof(&mut log, "  proof_tuple", proof);
    }
  } else {
    let _ = writeln!(log, "proof artifact missing or not decodable: {}", CONFIG.prover.proof_path);
  }
  let _ = writeln!(log);

  let _ = writeln!(log, "== 10. accumulator 長怎樣: 每層 folding/acc proof 實際內容 ==");
  let acc_proofs: Option<Vec<AccProof>> = read_ark_vec(&CONFIG.prover.acc_proof_path);
  if let Some(acc_proofs) = &acc_proofs {
    let _ = writeln!(log, "acc_proof_path: {}", CONFIG.prover.acc_proof_path);
    let _ = writeln!(
      log,
      "acc_proof_count_should_match_graph_node_count: {} vs {}",
      acc_proofs.len(),
      graph.nodes.len()
    );
    for (i, acc) in acc_proofs.iter().enumerate() {
      let node = &graph.nodes[i];
      let _ = writeln!(log, "accumulator_layer[{i}] {}", graph.layer_names[i]);
      let _ = writeln!(log, "  basic_block: {:?}", graph.basic_blocks[node.basic_block]);
      #[cfg(feature = "fold")]
      {
        let foldable_idx = graph.foldable_bb_map.get(&node.basic_block).copied();
        let _ = writeln!(log, "  foldable_basic_block_group_index: {:?}", foldable_idx);
      }
      let _ = writeln!(
        log,
        "  role: accumulates previous proof for the same foldable BasicBlock group with this layer's proof"
      );
      push_acc_proof(&mut log, "  acc_proof_tuple", acc);
    }
  } else {
    let _ = writeln!(log, "acc proof artifact missing or not decodable: {}", CONFIG.prover.acc_proof_path);
  }
  let final_proofs: Option<Vec<AccProof>> = read_ark_vec(&CONFIG.prover.final_proof_path);
  if let Some(final_proofs) = &final_proofs {
    let _ = writeln!(log, "\nfinal folded proof artifact path: {}", CONFIG.prover.final_proof_path);
    for (i, proof) in final_proofs.iter().enumerate() {
      push_acc_proof(&mut log, &format!("final_proof[{i}]"), proof);
    }
  } else {
    let _ = writeln!(log, "final proof artifact missing or not decodable: {}", CONFIG.prover.final_proof_path);
  }
  let _ = writeln!(log);

  let _ = writeln!(log, "== 11. verifier 長怎樣: verifier 實際拿到的內容 ==");
  let _ = writeln!(log, "verifier.enc_model_path: {}", CONFIG.verifier.enc_model_path);
  let _ = writeln!(log, "verifier.enc_input_path: {}", CONFIG.verifier.enc_input_path);
  let _ = writeln!(log, "verifier.enc_output_path: {}", CONFIG.verifier.enc_output_path);
  let _ = writeln!(log, "verifier.proof_path: {}", CONFIG.verifier.proof_path);
  let _ = writeln!(
    log,
    "verifier reconstructs Fiat-Shamir rng from bytes(modelsEnc || inputsEnc || outputsEnc)."
  );
  let _ = writeln!(
    log,
    "For each graph node, verifier uses DataEnc commitments plus proof tuple; with fold enabled it also checks acc_proof tuple."
  );
  if let (Some(models_enc), Some(inputs_enc), Some(outputs_enc), Some(proofs), Some(acc_proofs)) =
    (&models_enc, &inputs_enc, &outputs_enc, &proofs, &acc_proofs)
  {
    let _ = writeln!(log, "verifier model commitment count: {}", models_enc.len());
    let _ = writeln!(log, "verifier input commitment count: {}", inputs_enc.len());
    let _ = writeln!(log, "verifier output commitment node count: {}", outputs_enc.len());
    for (i, node) in graph.nodes.iter().enumerate() {
      let _ = writeln!(log, "verifier_layer[{i}] {}", graph.layer_names[i]);
      let _ = writeln!(log, "  basic_block: {:?}", graph.basic_blocks[node.basic_block]);
      push_data_enc_array(&mut log, "  verifier_model_commitment_for_basic_block", &models_enc[node.basic_block]);
      for (input_pos, (source_node, output_idx)) in node.inputs.iter().enumerate() {
        if *source_node < 0 {
          let external_idx = *output_idx + (-source_node - 1) as usize;
          push_data_enc_array(
            &mut log,
            &format!("  verifier_input_commitment[{input_pos}] external_input[{external_idx}]"),
            &inputs_enc[external_idx],
          );
        } else if let Some(enc) = outputs_enc.get(*source_node as usize).and_then(|xs| xs.get(*output_idx)) {
          push_data_enc_array(
            &mut log,
            &format!("  verifier_input_commitment[{input_pos}] node[{source_node}].output[{output_idx}]"),
            enc,
          );
        }
      }
      for (output_idx, enc) in outputs_enc[i].iter().enumerate() {
        push_data_enc_array(&mut log, &format!("  verifier_output_commitment[{output_idx}]"), enc);
      }
      push_proof(&mut log, "  verifier_reads_proof", &proofs[i]);
      push_acc_proof(&mut log, "  verifier_reads_acc_proof", &acc_proofs[i]);
    }
  }
  let _ = writeln!(log);

  let _ = writeln!(log, "== 12. Mira / folding 設計位置與底層運算 trace ==");
  let _ = writeln!(log, "Mira common trait and holder: src/util/fold.rs");
  let _ = writeln!(log, "Foldable BasicBlock grouping: src/onnx.rs");
  let _ = writeln!(log, "Graph-level prove/verify folding orchestration: src/graph.rs");
  let _ = writeln!(
    log,
    "CQ/CQ2 Mira equations and verifier checks: src/basic_block/cq.rs and src/basic_block/cq2.rs"
  );
  let _ = writeln!(log, "CQLin Mira equations and verifier checks: src/basic_block/cqlin.rs");
  let _ = writeln!(log, "Repeater Mira tree reduction: src/basic_block/repeater.rs");
  let _ = writeln!(log, "Verifier artifact entry point: src/util/verifier.rs");
  let _ = writeln!(log);
  match fs::read_to_string("mira_trace.log") {
    Ok(trace) => {
      let latest_trace = last_mira_trace_run(&trace);
      let _ = writeln!(log, "mira_trace_path: mira_trace.log");
      let _ = writeln!(log, "mira_trace_total_size_chars: {}", trace.len());
      let _ = writeln!(log, "embedded_latest_mira_run_size_chars: {}", latest_trace.len());
      let _ = writeln!(log, "{latest_trace}");
    }
    Err(_) => {
      let _ = writeln!(log, "mira_trace.log missing. Run zk_torch with ZKTORCH_MIRA_TRACE=mira_trace.log first.");
    }
  }
  let _ = writeln!(log);

  let _ = writeln!(log, "== 13. Raw artifact file previews ==");
  push_file_preview(
    &mut log,
    "prover.model_path: encoded model Data used by prover",
    &CONFIG.prover.model_path,
  );
  push_file_preview(&mut log, "prover.setup_path: setup polynomials/curve points", &CONFIG.prover.setup_path);
  push_file_preview(
    &mut log,
    "prover.enc_model_path: verifier-facing model commitments",
    &CONFIG.prover.enc_model_path,
  );
  push_file_preview(
    &mut log,
    "prover.enc_input_path: verifier-facing input commitments",
    &CONFIG.prover.enc_input_path,
  );
  push_file_preview(
    &mut log,
    "prover.enc_output_path: verifier-facing output commitments",
    &CONFIG.prover.enc_output_path,
  );
  push_file_preview(
    &mut log,
    "prover.proof_path: per-node proofs before accumulation",
    &CONFIG.prover.proof_path,
  );
  push_file_preview(&mut log, "prover.acc_proof_path: accumulation proofs", &CONFIG.prover.acc_proof_path);
  push_file_preview(&mut log, "prover.final_proof_path: final folded proof", &CONFIG.prover.final_proof_path);
  let _ = writeln!(log);

  let mut file = OpenOptions::new().create(true).append(true).open(LOG_PATH).unwrap();
  file.write_all(log.as_bytes()).unwrap();
  println!("Appended {LOG_PATH}");
}
