#[cfg(feature = "fold")]
fn main() {
  use plonky2::util::timing::TimingTree;
  use zk_torch::{onnx, ptau, util, CONFIG};

  env_logger::init();
  let mut timing = TimingTree::default();
  let srs = ptau::load_file(&CONFIG.ptau.ptau_path, CONFIG.ptau.pow_len_log, CONFIG.ptau.loaded_pow_len_log);
  let (graph, _) = onnx::load_file(&CONFIG.onnx.model_path);
  util::verify_saved_artifacts_only(&srs, &graph, &mut timing);
  timing.print();
}

#[cfg(not(feature = "fold"))]
fn main() {
  panic!("verify_saved_pairings requires --features fold");
}
