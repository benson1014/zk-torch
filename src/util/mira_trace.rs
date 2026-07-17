use ark_bn254::Fr;
use ark_ff::PrimeField;
use ark_std::Zero;
use std::fmt::Debug;
use std::fs::OpenOptions;
use std::io::Write;
use std::sync::Once;
use std::time::{SystemTime, UNIX_EPOCH};

static TRACE_RUN_HEADER: Once = Once::new();

fn trace_path() -> Option<String> {
  std::env::var("ZKTORCH_MIRA_TRACE").ok().filter(|x| !x.is_empty())
}

pub fn mira_trace_enabled() -> bool {
  trace_path().is_some()
}

fn civil_from_days(days: i64) -> (i32, u32, u32) {
  let z = days + 719_468;
  let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
  let doe = z - era * 146_097;
  let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
  let y = yoe + era * 400;
  let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
  let mp = (5 * doy + 2) / 153;
  let d = doy - (153 * mp + 2) / 5 + 1;
  let m = mp + if mp < 10 { 3 } else { -9 };
  let y = y + if m <= 2 { 1 } else { 0 };
  (y as i32, m as u32, d as u32)
}

pub fn run_timestamp() -> (u64, String) {
  let unix_secs = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_secs();
  let taipei_secs = unix_secs as i64 + 8 * 60 * 60;
  let days = taipei_secs.div_euclid(86_400);
  let secs_of_day = taipei_secs.rem_euclid(86_400);
  let (year, month, day) = civil_from_days(days);
  let hour = secs_of_day / 3_600;
  let minute = secs_of_day % 3_600 / 60;
  let second = secs_of_day % 60;
  (
    unix_secs,
    format!("{year:04}-{month:02}-{day:02} {hour:02}:{minute:02}:{second:02} +08:00 Asia/Taipei"),
  )
}

fn write_run_header(path: &str) {
  let (unix_secs, local_time) = run_timestamp();
  let mut file = OpenOptions::new().create(true).append(true).open(path).unwrap();
  writeln!(file).unwrap();
  writeln!(file, "================================================================================").unwrap();
  writeln!(file, "MIRA TRACE RUN START").unwrap();
  writeln!(file, "run_started_at: {local_time}").unwrap();
  writeln!(file, "run_started_at_unix_secs: {unix_secs}").unwrap();
  writeln!(file, "================================================================================").unwrap();
}

pub fn mira_trace_line(line: impl AsRef<str>) {
  if let Some(path) = trace_path() {
    TRACE_RUN_HEADER.call_once(|| write_run_header(&path));
    let mut file = OpenOptions::new().create(true).append(true).open(path).unwrap();
    writeln!(file, "{}", line.as_ref()).unwrap();
  }
}

pub fn mira_trace_section(title: impl AsRef<str>) {
  if mira_trace_enabled() {
    mira_trace_line("");
    mira_trace_line(format!("== {} ==", title.as_ref()));
  }
}

pub fn fr_to_signed_string(x: Fr) -> String {
  let a: i128 = 1;
  if x < Fr::from(a << 127) {
    (x.into_bigint().0[0] as i128).to_string()
  } else {
    (-((-x).into_bigint().0[0] as i128)).to_string()
  }
}

pub fn trace_fr(label: impl AsRef<str>, x: Fr) {
  mira_trace_line(format!("{} = {}", label.as_ref(), fr_to_signed_string(x)));
}

pub fn trace_debug<T: Debug>(label: impl AsRef<str>, x: &T) {
  mira_trace_line(format!("{} = {:?}", label.as_ref(), x));
}

pub fn trace_vec_debug<T: Debug>(label: impl AsRef<str>, xs: &[T]) {
  mira_trace_line(format!("{} len = {}", label.as_ref(), xs.len()));
  for (i, x) in xs.iter().enumerate() {
    mira_trace_line(format!("{}[{i}] = {:?}", label.as_ref(), x));
  }
}

pub fn trace_vec_fr(label: impl AsRef<str>, xs: &[Fr]) {
  mira_trace_line(format!("{} len = {}", label.as_ref(), xs.len()));
  for (i, x) in xs.iter().enumerate() {
    mira_trace_line(format!("{}[{i}] = {}", label.as_ref(), fr_to_signed_string(*x)));
  }
}

pub fn trace_acc_proof_proj(label: impl AsRef<str>, proof: &crate::basic_block::AccProofProj) {
  let label = label.as_ref();
  mira_trace_line(format!("{label}.g1_terms len = {}", proof.0.len()));
  trace_vec_debug(format!("{label}.g1_terms"), &proof.0);
  mira_trace_line(format!("{label}.g2_terms len = {}", proof.1.len()));
  trace_vec_debug(format!("{label}.g2_terms"), &proof.1);
  mira_trace_line(format!("{label}.fr_terms len = {}", proof.2.len()));
  trace_vec_fr(format!("{label}.fr_terms"), &proof.2);
  mira_trace_line(format!("{label}.gt_terms len = {}", proof.3.len()));
  trace_vec_debug(format!("{label}.gt_terms"), &proof.3);
}

pub fn trace_holder_summary<P: Debug + Copy, Q: Debug + Copy>(label: impl AsRef<str>, acc: &crate::util::AccHolder<P, Q>) {
  let label = label.as_ref();
  mira_trace_line(format!("{label}.acc_g1 len = {}", acc.acc_g1.len()));
  mira_trace_line(format!("{label}.acc_g2 len = {}", acc.acc_g2.len()));
  mira_trace_line(format!("{label}.acc_fr len = {}", acc.acc_fr.len()));
  mira_trace_line(format!("{label}.errs len = {}", acc.errs.len()));
  mira_trace_line(format!("{label}.acc_errs len = {}", acc.acc_errs.len()));
  trace_fr(format!("{label}.mu"), acc.mu);
  trace_vec_debug(format!("{label}.acc_g1"), &acc.acc_g1);
  trace_vec_debug(format!("{label}.acc_g2"), &acc.acc_g2);
  trace_vec_fr(format!("{label}.acc_fr"), &acc.acc_fr);
}
