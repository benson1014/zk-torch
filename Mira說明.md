# Mira 目的
檢查 ZKTorch 裡的 Mira accumulation 是怎麼把 CQ2、ReLU、ChangeSF、Add、CQLin 這些 BasicBlock proof 一層一層折疊起來，並確認 verifier 能不能重建同樣的 folding 關係。

# 怎麼 flod
如果這個 block 是 RepeaterBasicBlock，而且它包住的 inner block 是 accumulable basic block，那它會先在 Repeater 裡面做一層局部 accumulation。  
例如：
```
RepeaterBasicBlock
  inner_basic_block = CQ2BasicBlock
  repeater_N = 4
```
概念上就是：
```
CQ2 proof 0
CQ2 proof 1
CQ2 proof 2
CQ2 proof 3
    ↓
Repeater 內部先 fold 成一個 accumulator
```
如果 repeater_N = 1，就只有：
```
CQ2 proof 0
```
但 code 還是走同一套 tree reduction 流程，所以它會補 dummy，變成：
```
CQ2 proof 0 + dummy
    ↓
fold 成 parent accumulator
```

# Mira 相關設計位置
- src/util/fold.rs：Mira/accumulator 的共用抽象，包含 `AccHolder`、`AccProofLayout`、`mira_prove`、`mira_verify`
- src/onnx.rs：決定哪些 BasicBlock 可以 fold，建立 `foldable_bb_map`
- src/graph.rs：Graph prove/verify 時實際串起 accumulator、`acc_prove`、`acc_verify`、`acc_decide`
- src/basic_block/cq.rs：CQ/CQ2 共用的 Mira 方程式，包含 `CQLayoutHelper::mira_prove` / `mira_verify`
- src/basic_block/cq2.rs：CQ2BasicBlock 接到 `CQLayoutHelper`
- src/basic_block/cqlin.rs：`CQLinBasicBlock` 自己的 Mira folding/error term 實作
- src/basic_block/repeater.rs：Repeater 的 tree reduction，實際一層一層呼叫 `bb.mira_prove` / `bb.mira_verify`
- src/util/verifier.rs：verifier 端讀 proof / acc proof / encoded artifacts 後驗證

我也新增了 src/util/mira_trace.rs，用 `ZKTORCH_MIRA_TRACE=mira_trace.log` 開關 trace。現在 log 裡會看到每次 Mira 的：
- `acc_1_previous`
- `acc_2_current_proof_or_child`
- `acc_gamma`
- `acc_gamma_sq`
- `new_acc = acc_1 + gamma * acc_2`
- G1/G2/Fr/GT term 實際值
- cross error terms
- `acc_errs = acc_1.errs + gamma * cross_errs + gamma^2 * acc_2.errs`
- Repeater 每一層 tree 的 leaf、parent、pair count、verify result

