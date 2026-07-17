# zkTorch 乘法 Mira accumulation：0709 meeting 前版本

本文目的：

> 用目前 `zk-torch` 程式碼來說明 `MulBasicBlock` 的 proof 如何被轉成 Mira-style accumulator，如何 fold，最後 verifier 驗什麼。

主要參考：

- `zk-torch/src/basic_block/mul.rs`
- `zk-torch/src/basic_block/repeater.rs`
- `zk-torch/src/graph.rs`
- `zk-torch/src/util/fold.rs`
- `ZKTorch: Compiling ML Inference to Zero-Knowledge Proofs via Parallel Proof Accumulation`
- `zkml-folding-scheme_Mira-v2/zktorch-add理論.md`

本文只討論：

```text
MulBasicBlock
```

不討論：

```text
MulScalarBasicBlock
MulConstBasicBlock
MatMulBasicBlock
CQLinBasicBlock
```

雖然它們也有 accumulator layout，但 relation 和 proof material 不同。

---

## 0. 一句話版本

zkTorch 中的乘法 block 先證明：

```text
a_i b_i = c_i
```

把三個向量插值成多項式後，變成：

```text
f(X)g(X)-h(X)=t(X)(X^N-1)
```

`MulBasicBlock::prove()` 會產生 quotient commitment `Tx`、輸入輸出 commitments `Inp0, Inp1, Out`、一個 G2 commitment `Inp1_2`，以及 hiding correction `C`。

Mira accumulation 做的事不是重新證明乘法，而是把很多份這種乘法 proof 轉成 accumulator instance，然後用 Fiat-Shamir challenge 做 random linear combination：

```text
acc_new = acc_1 + gamma acc_2
```

因為乘法 verifier equation 裡有 pairing bilinear term：

```text
e(Inp0, Inp1_2)
```

fold 後會出現 cross terms。zkTorch 把這些 cross terms 放進：

```text
errs
acc_errs
```

最後 `acc_decide()` 檢查 folded root accumulator 的 relaxed pairing equations。

---

## 1. ZKTorch paper 的抽象說法

paper 的重點可以濃縮成三句：

1. 每個 basic block 先有自己的 NARK proof。
2. Mira 把 proof 視為 accumulator 的特殊情況。
3. ZKTorch 把原本 sequential accumulation 推廣成兩個 accumulator 之間也能 fold，所以可以做 tree reduction / parallel accumulation。

paper 的 accumulation scheme 可理解成三個演算法：

```text
P_acc:  prover folding transition
V_acc:  verifier checks folding transition
D:      final decider checks root accumulator
```

對 zkTorch 程式碼來說，對應大致是：

| paper | zkTorch code |
|---|---|
| `P_acc` | `acc_prove()` + `mira_prove()` |
| `V_acc` | `acc_verify()` + `mira_verify()` |
| `D` | `acc_decide()` |
| accumulator object | `AccHolder` |
| proof as accumulator special case | `prover_proof_to_acc()` / `verifier_proof_to_acc()` |

在 `MulBasicBlock` 中，這些方法都實作在：

```text
zk-torch/src/basic_block/mul.rs
```

---

## 2. zkTorch 的乘法 block 到底在算什麼

`MulBasicBlock` 的 runtime tensor relation 在 `run()` 中：

```rust
assert!(inputs.len() == 2 && inputs[0].ndim() == 1 && inputs[0].shape() == inputs[1].shape());
azip!((r in &mut r, &x in inputs[0], &y in inputs[1]) *r = x * y);
```

也就是：

```text
input0 = [a_0, a_1, ..., a_{N-1}]
input1 = [b_0, b_1, ..., b_{N-1}]
output = [c_0, c_1, ..., c_{N-1}]
```

要求：

```text
a_i b_i = c_i, for every i
```

注意，這裡是逐點乘法，不是矩陣乘法，也不是 inner product。

---

## 3. 從 evaluation values 到 polynomial

zkTorch 的 `Data` 物件同時保存：

| 欄位 | 型別 | 意義 |
|---|---|---|
| `raw` | `Vec<Fr>` | tensor slice 的 evaluation values |
| `poly` | `DensePolynomial<Fr>` | 對 `raw` 做 IFFT 得到的 coefficient form polynomial |
| `g1` | `G1Projective` | non-hiding commitment 部分 |
| `r` | `Fr` | hiding randomness |

對乘法 block，三個 input/output data 對應：

```text
inp0.raw -> a_i
inp1.raw -> b_i
out.raw  -> c_i
```

插值後：

```text
inp0.poly = f(X)
inp1.poly = g(X)
out.poly  = h(X)
```

且在 domain `H={1, omega, ..., omega^{N-1}}` 上：

```text
f(omega^i)=a_i
g(omega^i)=b_i
h(omega^i)=c_i
```

如果 tensor relation 成立：

```text
a_i b_i = c_i
```

那麼：

```text
f(omega^i)g(omega^i)-h(omega^i)=0
```

對所有 domain points 成立。

因此：

```text
f(X)g(X)-h(X)
```

會被 domain 的 vanishing polynomial 整除：

```text
Z_H(X)=X^N-1
```

所以存在 quotient polynomial：

```text
t(X) = (f(X)g(X)-h(X)) / (X^N-1)
```

也就是：

```text
f(X)g(X)-h(X)=t(X)(X^N-1)
```

程式碼在 `MulBasicBlock::prove()`：

```rust
let t = inp0.poly
  .mul(&inp1.poly)
  .sub(&out.poly)
  .divide_by_vanishing_poly(domain)
  .unwrap()
  .0;
```

這裡的 `t` 是真正的 quotient polynomial，不是 curve point。

---

## 4. 每個符號到底是什麼型別

這一節很重要，因為 pairing equation 裡看起來像在放多項式，但實際上全部是 group elements。

| 符號 | Rust 物件 | 型別 | 內容 |
|---|---|---|---|
| `f(X)` | `inp0.poly` | `DensePolynomial<Fr>` | 第一個輸入多項式 |
| `g(X)` | `inp1.poly` | `DensePolynomial<Fr>` | 第二個輸入多項式 |
| `h(X)` | `out.poly` | `DensePolynomial<Fr>` | output 多項式 |
| `t(X)` | `t` | `DensePolynomial<Fr>` | quotient polynomial |
| `Inp0` | proof/acc G1 term | `G1Projective/G1Affine` | hiding commitment of `f` |
| `Inp1` | proof/acc G1 term | `G1Projective/G1Affine` | hiding commitment of `g` |
| `Out` | proof/acc G1 term | `G1Projective/G1Affine` | hiding commitment of `h` |
| `Tx` | proof/acc G1 term | `G1Projective/G1Affine` | hiding commitment of `t` |
| `Inp1_2` | proof/acc G2 term | `G2Projective/G2Affine` | hiding commitment of `g` in G2 |
| `C` | proof/acc G1 term | `G1Projective/G1Affine` | hiding correction |
| `PartC` | prover-only G1 term | `G1Projective` | part of `C` before folded randomness reconstruction |
| `Inp0_r` | prover-only scalar | `Fr` | hiding randomness of `Inp0` |
| `Inp1_r` | prover-only scalar | `Fr` | hiding randomness of `Inp1` |

所以：

```text
f(X), g(X), h(X), t(X)
```

是多項式。

```text
Inp0, Inp1, Out, Tx, C
```

是 G1 curve points。

```text
Inp1_2
```

是 G2 curve point。

---

## 5. KZG commitment 與 hiding correction

zkTorch 使用 KZG-style SRS：

```text
G1: [1]_1, [tau]_1, [tau^2]_1, ...
G2: [1]_2, [tau]_2, [tau^2]_2, ...
Y:  hiding generator
```

若忽略 hiding：

```text
Commit_G1(f) = [f(tau)]_1
Commit_G1(g) = [g(tau)]_1
Commit_G1(h) = [h(tau)]_1
Commit_G1(t) = [t(tau)]_1
Commit_G2(g) = [g(tau)]_2
```

但 zkTorch 的 `DataEnc::new()` 會使用 hiding randomness：

```text
Commit_hiding(f) = [f(tau)]_1 + r_f Y_1
```

所以乘法 pairing relation 不能只寫 non-hiding 的版本，還需要 correction term `C`。

程式碼：

```rust
let gx2 = msm(&srs.X2A, &inp1.poly.coeffs) + srs.Y2P * inp1.r;
let tx = msm(&srs.X1A, &t.coeffs) + srs.Y1P * r;
let part_C = -(srs.X1P[0] * out.r) - ((srs.X1P[N] - srs.X1P[0]) * r);
let C = (inp0.g1 * inp1.r)
  + (inp1.g1 * inp0.r)
  + (srs.Y1P * (inp0.r * inp1.r))
  + part_C;
```

對應：

```text
Inp1_2 = [g(tau)]_2 + r_g Y_2
Tx     = [t(tau)]_1 + r_t Y_1
C      = hiding correction
```

`C` 的功能是讓使用 hiding commitments 後，pairing equation 仍然成立。

---

## 6. Strict Mul proof 長什麼樣

`MulBasicBlock` 的 accumulator layout 定義在：

```rust
define_acc_terms!(MulG1Terms, [Tx, C, Inp0, Inp1, Out], [PartC, Inp0NoBlind, Inp1NoBlind]);
define_acc_terms!(MulG2Terms, [Inp1_2], []);
define_acc_terms!(MulFrTerms, [], [Inp0_r, Inp1_r]);
define_acc_err_terms!(MulErrG1Terms, [Err_G, Err_Tx, Err_C]);
define_acc_err_terms!(MulErrGtTerms, [Err_0_1]);
```

因此在 fold feature 開啟時，`prove()` 回傳：

```text
proof.0 = G1 terms
proof.1 = G2 terms
proof.2 = Fr terms
```

具體是：

| Rust tuple | index | 名稱 | 型別 | verifier-facing |
|---|---:|---|---|---|
| `proof.0` | 0 | `Tx` | G1 | yes |
| `proof.0` | 1 | `C` | G1 | yes |
| `proof.0` | 2 | `Inp0` | G1 | yes |
| `proof.0` | 3 | `Inp1` | G1 | yes |
| `proof.0` | 4 | `Out` | G1 | yes |
| `proof.0` | 5 | `PartC` | G1 | prover-only |
| `proof.0` | 6 | `Inp0NoBlind` | G1 | prover-only |
| `proof.0` | 7 | `Inp1NoBlind` | G1 | prover-only |
| `proof.1` | 0 | `Inp1_2` | G2 | yes |
| `proof.2` | 0 | `Inp0_r` | Fr | prover-only |
| `proof.2` | 1 | `Inp1_r` | Fr | prover-only |

所以完整 prover-side proof 可以寫成：

```text
pi_full =
(
  Tx,
  C,
  Inp0,
  Inp1,
  Out,
  PartC,
  Inp0NoBlind,
  Inp1NoBlind,
  Inp1_2,
  Inp0_r,
  Inp1_r
)
```

但 verifier-facing cleaned proof 是：

```text
pi_visible =
(
  G1 = [Tx, C, Inp0, Inp1, Out],
  G2 = [Inp1_2],
  Fr = []
)
```

`acc_clean()` 會把 prover-only auxiliary material 移除。

---

## 7. Strict verifier 原本要驗什麼

在沒有 `fold` feature 的 normal verify 中，`MulBasicBlock::verify()` 回傳兩條 pairing checks。

第一條驗：

```text
f(X)g(X)-h(X)=t(X)(X^N-1)
```

在 commitment/pairing form 下：

```text
e(Inp0, Inp1_2)
- e(Out, [1]_2)
- e(Tx, [tau^N-1]_2)
- e(C, Y_2)
= 0
```

程式碼形狀：

```rust
checks.push(vec![
  (inputs[0].first().unwrap().g1, proof.1[0]),
  (-outputs[0].first().unwrap().g1, srs.X2A[0]),
  (-proof.0[0], (srs.X2A[N] - srs.X2A[0]).into()),
  (-proof.0[1], srs.Y2A),
]);
```

第二條驗 `Inp1` 和 `Inp1_2` 是同一個 polynomial 的 G1/G2 encoding：

```text
e(Inp1, [1]_2)-e([1]_1, Inp1_2)=0
```

程式碼：

```rust
checks.push(vec![
  (inputs[1].first().unwrap().g1, srs.X2A[0]),
  (srs.X1A[0], -proof.1[0])
]);
```

注意：

> 這不是 random point opening transcript。zkTorch 的 Mul verifier 是直接用 pairing equation 檢查 quotient identity 與 G1/G2 consistency。

---

## 8. 開啟 fold feature 後，strict proof 如何變成 accumulator leaf

`prover_proof_to_acc()` 把 normal proof 轉成 `AccHolder`：

```rust
AccHolder {
  acc_g1: proof.0.clone(),
  acc_g2: proof.1.clone(),
  acc_fr: proof.2.clone(),
  mu: Fr::one(),
  errs: zero,
  acc_errs: zero,
}
```

這代表：

```text
strict proof = accumulator special case
```

在數學上可以理解成：

```text
mu = 1
E = 0
```

也就是尚未 relaxed 的原始 proof。

如果目前沒有 previous accumulator：

```rust
if acc_proof is empty {
  return holder_to_acc_proof(proof);
}
```

所以第一份 Mul proof 只是被包裝成 accumulator leaf，還沒有真的和別人 fold。

---

## 9. Accumulator instance 裡放什麼

對 `MulBasicBlock`，prover-side accumulator 可以寫成：

```text
acc =
(
  acc_g1,
  acc_g2,
  acc_fr,
  mu,
  errs,
  acc_errs
)
```

其中：

```text
acc_g1 = [
  Tx_acc,
  C_acc,
  Inp0_acc,
  Inp1_acc,
  Out_acc,
  PartC_acc,
  Inp0NoBlind_acc,
  Inp1NoBlind_acc
]

acc_g2 = [
  Inp1_2_acc
]

acc_fr = [
  Inp0_r_acc,
  Inp1_r_acc
]
```

verifier-facing accumulator 經過 `acc_clean()` 後會變成：

```text
acc_g1 = [
  Tx_acc,
  C_acc,
  Inp0_acc,
  Inp1_acc,
  Out_acc
]

acc_g2 = [
  Inp1_2_acc
]

acc_fr = []
```

也就是 verifier 不會看到：

```text
PartC_acc
Inp0NoBlind_acc
Inp1NoBlind_acc
Inp0_r_acc
Inp1_r_acc
```

這些只是在 prover folding 時重建 hiding correction 用的 auxiliary state。

---

## 10. 兩個 Mul accumulators 如何 fold

假設有兩個 accumulator：

```text
acc_1
acc_2
```

`mira_prove()` 先計算 error terms，再把 transcript serialize 進 Fiat-Shamir，得到 challenge：

```text
gamma
```

然後對每個欄位做：

```text
new_acc = acc_1 + gamma acc_2
```

在 code 中方向是：

```rust
new_acc_holder.acc_g1 =
  acc_2.acc_g1.iter().zip(acc_1.acc_g1.iter())
    .map(|(x, y)| *x * acc_gamma + y)
    .collect();

new_acc_holder.acc_g2 =
  vec![acc2_g2.Inp1_2 * acc_gamma + acc1_g2.Inp1_2];

new_acc_holder.acc_fr =
  acc_2.acc_fr.iter().zip(acc_1.acc_fr.iter())
    .map(|(x, y)| *x * acc_gamma + y)
    .collect();

new_acc_holder.mu =
  acc_1.mu + acc_gamma * acc_2.mu;
```

所以寫成數學式：

```text
Tx'     = Tx_1     + gamma Tx_2
C'      = C_1      + gamma C_2
Inp0'   = Inp0_1   + gamma Inp0_2
Inp1'   = Inp1_1   + gamma Inp1_2
Out'    = Out_1    + gamma Out_2
Inp1_2' = Inp1_2,1 + gamma Inp1_2,2
mu'     = mu_1     + gamma mu_2
```

這裡容易混淆：

```text
Inp1_2
```

是欄位名稱，意思是 `Inp1` 的 G2 commitment，不是第二個 accumulator。

---

## 11. 為什麼乘法 folding 會產生 cross error

Mul 的第一條 verifier equation 裡有：

```text
e(Inp0, Inp1_2)
```

pairing 是 bilinear。

fold 後：

```text
Inp0'   = Inp0_1 + gamma Inp0_2
Inp1_2' = G_1    + gamma G_2
```

其中：

```text
G_1 = Inp1_2,1
G_2 = Inp1_2,2
```

展開：

```text
e(Inp0', Inp1_2')
= e(Inp0_1 + gamma Inp0_2, G_1 + gamma G_2)
```

會得到：

```text
e(Inp0_1, G_1)
+ gamma e(Inp0_2, G_1)
+ gamma e(Inp0_1, G_2)
+ gamma^2 e(Inp0_2, G_2)
```

第一項是 `acc_1` 自己的項，最後一項是 `acc_2` 自己的項。

中間兩項：

```text
gamma e(Inp0_2, G_1)
gamma e(Inp0_1, G_2)
```

就是 cross terms。

zkTorch 在 `mira_prove()` 中把 cross pairing 放進：

```rust
Err_0_1 = multi_pairing(
  vec![acc2_g1.Inp0, acc1_g1.Inp0],
  vec![acc1_g2.Inp1_2, acc2_g2.Inp1_2],
)
```

也就是：

```text
Err_0_1 =
e(Inp0_2, Inp1_2,1)
+ e(Inp0_1, Inp1_2,2)
```

此外，因為第一條 pairing equation 還有：

```text
- e(Out, [1]_2)
- e(Tx, [tau^N-1]_2)
- e(C, Y_2)
```

所以還需要 G1 error terms：

```text
Err_G
Err_Tx
Err_C
```

這些在 `MulErrG1Terms` 裡。

---

## 12. `errs` 和 `acc_errs` 的差別

`errs` 是這一次 fold transition 新產生的 cross error。

`acc_errs` 是截至目前 root accumulator 已經累積的 relaxed error。

`mira_prove()` 裡的更新形狀是：

```rust
acc_err_new =
  acc_err_1
  + gamma * err_cross
  + gamma^2 * acc_err_2
```

程式碼對 G1 error 和 GT error 都做同樣結構：

```rust
g_term_g1 =
  acc_1.acc_errs[g] + err[g] * gamma + acc_2.acc_errs[g] * gamma^2;

term_gt =
  acc_1.acc_errs[gt] + err[gt] * gamma + acc_2.acc_errs[gt] * gamma^2;
```

所以：

```text
errs
```

回答的是：

> 這次兩個 children fold 在一起，新冒出的 cross terms 是什麼？

而：

```text
acc_errs
```

回答的是：

> 從 leaves fold 到目前 accumulator root，總共累積了多少 relaxed error？

這就是你前面問「E 在哪裡」時，最具體的答案：

```text
E 在 AccHolder.acc_errs 裡。
```

單次 transition 的 cross error 在：

```text
AccHolder.errs
```

---

## 13. `V_acc` 實際驗什麼

`MulBasicBlock::acc_verify()` 做兩層事情。

第一層：statement binding。

它檢查目前 graph node 的 input/output commitments 是否等於 proof 裡的欄位：

```rust
result &= inp0 == proof_g1.Inp0 && inp1 == proof_g1.Inp1;
result &= out == proof_g1.Out;
```

這保證：

```text
這個 proof/accumulator leaf 確實綁到 graph 裡該 node 的 input/output。
```

第二層：folding transition。

如果不是第一個 accumulator，就呼叫：

```rust
self.mira_verify(prev_acc_holder, proof, acc_holder, rng)
```

`mira_verify()` 會：

1. 用同樣的 transcript 重建 `gamma`。
2. 檢查 `new_acc = acc_1 + gamma acc_2`。
3. 檢查 `mu` 更新。
4. 檢查 `acc_errs` 更新。

重點：

> `V_acc` 不在每一步重新驗 final pairing equation。

它只驗：

```text
parent accumulator 是不是由 children 按照 Mira folding rule 正確產生。
```

final pairing equation 留給 `D = acc_decide()`。

---

## 14. `acc_clean()` 做什麼

prover 在 folding 過程中需要 private auxiliary state：

```text
PartC
Inp0NoBlind
Inp1NoBlind
Inp0_r
Inp1_r
```

但 verifier 不應該看到這些 randomness。

所以 `acc_clean()` 會：

1. 用 auxiliary state 重建 folded `C`。
2. 把 `acc_g1` 截斷到 public terms。
3. 把 `acc_fr` 清空。
4. 把 proof 也截斷成 verifier-facing proof。

程式碼：

```rust
acc_g1.C =
  acc_g1.PartC.unwrap() * acc_holder.mu
  + acc_g1.Inp0NoBlind.unwrap() * acc_fr.Inp1_r.unwrap()
  + acc_g1.Inp1NoBlind.unwrap() * acc_fr.Inp0_r.unwrap()
  + srs.Y1P * acc_fr.Inp0_r.unwrap() * acc_fr.Inp1_r.unwrap();

acc_holder.acc_g1 =
  acc_g1.to_vec()[..MulG1Terms::<G1Projective>::PUBLIC_COUNT].to_vec();

acc_holder.acc_fr = vec![];
```

因此 verifier 最後看到：

```text
G1 = [Tx, C, Inp0, Inp1, Out]
G2 = [Inp1_2]
Fr = []
```

---

## 15. Final decider `D` 驗什麼

`MulBasicBlock::acc_decide()` 取出 final accumulator：

```text
acc_tx
acc_C
acc_inp0
acc_inp1
acc_out
acc_inp1_2
acc_mu
acc_errs
```

然後回傳兩條 relaxed pairing checks。

第一條是 folded quotient/multiplication relation：

```text
e(acc_inp0, acc_inp1_2)
- e(acc_out * acc_mu, [1]_2)
- e(acc_tx * acc_mu, [tau^N - 1]_2)
- e(acc_C, Y_2)
+ e(Err_G, [1]_2)
+ e(Err_Tx, [tau^N - 1]_2)
+ e(Err_C, Y_2)
= Err_0_1
```

用程式碼的回傳形式：

```rust
vec![(acc_1, err_1.3[0]), (acc_2, zero)]
```

意思是：

```text
multi_pairing(acc_1) == Err_0_1
multi_pairing(acc_2) == 0
```

第二條是 G1/G2 consistency：

```text
e(acc_inp1, [1]_2)
- e([1]_1, acc_inp1_2)
= 0
```

這條確保 final accumulator 裡的 `acc_inp1` 和 `acc_inp1_2` 仍然代表同一個 folded polynomial commitment。

---

## 16. Graph-level 流程

zkTorch 的 graph-level prove 在 `graph.rs`。

對每個 node：

1. 呼叫 basic block 的 `prove()`。
2. 找同類 basic block 的 previous accumulator。
3. 呼叫 `acc_prove()`。
4. 呼叫 `acc_clean()`。
5. 把 cleaned proof 和 cleaned accumulator 存給 verifier。

抽象流程：

```text
for node i:
  proof_i = Mul.prove(...)
  acc_i   = Mul.acc_prove(prev_acc, proof_i)
  (proof_i_visible, acc_i_visible) = Mul.acc_clean(proof_i, acc_i)
```

Graph verify 則：

1. 對每個 node 呼叫 `verify()`。
2. 對 foldable block 呼叫 `acc_verify()`。
3. 收集每一種 foldable block 的 final accumulator。
4. 對 final accumulator 呼叫 `acc_decide()`。
5. 把所有 pairing checks 合併成一次 multi-pairing。

程式碼最後會印：

```rust
println!("Is verification successful? {}", pairing_check == err_sum);
```

這裡有一個實作注意：

> 目前這段是 `println!`，不是 `assert!`。所以分析 proof soundness 時要知道：transition check 會 assert，但 final combined pairing result 在這段 code 中是印出結果。

---

## 17. non-fold mode 和 fold mode 的差別

### non-fold mode

`MulBasicBlock::verify()` 直接回傳兩條 strict pairing checks：

```text
1. multiplication quotient relation
2. G1/G2 consistency relation
```

每個 Mul proof 各自被 verifier 驗。

### fold mode

`MulBasicBlock` 的 strict verify 不再是主要路徑。

流程改成：

```text
proof_i
  -> AccHolder(mu=1, E=0)
  -> acc_prove / mira_prove
  -> acc_verify / mira_verify
  -> acc_decide(root)
```

也就是：

```text
每個 leaf 不各自跑 final pairing。
transition 由 V_acc 驗。
最後 root 由 D 驗 relaxed pairing。
```

這正是 paper 說的：

```text
NARK proof is a special case of accumulator.
```

---

## 18. 一個兩份 Mul proof 的具體例子

假設 graph 裡有兩個相同 shape 的 Mul blocks：

```text
Mul_1: a_i b_i = c_i
Mul_2: d_i e_i = f_i
```

各自建立 strict proof：

```text
pi_1 = (Tx_1, C_1, Inp0_1, Inp1_1, Out_1, Inp1_2_1)
pi_2 = (Tx_2, C_2, Inp0_2, Inp1_2_g1, Out_2, Inp1_2_2)
```

先轉成 accumulator：

```text
acc_1 = pi_1 as accumulator, mu=1, E=0
acc_2 = pi_2 as accumulator, mu=1, E=0
```

Fiat-Shamir 得到：

```text
gamma
```

fold：

```text
acc_root = acc_1 + gamma acc_2
```

因為 pairing 裡有：

```text
e(Inp0, Inp1_2)
```

所以產生：

```text
Err_0_1 =
e(Inp0_2, Inp1_2_1)
+ e(Inp0_1, Inp1_2_2)
```

最後 `acc_decide()` 驗：

```text
folded multiplication pairing equation == accumulated Err_0_1
folded G1/G2 consistency equation == 0
```

---

## 19. 和 Add 的差別

你之前在 `zktorch-add理論.md` 裡主要關心 Add。

目前 zkTorch 的 Add 是：

```text
Commit(a) + Commit(b) = Commit(c)
```

而且目前 checkout 中 `AddBasicBlock` 沒有自己的 Mira accumulator implementation。

Mul 完全不同：

```text
f(X)g(X)-h(X)=t(X)(X^N-1)
```

它是乘法 relation，有 quotient polynomial，有 G2 commitment，有 pairing equation，也有 cross terms。

所以：

```text
Add relation 是 linear。
Mul relation 是 multiplicative / bilinear pairing relation。
```

因此 Mul folding 一定要處理：

```text
Err_G
Err_Tx
Err_C
Err_0_1
```

而 linear Add 若實作 accumulator，理論上不會有同樣的 bilinear cross pairing error。

---

## 20. Soundness 直覺

Mul 的 soundness 來自幾層綁定：

### 20.1 Polynomial quotient binding

若：

```text
f(X)g(X)-h(X)=t(X)(X^N-1)
```

成立，則在 domain 上：

```text
f(omega^i)g(omega^i)=h(omega^i)
```

也就是逐點乘法成立。

### 20.2 KZG commitment binding

Verifier 不知道 `f,g,h,t` 的 coefficients，但看到 commitments：

```text
Inp0
Inp1
Out
Tx
Inp1_2
```

pairing equation 讓 verifier 在 hidden `tau` 上檢查 quotient identity。

### 20.3 G1/G2 consistency

`Inp1` 和 `Inp1_2` 必須代表同一個 `g(X)`，所以需要：

```text
e(Inp1, [1]_2)=e([1]_1, Inp1_2)
```

否則 prover 可能用不同的 G1/G2 polynomial commitment 作弊。

### 20.4 Fiat-Shamir transcript binding

fold challenge `gamma` 由 accumulator messages 和 error terms 派生。

如果 challenge 沒有綁住：

```text
Tx, Inp0, Inp1, Out, Inp1_2, errs
```

prover 可能先挑 accumulator，再調整 cross errors。

目前 code 會 serialize 相關 G1/G2/error terms，再呼叫：

```rust
util::add_randomness(rng, bytes);
let acc_gamma = Fr::rand(rng);
```

### 20.5 Final relaxed relation

只驗 transition 不夠。最後必須驗 root accumulator：

```text
D(acc_root)=accept
```

在 code 中是：

```text
acc_decide()
```

它把 final relaxed pairing equations 交給 graph-level multi-pairing。

---

## 21. 會議版重點整理

如果會議中要用最短方式說明 zkTorch 的 Mul Mira，可說：

```text
zkTorch 的 MulBasicBlock 先把逐點乘法 a_i b_i = c_i
轉成 polynomial quotient relation:

  f(X)g(X)-h(X)=t(X)(X^N-1).

Prover 送出的 strict proof 不是 opening transcript，
而是 pairing-friendly commitments:

  G1 = [Tx, C, Inp0, Inp1, Out]
  G2 = [Inp1_2].

其中 Tx 是 quotient commitment，Inp1_2 是第二個 input polynomial
在 G2 的 commitment，C 是 hiding correction。

開啟 fold 後，這份 proof 先被視為 mu=1, E=0 的 accumulator。
Mira folding 對兩個 accumulators 做 RLC:

  acc_new = acc_1 + gamma acc_2.

因為 Mul verifier equation 有 e(Inp0, Inp1_2)，
RLC 展開後會產生 bilinear cross terms。
zkTorch 把這些 cross terms 記在 errs，
並把一路累積的 relaxed error 記在 acc_errs。

V_acc 只檢查 transition 是否按 Mira rule 正確更新；
最後 D = acc_decide 才檢查 root accumulator 的 relaxed pairing equations。
```

---

## 22. 檔案索引

### `zk-torch/src/basic_block/mul.rs`

重要位置：

- `MulBasicBlock::run()`
- `MulBasicBlock::prove()`
- `MulBasicBlock::acc_prove()`
- `MulBasicBlock::acc_clean()`
- `MulBasicBlock::acc_verify()`
- `MulBasicBlock::acc_decide()`
- `MulBasicBlock::mira_prove()`
- `MulBasicBlock::mira_verify()`
- `MulG1Terms`
- `MulG2Terms`
- `MulFrTerms`
- `MulErrG1Terms`
- `MulErrGtTerms`

### `zk-torch/src/graph.rs`

重要位置：

- `Graph::prove()`
- `Graph::verify()`
- `Graph::fold_proofs()`

### `zk-torch/src/basic_block/repeater.rs`

若 Mul 被包在 `RepeaterBasicBlock` 中，tree reduction 會在這裡發生。

重要位置：

- `RepeaterBasicBlock::acc_prove()`
- `RepeaterBasicBlock::acc_verify()`
- `RepeaterBasicBlock::acc_decide()`

### `zk-torch/src/util/fold.rs`

重要位置：

- `AccHolder`
- `AccProofLayout`
- `holder_to_acc_proof()`
- `acc_proof_to_holder()`

---

## 23. 最後結論

zkTorch 中的乘法 Mira accumulation 可以理解成：

```text
原始乘法 relation:
  a_i b_i = c_i

Polynomial relation:
  f g - h = t Z_H

Strict pairing proof:
  e(Inp0, Inp1_2)
  - e(Out, [1]_2)
  - e(Tx, [tau^N-1]_2)
  - e(C, Y_2)
  = 0

Proof as accumulator:
  mu = 1, E = 0

Fold transition:
  acc_new = acc_1 + gamma acc_2
  E_new = E_1 + gamma E_cross + gamma^2 E_2

Final decider:
  relaxed pairing equation checks root accumulator.
```

乘法之所以需要 Mira 的 error handling，是因為 pairing equation 中有 bilinear term：

```text
e(Inp0, Inp1_2)
```

RLC folding 會產生 cross terms。

這也是 Mul 和 Add 最大的差別：

```text
Add 是 linear commitment relation。
Mul 是 bilinear pairing relation。
```

因此 zkTorch 的 Mul accumulator 必須保存 commitment 欄位、G2 commitment、hiding correction、cross error 和 accumulated error，最後由 `acc_decide()` 做 root-level relaxed pairing verification。
