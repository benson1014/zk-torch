# ZKTorch 為什麼說 commitment opening 可以省略？

## 先說結論

ZKTorch 並不是「完全不做 polynomial opening」，也不是「看到一個 KZG commitment 就相信它」。

ZKTorch 省略的是 **Mira accumulation 外層原本對 protocol message 再做一次 commitment 之後所需的 opening check**。Mira 對這一層使用 identity commitment：

$$
\mathsf{Commit}_{\mathrm{id}}(m)=m.
$$

所以外層 commitment $C$ 和 message $m$ 根本是同一個物件：

$$
C=m.
$$

因此不需要再傳送一個 opening proof，來證明「$C$ 內容是 $m$」。

但 ZKTorch basic block 內層仍使用 KZG polynomial commitments、quotient commitments 和 pairing equations 來證明 ML 運算正確。Mira 只是把這些已經是 $G_1/G_2$ group elements 的 commitment 與 proof messages 線性累積起來，並在最後用 accumulated pairing predicate 檢查；它沒有刪除內層 KZG 關係。

---

## 1. 這裡其實有兩種不同的 commitment

| 層次 | 被 commitment 的內容 | 用途 | 是否需要 opening |
|---|---|---|---|
| Basic block 內層 KZG | 私密 polynomial，例如 input $f(X)$、output $g(X)$、quotient $t(X)$ | 把私密 tensor/polynomial 綁定到 group element，並支援 evaluation/polynomial identity 檢查 | 需要對應的 KZG/pairing 驗證，或把這些驗證累積到最後的 decider |
| Mira 外層 identity commitment | 已經形成的 protocol message，例如 $G_1$ point、$G_2$ point、proof commitment、error term | 用 accumulation scheme 的抽象語法表示 instance/witness 的對應 | 不需要，因為 $\mathsf{Commit}_{\mathrm{id}}(m)=m$ |

「Mira 不需要 open」說的是第二列，不是第一列。

---

## 2. 一般 accumulation predicate 為什麼會有 opening check？

ZKTorch 論文 Section 2.3 把 NARK proof 寫成：

$$
\pi.\mathsf{x}=[C_i]_{i=1}^{k},
\qquad
\pi.\mathsf{w}=\{[m_i]_{i=1}^{k}\}.
$$

其中：

- $\pi.\mathsf{x}$ 是公開 instance；
- $\pi.\mathsf{w}$ 是對應的 witness/message；
- $C_i$ 是對 $m_i$ 的外層 commitment。

論文接著把 accumulator 寫成：

$$
\mathsf{acc}.\mathsf{x}
=
\{\mathsf{pi},[C_i]_{i=1}^{k},[r_i]_{i=1}^{k-1},E,\mu\},
$$

$$
\mathsf{acc}.\mathsf{w}
=
\{[m_i]_{i=1}^{k},e\}.
$$

一個完整 accumulated predicate 原則上要檢查三類事情：

1. Fiat–Shamir challenge 的推導是正確的：

   $$
   r_i=\rho_{\mathrm{NARK}}(r_{i-1},C_i),
   \qquad
   r_0=\rho_{\mathrm{NARK}}(\mathsf{pi}).
   $$

2. 每個 public commitment 確實對應到 claimed message：

   $$
   \mathsf{Commit}(\mathsf{ck},m_i)=C_i,
   \qquad \forall i\in[k].
   $$

3. Relaxed algebraic/pairing predicate 成立：

   $$
   \mathsf{V}_{\mathrm{lin}}
   (\mathsf{pi},[m_i],[r_i],\mu,e)=0^{\ell}.
   $$

如果第 2 點用的是一般 cryptographic commitment，那驗證者只有 $C_i$ 還不夠；prover 必須交出 opening 資料，讓 verifier 確認 $C_i$ 真的 commit 到 $m_i$。

---

## 3. Identity commitment 具體是什麼？
快速看  
以一個秘密 polynomial $f(X)$ 為例：
```
原始 tensor
    ↓ FFT/IFFT 編碼
秘密 polynomial f(X)
    ↓ 內層 KZG commitment
群元素 F = [f(τ)]₁ + rY₁
    ↓ 把 F 當成 NARK protocol message
mᵢ := F
    ↓ Mira 外層 identity commitment
Cᵢ := Commit_id(mᵢ) = mᵢ = F
```

所以有：
$$
f(X)\neq F
$$

$$
F=m_i
$$

$$
C_i=\operatorname{Commit}_{id}(m_i)=m_i=F.
$$

這裡的等號並沒有說：
$$
\operatorname{KZGCommit}(f)=f.
$$

真正的意思是：
$$
\operatorname{Commit}_{\text{Mira outer}}(F)=F.
$$
也就是「對已經形成的群元素 $F$ 使用 identity commitment」。

---

可以把 Mira 外層的 trivial identity commitment 寫成以下「幾乎什麼都不做」的 scheme：

### Setup

$$
\mathsf{Setup}(1^\lambda)\rightarrow \mathsf{ck}=\varnothing.
$$

不需要額外 commitment key。

### Commit

$$
\mathsf{Commit}_{\mathrm{id}}(\mathsf{ck},m)\rightarrow C:=m.
$$

輸入是哪個 group element，輸出就是同一個 group element。

### Open

$$
\mathsf{Open}_{\mathrm{id}}(m)\longrightarrow \varepsilon.
$$

opening proof 是空的，因為沒有藏在 $C$ 後面的另一份值。

### Verify

$$
\mathsf{Verify}_{\mathrm{id}}(C,m)\longrightarrow [C=m].
$$

在論文的表示法中，這就是：

$$
[C_i]=[m_i],\qquad E=e.
$$

因此「opening 檢查可以省略」不是說 verifier 略過一個未證明的關係，而是那個關係已經退化成「一個值等於它自己」。

---

## 4. $m_i$ 到底是什麼？
基本是都是已經 commitment 的物件，也就是：  
-  `acc_g1[i]`：一個 $G_1$ point
-  `acc_g2[i]`：一個 $G_2$ point
-  某些 `acc_fr[i]`：field element
-  proof commitment
-  pairing correction/error term
- 已實現的 $G_T$ pairing output

這是最容易誤解的地方。Mira 外層的 $m_i$ **不是 ResNet 的原始 tensor 元素，也不是私密 polynomial $f(X)$ 本身**。

它通常是 NARK/basic-block protocol 已經產生的 cryptographic message，例如：

- $G_1$ 上的 input/output KZG commitment；
- $G_1$ 上的 quotient polynomial commitment；
- $G_1$ 或 $G_2$ 上的 proof element；
- pairing equation 所需的 correction/error group element；
- 某些 protocol 中的 field challenge 或 slack variable；
- 已實現的 pairing output $G_T$，用於累積 error。

在這份 Rust 實作中，最直接的對應是 `AccHolder`：

```rust
pub struct AccHolder<P: Copy, Q: Copy> {
  pub acc_g1: Vec<P>,
  pub acc_g2: Vec<Q>,
  pub acc_fr: Vec<Fr>,
  pub mu: Fr,
  pub errs: Vec<(Vec<P>, Vec<Q>, Vec<Fr>, Vec<PairingOutput<...>>)>,
  pub acc_errs: Vec<(Vec<P>, Vec<Q>, Vec<Fr>, Vec<PairingOutput<...>>)>,
}
```

也就是說，ZKTorch 實作不是另外建立一個 `Commit(acc_g1[i])` 或 `Commit(acc_g2[i])`，然後再為它產生 opening proof。它直接把這些 group elements 放進 accumulator，並對它們做 Fiat–Shamir 與 random linear combination。這就是 identity commitment 在程式中的實際樣子。

---

## 5. 為什麼這樣仍然可以 fold？

假設要累積兩個 message $m_1,m_2$，Fiat–Shamir 產生隨機挑戰 $\gamma$。Mira 建立：

$$
m'=m_1+\gamma m_2.
$$

對 identity commitment 而言：

$$
C'=\mathsf{Commit}_{\mathrm{id}}(m')=m'
=m_1+\gamma m_2
=C_1+\gamma C_2.
$$

所以 verifier 只需直接檢查 accumulator 內的 group elements 是否滿足 RLC：

$$
C'\stackrel{?}{=}C_1+\gamma C_2.
$$

不需要額外檢查：

$$
\boxed{
\mathsf{Open}(C',m',\pi_{\mathrm{open}})=1.}
$$

在 `MulBasicBlock::mira_prove` 中，實作直接對 `acc_g1`、`acc_g2`、`acc_fr` 和 `mu` 做：

```text
new_acc = acc_1 + gamma * acc_2
new_mu  = mu_1  + gamma * mu_2
```

`mira_verify` 再對每個公開累積項檢查同一個等式。程式中沒有外層 `open()` 函式，不是漏寫，而是因為被 commit 的 message 本身就是 accumulator 內的 element。

---

## 6. Mul 的具體例子：內層 KZG/pairing 沒有被刪掉
對 verifier 公開、最接近論文 $m_i$ 的實際內容是：
| Code 名稱 | 型別 | 具體內容 |
|---|---:|---|
| `Tx` | $G_1$ | quotient polynomial $t(X)$ 的 blinded KZG commitment |
| `C` | $G_1$ | 處理 blinding 的 correction point |
| `Inp0` | $G_1$ | 第一個 input polynomial 的 blinded commitment |
| `Inp1` | $G_1$ | 第二個 input polynomial 的 blinded commitment |
| `Out` | $G_1$ | output polynomial 的 blinded commitment |
| `Inp1_2` | $G_2$ | 第二個 input polynomial 對應的 $G_2$ commitment |
| `mu` | $\mathbb F_r$ | relaxed predicate 的 slack scalar |
| errors | $G_1/G_T$ | folding 產生的 pairing cross terms |

Prover 內部還會使用：
- `PartC`
- `Inp0NoBlind`
- `Inp1NoBlind`
- `Inp0_r`
- `Inp1_r`

這些用來正確合併 blinding，之後由 [acc_clean (line 946)](C:/Users/User/D/CCLAB/ZK/zk-torch/src/basic_block/mul.rs:946) 移除，不會全部交給 verifier。

---

### 原始 polynomial 在哪裡？
原始資料在 [Data (line 109)](C:/Users/User/D/CCLAB/ZK/zk-torch/src/basic_block.rs:109)：
```rust
pub struct Data {
  pub raw: Vec<Fr>,
  pub poly: DensePolynomial<Fr>,
  pub g1: G1Projective,
  pub r: Fr,
}
```

其中：
- `raw`：tensor 的 field elements
- `poly`：tensor 編碼成的 polynomial
- `g1`：未加入 blinding 的 KZG commitment
- `r`：blinding scalar

真正交給 verifier 的是 [DataEnc (line 141)](C:/Users/User/D/CCLAB/ZK/zk-torch/src/basic_block.rs:141)：
```rust
pub struct DataEnc {
  pub len: usize,
  pub g1: G1Affine,
}
```

其 commitment 是：
$$
\texttt{DataEnc.g1}=
\texttt{data.g1}+rY_1.
$$

因此 verifier 看到的是群元素，不會看到：
- `raw`
- 完整 `poly`
- blinding scalar `r`

這個 `DataEnc.g1` 才可能成為 underlying protocol 中被 folding 的 $m_i$。

---

假設 Mul basic block 要證明：

$$
f|_{\mathbb H}\cdot h|_{\mathbb H}=g|_{\mathbb H},
$$

其中 $f,h$ 是 input polynomial，$g$ 是 output polynomial，$\mathbb H$ 是 evaluation domain。

Prover 先建立 quotient polynomial：

$$
t(X)=\frac{f(X)h(X)-g(X)}{X^n-1}.
$$

這等價於 polynomial identity：

$$
f(X)h(X)-g(X)=(X^n-1)t(X).
$$

將這些 polynomial 做 KZG commitment 之後，論文給的內層 pairing checks 是：

$$
e(\mathsf f,\mathsf h')
=
e(\mathsf g,[1]_2)
+e(\mathsf t,[\tau^n]_2-[1]_2),
$$

$$
e([1]_1,\mathsf h')=e(\mathsf h,[1]_2).
$$

第一式證明 multiplication polynomial identity；第二式證明 $G_2$ 元素 $\mathsf h'$ 與 $G_1$ commitment $\mathsf h$ 對應到同一個 polynomial。

開啟 folding 後，這些條件沒有消失，而是變成 relaxed pairing checks：

$$
e(\mathsf f,\mathsf h')
-e(\mu\mathsf g,[1]_2)
-e(\mu\mathsf t,[\tau^n]_2-[1]_2)
=\mathbf e_1,
$$

$$
e([1]_1,\mathsf h')-e(\mathsf h,[1]_2)=\mathbf e_2.
$$

$\mu$ 是 accumulation 的 slack variable，$\mathbf e_1,\mathbf e_2$ 是累積過程中被追蹤的 error terms。當許多 proof 被 RLC 合併時，pairing 會產生交叉項，所以 ZKTorch 不是要求每個中間 accumulator 仍等於零，而是把這些交叉誤差顯式累積，最後再由 decider 驗證 relaxed predicate。

---

###  外層 pairing 是啥？
嚴格來說並沒有一個新的、獨立的 pairing protocol。  
比較準確的分層是：
```
原始 tensor / polynomial
        ↓
內層 KZG commitment
        ↓
BasicBlock 的 pairing relation
        ↓
Mira 外層 folding：對群元素做 RLC、追蹤 cross terms
        ↓
Final decider 再做一次 accumulated pairing check
```
所以你可能把最後一步稱作「外層 pairing」，但它其實是：
$$
\boxed{
把內層 \text{ Mul pairing relation } 套在最終 \text{ folded accumulator } 上
}
$$

不是另外對 Mira 的 identity commitment 做 opening pairing。  
而所謂「外層 pairing」通常是 final decider。  
而這個 final decider 基本上是檢查內層的 pairing，也就是
$$
e(C_F,C_{H_1}​)−e(C_G,[1]_2​)−e(C_T,[τ^N−1]_2​)−e(C,Y_2​)=0
$$

---

### Rust 實作中 Mul accumulator 具體裝了什麼？

`src/basic_block/mul.rs` 定義：

```rust
define_acc_terms!(MulG1Terms,
  [Tx, C, Inp0, Inp1, Out],
  [PartC, Inp0NoBlind, Inp1NoBlind]);
define_acc_terms!(MulG2Terms, [Inp1_2], []);
define_acc_terms!(MulFrTerms, [], [Inp0_r, Inp1_r]);
```

這些項的實際意義是：

| 程式項目 | 具體內容 |
|---|---|
| `Tx` | quotient polynomial $t(X)$ 的 blinded $G_1$ commitment |
| `C` | 為了使 blinded commitments 滿足 multiplication pairing 而建立的 correction term |
| `Inp0` | 第一個 input polynomial 的 blinded $G_1$ commitment |
| `Inp1` | 第二個 input polynomial 的 blinded $G_1$ commitment |
| `Out` | output polynomial 的 blinded $G_1$ commitment |
| `Inp1_2` | 第二個 input polynomial 在 $G_2$ 的 commitment |
| `PartC`, `Inp0NoBlind`, `Inp1NoBlind` | prover 內部用來正確合併 blinding 的項，`acc_clean` 後不交給 verifier |
| `Inp0_r`, `Inp1_r` | prover-only blinding scalars，`acc_clean` 後移除 |
| `Err_G`, `Err_Tx`, `Err_C`, `Err_0_1` | RLC 後 pairing 交叉項所對應的 accumulated errors |

`MulBasicBlock::prove` 仍然實際建立：

- $t(X)$ 與 `tx` commitment；
- input/output KZG commitments；
- $G_2$ commitment `gx2` / `Inp1_2`；
- blinding correction `C`。

`MulBasicBlock::mira_prove` 對這些 group elements 做 RLC，並更新 cross-error terms。`MulBasicBlock::mira_verify` 檢查 RLC 與 error update。最後 `MulBasicBlock::acc_decide` 仍然建立兩組 pairing checks，對應上面的 multiplication identity 與 $G_1/G_2$ commitment consistency。

所以實作證據很明確：**Mira 沒有跳過 Mul 的 KZG/pairing soundness check；它只是把許多組 check 累積成少數最終 check。**


## 7. ZKTorch 中原始 tensor 是如何被保護的？

這份實作的 `Data` 仍保留：

```rust
pub struct Data {
  pub raw: Vec<Fr>,
  pub poly: DensePolynomial<Fr>,
  pub g1: G1Projective,
  pub r: Fr,
}
```

`Data::new` 把 tensor 最後一維編碼為 polynomial，用 SRS 做 MSM 得到 `g1`，並取樣 blinding scalar `r`。給 verifier 的 `DataEnc` 是：

$$
\mathsf{DataEnc.g1}=\mathsf{data.g1}+rY_1.
$$

這才是 input、weight、output 和 intermediate activation 的內層 blinded polynomial commitment。Identity commitment 並沒有把 `raw`、`poly` 或 `r` 公開出來；它只是直接累積 `DataEnc.g1` 與 basic-block proof 中的其他 group elements。

因此，不需要 Mira 外層 opening 並不等於沒有 hiding：私密性來自內層 polynomial commitment/protocol 的 blinding，而不是來自對 group-element transcript 再套一層 commitment。

---

## 8. 那 identity commitment 是否沒有 binding？

它沒有傳統 cryptographic commitment 的 hiding 效果，因為 $C=m$ 直接公開 message。但在這個場景中，$m$ 本來就是要放入 proof/accumulator transcript 的 group element，不是需要隱藏的原始 witness。

對「不能事後改成另一個 message」這件事來說，identity map 是 injective：

$$
\mathsf{Commit}_{\mathrm{id}}(m)=
\mathsf{Commit}_{\mathrm{id}}(m')
\Longrightarrow m=m'.
$$

更重要的是，這些 message 被放入 Fiat–Shamir transcript 來推導 $\gamma$。Prover 不能在看到 $\gamma$ 後無痕地替換 accumulator 輸入，否則 challenge 也會改變。`mira_verify` 還會逐項檢查 RLC 與 error update，最後 decider 檢查 relaxed pairing predicate。

安全性不是單獨來自「identity commitment」這一句，而是由以下項目一起組成：

- 內層 KZG/SDH 假設與 blinding；
- basic-block NARK 的 algebraic/pairing checks；
- Fiat–Shamir random oracle；
- RLC 關係的 verifier checks；
- error/correction terms 的正確更新；
- 最終 accumulation decider 的 relaxed pairing checks。

---

### 為什麼這不會失去隱私？
因為 identity commitment 公開的是已經形成的 cryptographic message，例如：
$$
m_i=F=[f(\tau)]_1+rY_1,
$$

不是：
$$
m_i=f(X).
$$

換句話說，公開的是 KZG commitment point，不是 commitment 裡的 polynomial。  
隱私來自內層：
- KZG commitment
- polynomial blinding
- basic-block zero-knowledge protocol

不是來自 Mira 再對這個群元素套一次 commitment。  
如果 $m_i$ 真的是完整秘密 polynomial，使用 identity commitment 就會直接把 polynomial 公開，當然不可以。但這不是 ZKTorch code 的做法。

## 9. 一個最小對照例子

假設內層 basic block 已產生一個 KZG commitment：

$$
M=[f(\tau)]_1+rY_1.
$$

注意，$f(X)$ 和 $r$ 仍是 prover 的私密資料；公開的只是 group element $M$。

如果再套一個一般外層 commitment，會變成：

$$
C_{\mathrm{outer}}
=\mathsf{Commit}_{\mathrm{outer}}(M;r_{\mathrm{outer}}).
$$

那 prover 必須額外提供 opening，證明 $C_{\mathrm{outer}}$ 裡的 message 是 $M$。

Mira 選擇 identity commitment：

$$
C_{\mathrm{outer}}:=M.
$$

所以 verifier 手上的「outer commitment」就是 $M$ 本身，無須再開啟一次。但 verifier/decider 仍然必須透過內層 KZG/pairing predicate，確認 $M$ 參與的 polynomial relation 是正確的。

---

## 10. 常見誤解

### 誤解一：`Commit(m)=m` 代表原始 ML witness 公開了

不對。這裡的 $m$ 是已編碼的 protocol/group-element message，不是原始 tensor polynomial。原始 witness 仍由內層 blinded KZG commitment 保護。

### 誤解二：ZKTorch 不檢查 commitment 裡的 polynomial

不對。內層 basic-block verifier/accumulation decider 仍然檢查 polynomial identity 對應的 pairing equations。Mul 的 quotient commitment `Tx`、input/output commitments 與 $G_2$ commitment 都還在。

### 誤解三：folding 後完全不做 pairing

不對。folding 是減少要保留和最後檢查的 proof/accumulator 數量，不是把 pairing predicate 刪除。`graph.rs` 最後仍會合併 pairing checks，計算 `Bn254::multi_pairing`，並把結果和 accumulated error sum 比較。

### 誤解四：省略 opening 是為了不做安全檢查

不對。被省略的是一個在 identity map 下只會檢查 $m=m$ 的冗餘外層關係。有實質安全意義的內層 polynomial relation、RLC、error update 和 final pairing checks 仍然保留。

---

## 11. 一句話精確回答

> ZKTorch 不需要開啟的，是 Mira 對「已經是 proof/commitment group element 的 protocol message」所套的外層 identity commitment；因為該 commitment 的輸出就是 message 本身，所以 opening relation 自動成立。這不會移除 basic block 內層的 KZG polynomial commitments、quotient commitments 或 pairing checks；這些關係被 Mira 以 relaxed predicate 與 error terms 累積，最後仍由 decider 驗證。

---

## 參考資料與實作對應

- ZKTorch 論文，Section 2.1（KZG opening）、Section 2.3（Mira accumulated predicate 與 identity commitment）、Section 4.2（parallel accumulation）、Section 4.4.1（Mul 等 relaxed pairing tests）：<https://arxiv.org/abs/2507.07031>
- Accumulator 資料結構與轉換：`src/util/fold.rs`
- Mul/MulScalar/MulConst 的 proof、Mira RLC、error terms 與 final decider：`src/basic_block/mul.rs`
- Tensor polynomial、blinding 與 `DataEnc` commitment：`src/basic_block.rs`
- Graph-level accumulation verification 和 final multi-pairing：`src/graph.rs`


# 補充
## 根據乘法部分，所以prove有f(X),h(X),g(X)嗎，prover私下有且不公開的有哪些，具體內容是啥？
對，MulBasicBlock::prove 執行時，prover 私下確實同時擁有：
$$
f(X),\quad h(X),\quad g(X)
$$

但要注意，ZKTorch 證明的不是普通 polynomial equality：
$$
f(X)h(X)=g(X).
$$

它證明的是在 evaluation domain $\mathbb H$ 上逐點乘法成立：
$$
f(\omega^i)h(\omega^i)=g(\omega^i),
\qquad i=0,\ldots,N-1.
$$

### 1. $f,h,g$ 是怎麼產生的？
假設兩個輸入 tensor 是：
$$
\mathbf f=(f_0,\ldots,f_{N-1}),
\qquad
\mathbf h=(h_0,\ldots,h_{N-1}).
$$

Mul 的實際輸出是逐元素相乘：
$$
\mathbf g=(f_0h_0,\ldots,f_{N-1}h_{N-1}).
$$

這就是 [MulBasicBlock::run (line 851)](C:/Users/User/D/CCLAB/ZK/zk-torch/src/basic_block/mul.rs:851) 做的事。

接著 `Data::new` 對三個向量做 IFFT，產生：
$$
f(X)=\operatorname{IFFT}(\mathbf f),
$$

$$
h(X)=\operatorname{IFFT}(\mathbf h),
$$

$$
g(X)=\operatorname{IFFT}(\mathbf g).
$$

因此：
$$
f(\omega^i)=f_i,
\qquad
h(\omega^i)=h_i,
\qquad
g(\omega^i)=f_ih_i.
$$

每個 `Data` 具體保存：
```rust
pub struct Data {
  pub raw: Vec<Fr>,
  pub poly: DensePolynomial<Fr>,
  pub g1: G1Projective,
  pub r: Fr,
}
```

所以 prover 的三份資料可以寫成：
```
inp0:
    raw  = f 的 tensor values
    poly = f(X)
    g1   = [f(τ)]₁
    r    = r_f

inp1:
    raw  = h 的 tensor values
    poly = h(X)
    g1   = [h(τ)]₁
    r    = r_h

out:
    raw  = g 的 tensor values
    poly = g(X)
    g1   = [g(τ)]₁
    r    = r_g
```

### 2. Prover 私下擁有什麼？
#### A. 原始 tensor values
$$
(f_0,\ldots,f_{N-1})
$$

$$
(h_0,\ldots,h_{N-1})
$$

$$
(g_0,\ldots,g_{N-1})
$$

其中：
$$
g_i=f_ih_i.
$$

在 code 裡就是：
```rust
inp0.raw
inp1.raw
out.raw
```

這些完整數值不會交給 verifier。

#### B. 完整 polynomial
$$
f(X),\quad h(X),\quad g(X).
$$

在 code 裡就是：
```rust
inp0.poly
inp1.poly
out.poly
```

包含完整 polynomial coefficients。Verifier 不會拿到這些 coefficients。

#### C. 三個 polynomial 的 blinding scalars
$$
r_f,\quad r_h,\quad r_g.
$$

對應：
```rust
inp0.r
inp1.r
out.r
```

它們用來建立 blinded commitments：
$$
\widetilde F=[f(\tau)]_1+r_fY_1,
$$

$$
\widetilde H=[h(\tau)]_1+r_hY_1,
$$

$$
\widetilde G=[g(\tau)]_1+r_gY_1.
$$

Verifier 看到的是 $\widetilde F,\widetilde H,\widetilde G$，不知道 $r_f,r_h,r_g$。

#### D. 未 blinding 的 KZG commitments
$$
F=[f(\tau)]_1,
$$

$$
H=[h(\tau)]_1,
$$

$$
G=[g(\tau)]_1.
$$

在 code 裡是：
```rust
inp0.g1
inp1.g1
out.g1
```

這些是 prover 內部的未 blinding commitment。
在 folding 的暫存 accumulator 中，inp0.g1 和 inp1.g1 會分別以：
```
Inp0NoBlind
Inp1NoBlind
```

存在，但會在 `acc_clean` 中移除，不會出現在 verifier 最終收到的 proof 裡。

#### E. Quotient polynomial $t(X)$
因為乘法只要求在 $\mathbb H$ 上成立，所以：
$$
f(X)h(X)-g(X)
$$

在所有 $\omega^i\in\mathbb H$ 上都等於零，因此一定能被 vanishing polynomial：
$$
Z_{\mathbb H}(X)=X^N-1
$$

整除。  
Prover 私下計算：
$$
t(X)=
\frac{f(X)h(X)-g(X)}
     {X^N-1}.
$$

這就是 [MulBasicBlock::prove (line 875)](C:/Users/User/D/CCLAB/ZK/zk-torch/src/basic_block/mul.rs:875) 的：
```rust
let t = inp0.poly
  .mul(&inp1.poly)
  .sub(&out.poly)
  .divide_by_vanishing_poly(domain)
  .unwrap()
  .0;
```

完整的 $t(X)$ 不會公開。

#### F. Quotient polynomial 的 blinding scalar
程式另外產生：
$$
r_t\leftarrow\mathbb F_r.
$$

對應：
```rust
let r = Fr::rand(&mut rng);
```

然後建立 quotient commitment：
$$
\widetilde T=[t(\tau)]_1+r_tY_1.
$$

在 code 裡是：
```rust
let tx =
    msm(&srs.X1A, &t.coeffs)
    + srs.Y1P * r;
```

`tx` 會公開，但：
- $t(X)$ 不公開
- $r_t$ 不公開

#### G. Prover-only blinding correction 中間項
程式計算：
$$
\operatorname{PartC}=
-[1]_1r_g-
([\tau^N]_1-[1]_1)r_t.
$$

對應：
```rust
let part_C =
    -(srs.X1P[0] * out.r)
    - ((srs.X1P[N] - srs.X1P[0]) * r);
```

它被用來建立完整 correction point：
$$
C=
F r_h+
H r_f+
Y_1r_fr_h+
\operatorname{PartC}.
$$

對應：
```rust
let C =
    (inp0.g1 * inp1.r)
    + (inp1.g1 * inp0.r)
    + (srs.Y1P * (inp0.r * inp1.r))
    + part_C;
```

`PartC` 本身是 prover-only；清理後 verifier 只會看到組合完成的 group point $C$。

---

### 3. Prover 最後公開什麼？
在 fold 模式清理完成後，Mul proof 的公開內容是：
#### $G_1$ points
```
Tx
C
Inp0
Inp1
Out
```

具體為：
$$
\widetilde T=[t(\tau)]_1+r_tY_1,
$$

$$
C=\text{blinding correction point},
$$

$$
\widetilde F=[f(\tau)]_1+r_fY_1,
$$

$$
\widetilde H=[h(\tau)]_1+r_hY_1,
$$

$$
\widetilde G=[g(\tau)]_1+r_gY_1.
$$

#### $G_2$ point
```
Inp1_2
```

也就是：
$$
\widetilde H_2=[h(\tau)]_2+r_hY_2.
$$

程式名稱是：
```rust
gx2
```

#### Folding 相關資料
還可能包含：
- `mu`
- accumulated error terms
- correction terms
- 最終 $G_T$ error value

這些都是 cryptographic group/field elements，不是完整 polynomial。

---

### 4. 哪些東西確定不公開？
| 私密內容 | Code 對應 |
|---|---|
| 第一個輸入 tensor | `inp0.raw` |
| 第二個輸入 tensor | `inp1.raw` |
| 完整輸出 tensor | `out.raw` |
| 完整 $f(X)$ | `inp0.poly` |
| 完整 $h(X)$ | `inp1.poly` |
| 完整 $g(X)$ | `out.poly` |
| Quotient $t(X)$ | local variable `t` |
| $r_f$ | `inp0.r` |
| $r_h$ | `inp1.r` |
| $r_g$ | `out.r` |
| $r_t$ | local variable `r` |
| 未 blinded $F$ | `Inp0NoBlind` |
| 未 blinded $H$ | `Inp1NoBlind` |
| blinding 中間項 | `PartC` |

---

### 5. Folding 前 prover 暫存 proof 裡有什麼？
`prove()` 剛完成、尚未執行 acc_clean() 時，內部 proof 是：
```
G1:
[Tx, C, Inp0, Inp1, Out, PartC, Inp0NoBlind, Inp1NoBlind]

G2:
[Inp1_2]

Fr:
[r_f, r_h]
```

其中：
```
PartC
Inp0NoBlind
Inp1NoBlind
r_f
r_h
```

只供 prover 在 folding 時正確計算 cross terms。

在 [acc_clean (line 946)](C:/Users/User/D/CCLAB/ZK/zk-torch/src/basic_block/mul.rs:946) 中，程式只保留前五個 public $G_1$ points，並清空 `acc_fr`：
```rust
acc_holder.acc_g1 =
    acc_g1.to_vec()[..MulG1Terms::PUBLIC_COUNT].to_vec();

acc_holder.acc_fr = vec![];
```

因此 verifier 不會收到那些 prover-only 值。

---

### 6. Verifier 最後檢查什麼？
Verifier 不知道 $f,h,g,t$ 的 coefficients，但會檢查 commitment-level pairing equation：
$$
e(\widetilde F,\widetilde H_2)-
e(\widetilde G,[1]_2)-
e(\widetilde T,[\tau^N]_2-[1]_2)-
e(C,Y_2)=0.
$$

這一式同時綁定：
$$
f(X)h(X)-g(X)=(X^N-1)t(X)
$$

以及所有 blinding correction。
還會檢查 $G_1/G_2$ 的 $h$ commitment 一致：
$$
e(\widetilde H,[1]_2)=
e([1]_1,\widetilde H_2).
$$

在 folding 模式下，這兩式被改成帶有 `mu` 和 accumulated errors 的 relaxed equations，最後由 [acc_decide (line 1012)](C:/Users/User/D/CCLAB/ZK/zk-torch/src/basic_block/mul.rs:1012) 執行。

#### 最精簡的資料流
Prover 私下：
```
f values → f(X) ─┐
h values → h(X) ─┼→ t(X)、r_f、r_h、r_g、r_t
g values → g(X) ─┘

公開給 Verifier：
F̃、H̃、G̃、T̃、H̃₂、C、mu、accumulated errors

Verifier 證明到：
f(ωⁱ)h(ωⁱ)=g(ωⁱ)

Verifier 看不到：
f(X)、h(X)、g(X)、t(X) 的 coefficients，
也看不到原始 tensor 和 blinding scalars。
```

## 所以 $f(X)h(X)g(X)$ 這三個多項式在commitment完後還有什麼用途
快速講：
1. 基本上沒用了
2. 進入 Mira folding 後也不需要了

Commitment 完成後，$f(X),h(X),g(X)$ 不會立刻消失。它們接下來最重要的用途是：讓 prover 產生「這三個 commitment 確實滿足乘法關係」的 proof。

單純有三個 commitments：
$$
\widetilde F=\operatorname{Commit}(f),\quad
\widetilde H=\operatorname{Commit}(h),\quad
\widetilde G=\operatorname{Commit}(g)
$$

---

### 1. 用來計算 quotient polynomial
Prover 使用完整多項式計算：
$$
f(X)h(X)-g(X).
$$

因為逐點乘法在 domain $\mathbb H$ 上成立：
$$
f(\omega^i)h(\omega^i)-g(\omega^i)=0,
$$

所以差值能被：
$$
Z_{\mathbb H}(X)=X^N-1
$$

整除。Prover 計算：
$$
t(X)=\frac{f(X)h(X)-g(X)}{X^N-1}.
$$

這正是 [mul.rs (line 875)](C:/Users/User/D/CCLAB/ZK/zk-torch/src/basic_block/mul.rs:875)：
```rust
let t = inp0.poly
    .mul(&inp1.poly)
    .sub(&out.poly)
    .divide_by_vanishing_poly(domain)
    .unwrap()
    .0;
```

三個 polynomial 的具體用途是：
| Polynomial | 用途 |
|---|---|
| $f(X)$ | 和 $h(X)$ 相乘 |
| $h(X)$ | 和 $f(X)$ 相乘，另外產生 $G_2$ commitment |
| $g(X)$ | 從 $f(X)h(X)$ 中扣除，檢查它是不是正確輸出 |
| $t(X)$ | 證明差值確實是 $X^N-1$ 的倍數 |

---

### 2. 用來產生 quotient commitment
計算出 $t(X)$ 後，prover 產生：
$$
\widetilde T=[t(\tau)]_1+r_tY_1.
$$

Code 中是：
```rust
let tx =
    util::msm::<G1Projective>(&srs.X1A, &t.coeffs)
    + srs.Y1P * r;
```

Verifier 不會看到 $t(X)$，只看到 commitment `tx`。

---

### 3. $h(X)$ 還要建立 $G_2$ commitment

Mul 的 pairing equation 需要 $h(X)$ 同時存在於 $G_1$ 和 $G_2$。

所以 prover 使用 inp1.poly.coeffs 計算：
$$
\widetilde H_2=[h(\tau)]_2+r_hY_2.
$$

Code 是 [mul.rs (line 874)](C:/Users/User/D/CCLAB/ZK/zk-torch/src/basic_block/mul.rs:874)：
```rust
let gx2 =
    util::msm::<G2Projective>(&srs.X2A, &inp1.poly.coeffs)
    + srs.Y2P * inp1.r;
```

之後 verifier 檢查 $G_1/G_2$ 的 $h$ commitment 是否對應同一個 polynomial：
$$
e(\widetilde H,[1]_2)
=
e([1]_1,\widetilde H_2).
$$

---

### 4. 用來建立 blinding correction
Prover 還需要 $f,h,g$ 的 commitments 和 blinding scalars：
$$
r_f,\quad r_h,\quad r_g
$$

建立 correction point：
$$
C=
F r_h+
H r_f+
Y_1r_fr_h
-[1]_1r_g
-([\tau^N]_1-[1]_1)r_t.
$$

它的作用是消除 blinded commitments 展開後多出來的項，使 verifier 最後仍能檢查正確的乘法關係。

---

### 5. $g(X)$ 可能成為下一個 BasicBlock 的輸入
ZKTorch 是 DAG 結構。Mul 的 output：
$$
g(X)
$$

通常不是運算終點，它可能接著成為：
- Add 的輸入
- ReLU/CQ2 的輸入
- ChangeSF 的輸入
- 下一層 MatMul/Conv 的輸入

因此 prover 在整個 graph proving 過程中仍可能保留 `out.poly`、`out.raw`、`out.g1` 和 `out.r`，讓下一個 basic block 使用。

但下一個 block 通常不必重新 commitment，因為同一個 `Data` commitment 可以重複使用，將 DAG 前後節點綁在一起。

---

### 6. 進入 Mira folding 後，還需要完整 polynomial 嗎？
通常不再需要。

流程可以分成兩階段：
```
第一階段：BasicBlock proof generation
f(X), h(X), g(X)
        ↓
計算 t(X)、Tx、C、H₂ 等 proof elements
        ↓
得到 G₁/G₂ proof messages

第二階段：Mira folding
只對 G₁/G₂/Fr/error elements 做 RLC
        ↓
不再操作 f(X)、h(X)、g(X) 的 coefficients
```

在 [mira_prove (line 713)](C:/Users/User/D/CCLAB/ZK/zk-torch/src/basic_block/mul.rs:713) 裡，輸入已經是 AccHolder。它主要計算：
$$
\mathsf{acc}'=
\mathsf{acc}_1+\gamma\mathsf{acc}_2.
$$

此時 folding 的對象是：
- `acc_g1`
- `acc_g2`
- `acc_fr`
- `mu`
- error terms

而不是重新計算：
$$
f(X)h(X)-g(X).
$$

---

### 7. Verifier 需要 $f,h,g$ 嗎？
不需要。

Verifier 最後只拿到：
$$
\widetilde F,\widetilde H,\widetilde G,
\widetilde T,\widetilde H_2,C
$$

以及 folding 的 accumulator/error terms。  
Verifier 使用 pairing 檢查：
$$
e(\widetilde F,\widetilde H_2)
-e(\widetilde G,[1]_2)
-e(\widetilde T,[\tau^N]_2-[1]_2)
-e(C,Y_2)
=0.
$$

因此 verifier 能確認 committed polynomials 滿足乘法關係，但不需要知道它們的 coefficients。

---

### 完整生命週期
```
原始 tensor values
        ↓ IFFT
f(X), h(X), g(X)
        ↓ KZG commitment
F̃, H̃, G̃
        ↓ 使用完整多項式產生 BasicBlock proof
t(X), T̃, H̃₂, C
        ↓ polynomial 可不再參與 folding
G₁/G₂ proof elements
        ↓ Mira RLC
accumulator
        ↓ final pairing decider
確認 committed f、h、g 滿足逐點乘法
```

所以最核心的答案是：
> Commitment 只是把 $f,h,g$ 固定並隱藏起來，本身不會證明三者的乘法關係。Prover commitment 完後仍需要完整的 $f(X),h(X),g(X)$ 計算 quotient polynomial $t(X)$ 和相關 proof elements。BasicBlock proof 產生完成後，Mira folding 才只處理群元素，不再需要完整 polynomial。

# GPT 版本 (為啥zktorch中的乘法不需要opening，而Mira中卻要)
[為啥zktorch中的乘法不需要opening，而Mira中卻要](https://hackmd.io/@CvsH8xaES82M_Epgupa1-w/HkHdmkHNGe)





