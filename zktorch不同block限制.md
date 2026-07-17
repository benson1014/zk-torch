# zkTorch 不同 BasicBlock 的 Mira-style folding 限制

本文討論目前 `zk-torch` 中三個已接入 accumulator folding 路由的 block：

1. `MulBasicBlock`
2. `CQLinBasicBlock`
3. `MatMulBasicBlock`

核心問題是：

> 這三種 block 能不能彼此用同一個 Mira-style folding / accumulation 直接 fold？

簡短答案：

- 同類型、同 shape/domain/layout 的 block 可以直接 fold。
- 不同類型 block 不能直接 fold。
- 不同類型 block 理論上可以透過 unified accumulator 或 common relaxed relation 一起處理，但那是新的 protocol/layout 設計，不是目前 zkTorch 的直接實作。

程式碼入口：

- `zk-torch/src/basic_block/repeater.rs`
- `zk-torch/src/util/fold.rs`
- `zk-torch/src/basic_block/mul.rs`
- `zk-torch/src/basic_block/cqlin.rs`
- `zk-torch/src/basic_block/matmul.rs`

目前真正被 `RepeaterBasicBlock` 當成 accumulator layout 的 block 名單在：

```rust
downcast_to_layout!(
  bb,
  MulBasicBlock,
  MulScalarBasicBlock,
  MulConstBasicBlock,
  SumBasicBlock,
  CQLinBasicBlock,
  MatMulBasicBlock,
  PermuteBasicBlock,
  CQBasicBlock,
  CQ2BasicBlock
)
```

本文只分析其中的 `MulBasicBlock`、`CQLinBasicBlock`、`MatMulBasicBlock`。

---

## 1. 什麼叫做兩個 block 可以用 Mira fold

Mira-style folding 的直覺是：

原本 verifier 要分別驗很多 proof：

```text
Verify(pi_1) = accept
Verify(pi_2) = accept
Verify(pi_3) = accept
...
```

folding 後，prover 把每個 proof 先轉成 accumulator instance：

```text
pi_i -> acc_i
```

再用 Fiat-Shamir challenge 做 random linear combination：

```text
acc_new = acc_left + rho * acc_right
```

最後 verifier 檢查：

1. 每一步 folding transition 合法。
2. 最後 root accumulator 滿足 final decider relation。

所以「可以 fold」不是指兩個 tensor operation 可以混在一起算，而是指：

> 兩個 proof 能被放進同一種 accumulator instance shape，並且 fold 後仍然有同一個 final decider 可以驗。

---

## 2. 同類型 fold 與不同類型 fold

### 2.1 同類型 block 彼此 fold

例如：

```text
Mul + Mul
CQLin + CQLin
MatMul + MatMul
```

這種情況通常自然可行，前提是兩邊的參數一致：

- 同一種 relation。
- 同一個 accumulator layout。
- 同一組 proof material 欄位。
- 同一種 verifier equation。
- 同一個 domain / shape / SRS slice 規則。

以 `MulBasicBlock` 為例，兩個 Mul proof 都有：

```text
G1: Tx, C, Inp0, Inp1, Out
G2: Inp1_2
```

所以可以逐欄位做：

```text
Tx'     = Tx_1     + rho Tx_2
C'      = C_1      + rho C_2
Inp0'   = Inp0_1   + rho Inp0_2
Inp1'   = Inp1_1   + rho Inp1_2
Out'    = Out_1    + rho Out_2
Inp1_2' = Inp1_2,1 + rho Inp1_2,2
```

然後 final decider 仍然知道自己在驗 Mul relation。

### 2.2 不同類型 block 彼此 fold

例如：

```text
Mul + CQLin
Mul + MatMul
CQLin + MatMul
```

這種情況不能直接 fold。

原因不是它們有沒有都用 KZG，也不是它們有沒有都用 pairing，而是：

- relation 不同。
- proof 欄位不同。
- accumulator 欄位不同。
- error term 不同。
- final decider equation 不同。
- Fiat-Shamir transcript 必須綁定的 metadata 不同。

例如 `MulBasicBlock` 的 `Tx` 是 quotient polynomial commitment；但 `CQLinBasicBlock` 的 `R_x`、`Q_x`、`A_x` 是 CQLin protocol 裡的 matrix-linearization commitments。把 `Mul.Tx` 加到 `CQLin.R_x` 沒有數學意義。

---

## 3. MulBasicBlock

程式位置：

- `zk-torch/src/basic_block/mul.rs`
- `MulBasicBlock`
- `MulG1Terms`
- `MulG2Terms`
- `MulFrTerms`

### 3.1 Tensor relation

`MulBasicBlock` 處理兩個同長度的一維向量逐點相乘：

```text
input0 = (a_0, a_1, ..., a_{N-1})
input1 = (b_0, b_1, ..., b_{N-1})
output = (c_0, c_1, ..., c_{N-1})
```

要證明：

$$
a_i * b_i = c_i,  i = 0,1,...,N-1
$$

### 3.2 Polynomial relation

把三個向量視為 domain `H` 上的 evaluations：

$$
f(\omega^i) = a_i
$$

$$
g(\omega^i) = b_i
$$

$$
h(\omega^i) = c_i
$$

若每個點都滿足乘法，則：

$$
f(\omega^i)g(\omega^i)-h(\omega^i)=0
$$

因此：

$$
f(X)*g(X)-h(X)
$$

在整個 domain `H` 上都為 0，所以可以被 vanishing polynomial 整除：

$$
f(X)g(X)-h(X)=t(X)Z_H(X)
$$

若 `H` 大小是 `N`，通常：

$$
Z_H(X)=X^N-1
$$

code 裡實際有這一步：

```rust
let t = inp0.poly
  .mul(&inp1.poly)
  .sub(&out.poly)
  .divide_by_vanishing_poly(domain)
  .unwrap()
  .0;
```

### 3.3 Proof material

`MulBasicBlock` 的 accumulator public terms：

```text
G1:
  Tx      = Commit(t)
  C       = blinding correction
  Inp0    = Commit(f)
  Inp1    = Commit(g)
  Out     = Commit(h)

G2:
  Inp1_2 = Commit_G2(g)
```

Prover-only auxiliary terms：

```text
G1:
  PartC
  Inp0NoBlind
  Inp1NoBlind

Fr:
  Inp0_r
  Inp1_r
```

這些 auxiliary terms 是 prover folding 時用來重建 blinding correction 的，不會全部交給 verifier-facing final proof。

### 3.4 Pairing verifier relation

final decider 的核心 pairing check 可以寫成：

$$
e(Inp0, Inp1_2)
- e(Out, [1]_2)
- e(Tx, [tau^N - 1]_2)
- e(C, Y_2)
= 0
$$

另外還要檢查 `Inp1` 和 `Inp1_2` 是同一個 polynomial 的 G1/G2 commitment：

$$
e(Inp1, [1]_2) - e([1]_1, Inp1_2) = 0
$$

所以 `MulBasicBlock` 的 relation 是：

```text
multiplicative quotient relation + G1/G2 consistency check
```

---

## 4. CQLinBasicBlock

程式位置：

- `zk-torch/src/basic_block/cqlin.rs`
- `CQLinBasicBlock`
- `CQLinG1Terms`
- `CQLinG2Terms`
- `CQLinFrTerms`

### 4.1 Tensor relation

`CQLinBasicBlock` 用來處理固定模型矩陣的線性層：

$$
Y = A M
$$

其中：

- `A` 是 runtime input / witness。
- `M` 是 compile/setup 時固定的 model matrix。
- `Y` 是 output。

從 tensor 語意來看，若 `M` 固定，這是對 `A` 的線性 relation。

但要注意：

> 它在 proof system 裡不是只驗一條簡單的 commitment linear equality。

因為 `M` 是一個被 setup/commit 的矩陣，`CQLinBasicBlock` 使用 CQLin protocol，把矩陣線性層轉成多個 polynomial / commitment / pairing checks。

### 4.2 Accumulator material

`CQLinBasicBlock` 的 public accumulator terms：

```text
G1:
  R_x
  Q_x
  A_x
  S_x
  P_x
  P_R_x
  pi
  pi_1
  z
  C1
  C2
  C3
  C4
  C5
  C6
  flat_A
  flat_C

G2:
  M_x_2

Fr:
  gamma
```

Prover-only auxiliary terms：

```text
G1:
  part_C1
  M_x_1
  A_x_1

Fr:
  A_r
  M_r
```

Error terms 分成多組：

```text
Err_Q, Err_R, Err_C1
Err_flat_A, Err_pi, Err_C5
Err_A, Err_pi_1, Err_C6
Err_A_M
```

這已經和 `MulBasicBlock` 的 accumulator shape 完全不同。

### 4.3 Verifier relation

`CQLinBasicBlock` 的 final decider 包含 pairing checks。

其中一條核心形狀可理解為：
$$
e(A_x, M_{x_2})
- e(Q_x, [tau^{mn}-1]_2)
- e(R_x, [1]_2)
- e(C1, Y_2) 
+ accumulated_{error} = 0
$$


後面還有其他 checks，用來約束：

- flattened input/output。
- polynomial degree/domain relation。
- shifted/opening-like consistency。
- setup matrix commitment consistency。

所以 `CQLinBasicBlock` 雖然 tensor 語意是 linear layer，但 proof verifier 不是純 commitment 加法檢查，而是 CQLin-specific pairing relation。

### 4.4 和 Mul 的差異

`MulBasicBlock`：

$$
f(X)g(X)-h(X)=t(X)Z_H(X)
$$

`CQLinBasicBlock`：

$$
Y = A M
$$

並透過 CQLin protocol 轉成多個 commitments 和 pairing equations。

兩者不能直接 fold，因為：

```text
Mul accumulator:
  Tx, C, Inp0, Inp1, Out, Inp1_2

CQLin accumulator:
  R_x, Q_x, A_x, S_x, P_x, P_R_x, pi, pi_1, z,
  C1,...,C6, flat_A, flat_C, M_x_2, gamma
```

欄位語意、數量、decider equation 都不同。

---

## 5. MatMulBasicBlock

程式位置：

- `zk-torch/src/basic_block/matmul.rs`
- `MatMulBasicBlock`
- `MatMulG1Terms`
- `MatMulG2Terms`
- `MatMulFrTerms`

### 5.1 Tensor relation

`MatMulBasicBlock` 處理一般矩陣乘法：

$$
C = A B
$$

也就是：

$$
C_{i,j} = sum_k A_{i,k} B_{k,j}
$$

它不是單純逐點乘法，而是：

```text
inner product + sum + matrix structure
```

### 5.2 和 MulBasicBlock 的差異

`MulBasicBlock` 是：

$$
c_i = a_i b_i
$$

每個位置獨立。

`MatMulBasicBlock` 是：

$$
C_{i,j} = sum_k A_{i,k}B_{k,j}
$$

每個 output 是一整段 inner product 的總和。

因此 MatMul proof 不能只用一條：

$$
f(X)g(X)-h(X)=t(X)Z_H(X)
$$

它需要先用 random challenges `alpha`、`beta` 壓縮 row/column，再證明壓縮後的乘法與總和一致。

### 5.3 Accumulator material

`MatMulBasicBlock` 的 public accumulator terms：

```text
G1:
  Left_x
  Left_Q_x
  Left_zero
  Left_zero_div
  Right_x
  Right_Q_x
  Right_zero_div
  Corr1
  Corr2
  Corr3
  Corr4
  Flat_A
  Flat_B
  Flat_C

G2:
  Flat_B_g2
  Beta_pow_g2
```

Prover-only auxiliary terms：

```text
G1:
  Part_corr1
  Flat_A_no_blind
  Flat_B_no_blind

Fr:
  Flat_A_r
  Flat_B_r
```

Error terms：

```text
Err_Q
Err_l
Err_C
Err_Gt
```

### 5.4 Verifier relation

其中一條核心 pairing check 可寫成：

$$
e(Flat_A, Flat_{B_g2})
- e(Left_x, [1]_2)
- e(Left_{Q_x}, [tau^m - 1]_2)
- e(Corr1, Y_2)
+ accumulated error
= 0
$$

另外還要檢查：

- `Flat_B` 和 `Flat_B_g2` 的 G1/G2 consistency。
- `Left_x` 的 sum / zero relation。
- `Flat_C` 和 `Beta_pow_g2` 的 relation。
- right-side quotient relation。

所以 `MatMulBasicBlock` 和 `MulBasicBlock` 都有 pairing、quotient、G2 commitment，但它們不是同一種 verifier equation。

---

## 6. 三種 block 是否可以互相 fold

| 左 block | 右 block | 是否可以直接 Mira fold | 為什麼可以 / 不可以 | 需要什麼限制或改造 |
|---|---|---|---|---|
| Mul | Mul | 可以 | 同一種 multiplicative quotient relation；同一組 accumulator 欄位 `Tx,C,Inp0,Inp1,Out,Inp1_2` | `len`、domain、SRS slice、proof layout 必須一致 |
| CQLin | CQLin | 可以 | 同一種 CQLin relation；同一組 `R_x,Q_x,A_x,...,flat_A,flat_C,M_x_2,gamma` layout | model shape、domain、setup layout、transcript 規則必須一致 |
| MatMul | MatMul | 可以 | 同一種 MatMul compressed inner-product relation；同一組 `Left_x,...,Flat_A,Flat_B,Flat_C` layout | `m,n`、domain、alpha/beta challenge、layout 必須一致 |
| Mul | CQLin | 不能直接 | Mul 是逐點乘法 quotient；CQLin 是 fixed-matrix linear protocol；accumulator shape 不同 | 需設計 common relaxed relation 或 unified accumulator |
| Mul | MatMul | 不能直接 | Mul 是 elementwise multiplication；MatMul 是 inner product / sum / matrix relation；proof material 不同 | 需 selector/tag、padding、共同 decider |
| CQLin | MatMul | 不能直接 | CQLin 是固定矩陣 optimized protocol；MatMul 是 dynamic matrix multiplication protocol | 可理論上統一成 matrix relation family，但要重設 proof layout |

---

## 7. 為什麼不同 block 通常不能直接互相 fold

### 7.1 Relation 不同

三者的 statement 本質不同：

```
Mul:
  a_i b_i = c_i

CQLin:
  Y = A M, where M is fixed model/setup matrix

MatMul:
  C = A B, where A and B are runtime inputs
```

### 7.2 Polynomial identity 不同

`MulBasicBlock`：

$$
f(X)g(X)-h(X)=t(X)Z_H(X)
$$

`CQLinBasicBlock`：

```text
matrix-linear relation + CQLin-specific quotient/opening-like checks
```

`MatMulBasicBlock`：

```text
randomly compressed matrix multiplication
left/right quotient checks
sum/zero consistency
```

即使它們最後都可以變成 pairing equations，也不是同一個 polynomial identity。

### 7.3 Verifier equation 不同

`MulBasicBlock` 的 final check 主要是：

$$
e(Inp0, Inp1_2)
- e(Out, [1]_2)
- e(Tx, [tau^N-1]_2)
- e(C, Y_2)
= 0
$$

`CQLinBasicBlock` 的 final checks 包含：

$$
e(A_x, M_{x_2})
- e(Q_x, [tau^{mn}-1]_2)
- e(R_x, [1]_2)
- e(C1, Y_2)
+ errors
= 0
$$

`MatMulBasicBlock` 的 final checks 包含：

$$
e(Flat_A, Flat_{B_g2})
- e(Left_x, [1]_2)
- e(Left_{Q_x}, [tau^m-1]_2)
- e(Corr1, Y_2)
+ errors
= 0
$$

三條 equation 的欄位不是同一回事。

### 7.4 Proof material 不同

直接比較 accumulator shape：

```text
Mul:
  G1 = 5 public terms
  G2 = 1 public term

CQLin:
  G1 = 17 public terms
  G2 = 1 public term
  Fr = gamma plus extra transcript/domain values

MatMul:
  G1 = 14 public terms
  G2 = 2 public terms
```

proof material 的數量與語意都不同。

### 7.5 Accumulator instance shape 不同

Mira folding 的 random linear combination 是欄位對欄位做：

```text
new.field_j = old.field_j + rho * proof.field_j
```

所以欄位必須有相同語意。

如果硬把不同 block 欄位對齊，例如：

```text
Mul.Tx + rho * CQLin.R_x
```

這個結果沒有可解釋的 relation。final decider 也不知道該把它當成 `Tx` 還是 `R_x`。

### 7.6 Fiat-Shamir transcript binding 不同

Fiat-Shamir challenge 必須綁定：

```text
protocol_id
relation_id
block_type
shape
domain
SRS range
commitment layout
proof layout
public input commitments
```

如果 transcript 沒有綁定這些資訊，攻擊者可能做 type confusion：

```text
把某個 block 的 proof material 放到另一種 block 的欄位裡
```

或者重用 challenge，讓 algebraic check 看起來通過，但其實驗的是另一個 statement。

---

## 8. 什麼情況下不同 block 理論上可以一起 fold

不同 block 要 heterogenous folding，必須設計新的 unified accumulator。

### 8.1 統一成 common relaxed relation

一種做法是把所有 block 都轉成：

```text
R_i(X)=0
```

或：

```text
R_i(X)=Q_i(X)Z_H(X)
```

然後 folding 的對象不是原本的 `Mul` / `CQLin` / `MatMul` proof，而是轉換後的共同 relation proof。

代價：

- 每種 block 都要有 adapter。
- 可能增加 quotient polynomial。
- 可能失去原本 CQLin / MatMul protocol 的效率。
- final decider 會變大。

### 8.2 使用 block-type selector

也可以設計 selector relation：

```text
s_mul R_mul
+ s_cqlin R_cqlin
+ s_matmul R_matmul
= 0
```

其中每次只有一個 selector 是 1。

代價：

- 需要證明 selector 合法。
- accumulator 要帶 block type tag。
- 每種 relation 的欄位可能都要存在，或用 padding 補齊。
- verifier equation 會接近所有 block 的 union。

### 8.3 統一 proof material

如果 proof 欄位數量不同，有幾種選擇：

1. 補零 padding。
2. 所有 block 升級到最大 proof shape。
3. 每個 type 先各自 fold，最後只 aggregate root。

其中第 3 種通常工程上最合理：

```text
Mul proofs    -> Mul accumulator root
CQLin proofs  -> CQLin accumulator root
MatMul proofs -> MatMul accumulator root

final verifier checks typed roots separately
```

這是 typed accumulation，不是把不同 block 欄位直接混合。

### 8.4 統一 dimension / domain

不同 block 可能有不同：

- vector length `N`
- matrix dimensions `m,n`
- row domain
- padded power-of-two size
- SRS slice

heterogeneous accumulator 必須選擇：

1. 全部升到共同 domain。
2. 或把 domain metadata 放進 public statement。
3. 或每種 block 保留自己的 domain，只在 meta layer 聚合 typed roots。

### 8.5 Soundness 限制

若做 unified accumulator，transcript 必須吸入：

```text
relation_id
block_type
shape
domain
commitment layout
SRS range
proof material order
```

不然會出現 mixed-relation attack 或 layout confusion。

---

## 9. 對 zkTorch 的工程結論

### 9.1 同類型 block 是否可以 Mira fold

可以。

目前 `MulBasicBlock`、`CQLinBasicBlock`、`MatMulBasicBlock` 都有自己的 `AccProofLayout`、`mira_prove()`、`mira_verify()`、`acc_decide()`。

因此同類型且同參數形狀的 blocks 可以 fold。

### 9.2 不同類型 block 是否可以直接 Mira fold

不能直接。

`Mul`、`CQLin`、`MatMul` 的：

- relation
- polynomial identity
- pairing equation
- proof material
- accumulator shape
- error term layout

都不同。

### 9.3 根本原因

Mira folding 不是「把任何 proof 都相加」。

它是：

```text
在同一個 relaxed relation 裡，把同 shape accumulator 做 random linear combination。
```

不同 block 不在同一個 relaxed relation 裡，所以不能直接互相 fold。

### 9.4 若想 heterogeneous folding，需要改什麼

需要重新設計：

1. common relaxed relation。
2. block-type selector。
3. unified accumulator layout。
4. padding / max-shape proof material。
5. domain metadata。
6. transcript binding。
7. final decider。

這是 protocol redesign，不是小改 code。

### 9.5 最合理的 zkTorch 路線

對目前 zkTorch 來說，最合理的工程路線是：

```text
per-block-type folding first
```

也就是：

```text
Mul     group -> Mul root accumulator
CQLin   group -> CQLin root accumulator
MatMul  group -> MatMul root accumulator
```

最後 verifier 分別驗 typed roots，或再設計一個 meta aggregation layer。

這比直接混合不同 block accumulator 更清楚，也更不容易破壞 soundness。

---

## 10. 測試模型設計

目標是讓 zkTorch lowering 後盡量同時出現：

1. `MulBasicBlock`
2. `CQLinBasicBlock`
3. `MatMulBasicBlock`

### 10.1 設計原則

ONNX `MatMul` 在 zkTorch 裡有兩條路：

- 如果右手邊是 constant initializer，而且大小符合條件，會走 `CQLinBasicBlock`。
- 如果兩邊都是 runtime input，會走 `MatMulBasicBlock`。

所以測試模型要刻意包含：

```text
x @ W_static        -> CQLinBasicBlock
h * gate            -> MulBasicBlock
gated @ dyn_rhs     -> MatMulBasicBlock
```

### 10.2 Input shape

```text
x:       [8, 64]
gate:    [8, 128]
dyn_rhs: [128, 64]
```

模型規模遠小於 ResNet18，但不只是單層 linear。

### 10.3 PyTorch / ONNX code

```python
import torch
import torch.nn as nn


class ZKTorchFoldProbe(nn.Module):
    def __init__(self, in_dim=64, hidden=128, out_dim=64):
        super().__init__()
        # 刻意使用 Parameter + torch.matmul，而不是 nn.Linear。
        # 目標是讓 ONNX 產生 MatMul with initializer RHS，
        # 讓 zkTorch MatMulLayer 選到 CQLinBasicBlock。
        self.w_static = nn.Parameter(torch.randn(in_dim, hidden) * 0.05)

    def forward(self, x, gate, dyn_rhs):
        # 1. Constant RHS MatMul: expected CQLinBasicBlock
        h = torch.matmul(x, self.w_static)

        # 2. Elementwise dynamic Mul: expected MulBasicBlock
        gated = h * gate

        # 3. Dynamic RHS MatMul: expected MatMulBasicBlock
        y = torch.matmul(gated, dyn_rhs)
        return y


model = ZKTorchFoldProbe().eval()

torch.manual_seed(0)
x = torch.randn(8, 64)
gate = torch.randn(8, 128)
dyn_rhs = torch.randn(128, 64)

with torch.no_grad():
    y = model(x, gate, dyn_rhs)
    print(y.shape)

torch.onnx.export(
    model,
    (x, gate, dyn_rhs),
    "zktorch_fold_probe.onnx",
    input_names=["x", "gate", "dyn_rhs"],
    output_names=["y"],
    opset_version=17,
    do_constant_folding=False,
    dynamic_axes=None,
)
```

### 10.4 如何檢查 zkTorch 是否真的產生這三種 block

若使用 repo 裡的 `inspect_flow`：

```powershell
cd E:\ZK\zk-torch
cargo run --bin inspect_flow
Select-String -Path inspect_flow.log -Pattern "MulBasicBlock|CQLinBasicBlock|MatMulBasicBlock"
```

也可以直接看 lowering 規則：

- `zk-torch/src/layer/matmul.rs`
- `zk-torch/src/layer/mul.rs`
- `zk-torch/src/onnx.rs`

### 10.5 若某個 block 沒出現

#### `CQLinBasicBlock` 沒出現

可能原因：

- ONNX 把固定 linear 匯出成 `Gemm` 而不是 `MatMul`。
- RHS 沒被當成 initializer。
- matrix 太大，不符合 `small_matmul` 條件。

修改方式：

- 不用 `nn.Linear`，改用 `torch.matmul(x, self.w_static)`。
- 確認 `w_static` 是 model parameter，不是 runtime input。
- 降低 hidden dimension。

#### `MatMulBasicBlock` 沒出現

可能原因：

- `dyn_rhs` 被 export 成 constant initializer。

修改方式：

- 把 `dyn_rhs` 放在 `forward()` input。
- 不要把 `dyn_rhs` 放成 `nn.Parameter` 或 buffer。

#### `MulBasicBlock` 沒出現

可能原因：

- 乘法其中一邊是 scalar，導致走 `MulScalarBasicBlock`。
- shape broadcast 走到其他 lowering path。

修改方式：

- 讓 `h` 和 `gate` 都是同 shape non-scalar tensor，例如 `[8,128]`。

---

## 11. 最後一句話

`MulBasicBlock`、`CQLinBasicBlock`、`MatMulBasicBlock` 都是 zkTorch 中可 accumulation 的 block，但它們是三種不同的 accumulator family。

```text
同 family 可以直接 fold。
不同 family 不能直接 fold。
要跨 family fold，必須先設計共同 relation 與 unified accumulator。
```


## 3. 三種 BasicBlock 的 relation、accumulator 與 final decider

以下用 $e(P,Q)$ 表示 pairing；$[1]_1,[1]_2,[\tau^k]_2,[y]_2$ 是 SRS elements；$\mu$ 是 relaxed accumulator 的權重。$E$ 表示 folding 後累積的 cross-term error。

### 3.1 MulBasicBlock

#### Relation

對 $N$ 個元素證明 $c_i=a_ib_i$。插值成 $f,g,h$ 後：

$$
f(X)g(X)-h(X)=t(X)(X^N-1).
$$

#### Accumulator 欄位與語意

| 欄位 | 語意 |
|---|---|
| `Inp0`, `Inp1`, `Out` | $f(X),g(X),h(X)$ 的 blinded $G_1$ commitments |
| `Inp1_2` | $g(X)$ 的 blinded $G_2$ commitment |
| `Tx` | quotient $t(X)$ 的 commitment |
| `C` | 抵銷 commitment blinding factors 的 correction term |
| `Err_G`, `Err_Tx`, `Err_C`, `Err_0_1` | folding 產生的 $G_1/G_T$ cross-term errors |

Prover 內部另保留 `PartC`、`Inp0NoBlind`、`Inp1NoBlind`、`Inp0_r`、`Inp1_r`，只用來更新 `C`，`acc_clean()` 後不交給 verifier。

#### Final decider：2 條式子

$$
\begin{aligned}
&e(Inp0,Inp1_2)e(-\mu Out,[1]_2)e(-\mu Tx,[\tau^N-1]_2)e(-C,[y]_2)\\
&\quad\cdot e(Err_G,[1]_2)e(Err_{Tx},[\tau^N-1]_2)e(Err_C,[y]_2)=E_{0,1},
\end{aligned}
$$

$$
e(Inp1,[1]_2)e(-[1]_1,Inp1_2)=1_{G_T}.
$$

第一式檢查 multiplication quotient；第二式確認 `Inp1` 與 `Inp1_2` 承諾同一個 $g(X)$。

### 3.2 CQLinBasicBlock

#### Relation

證明固定模型矩陣 $M$ 的線性層：

$$
C=AM.
$$

多筆資料先用 challenge $\alpha$ 壓成 `flat_A` 與 `flat_C`，再用 CQLin polynomial identities 驗證矩陣乘法。

#### Accumulator 欄位與語意

| 欄位 | 語意 |
|---|---|
| `flat_A`, `flat_C` | 經 $\alpha$ random linear combination 後的 input/output commitments |
| `A_x` | `flat_A` 的另一種編碼，用於兩種編碼的 evaluation consistency check |
| `M_x_2` | setup 階段建立的固定矩陣 $M$ 的 $G_2$ commitment |
| `Q_x`, `R_x` | $A(X)M(X)=Q(X)(X^{mn}-1)+R(X)$ 的 quotient/remainder commitments |
| `S_x` | $R(X)-flat_C(X)/m=X^nS(X)$ 的 quotient commitment |
| `P_x`, `P_R_x` | `flat_C` 與 $R$ 的 degree-bound shifted commitments |
| `pi`, `pi_1`, `z` | 兩種 input encoding 在 challenge point 取到同一值 $z$ 的 witnesses；`z` 是 $[z]_1$ |
| `C1`～`C6` | 六條 pairing identities 的 blinding correction terms |
| `gamma` chain | $\gamma,\gamma^2,\gamma^4,\ldots,\gamma^n$，共 $\log_2n+1$ 個 $Fr$ |
| `Err_*` | 第 1、5、6 式與 challenge-square relations 的 accumulated errors |

Prover 內部另保留 `part_C1`、`M_x_1`、`A_x_1`、`A_r`、`M_r`，用來合併 blinding，最後不公開。

#### Final decider：6 條 pairing 式＋challenge chain

令 $N$ 為 SRS 支援的最高 index，$b_k=\gamma^n$。為精簡版面，各組 accumulated error 合寫成 $E_i$：

$$
e(A_x,M_{x,2})e(-\mu Q_x,[\tau^{mn}-1]_2)e(-\mu R_x,[1]_2)e(-C1,[y]_2)E_1=1_{G_T},
$$

$$
e(R_x-flat_C/m,[1]_2)e(-S_x,[\tau^n]_2)e(-C2,[y]_2)=1_{G_T},
$$

$$
e(flat_C,[\tau^{N-n}]_2)e(-P_x,[1]_2)e(-C3,[y]_2)=1_{G_T},
$$

$$
e(R_x,[\tau^{N-mn}]_2)e(-P_{R,x},[1]_2)e(-C4,[y]_2)=1_{G_T},
$$

$$
e(\mu(flat_A-z)+b_k\pi,[1]_2)e(-\mu\pi,[\tau]_2)e(-\mu C5,[y]_2)E_5=1_{G_T},
$$

$$
e(\mu(A_x-z)+b_k\pi_1,[1]_2)e(-\mu\pi_1,[\tau^n]_2)e(-\mu C6,[y]_2)E_6=1_{G_T}.
$$

challenge chain 另需滿足 relaxed square relation：

$$
b_i^2-\mu b_{i+1}-E_{8,i}=0.
$$

### 3.3 MatMulBasicBlock

#### Relation

證明一般矩陣乘法：

$$
C_{i,j}=\sum_k A_{i,k}B_{j,k}.
$$

程式用 challenges $\alpha,\beta$ 壓縮 rows/columns，將問題化成「左側 inner product」與「右側 output sum」相等。

#### Accumulator 欄位與語意

| 欄位 | 語意 |
|---|---|
| `Flat_A`, `Flat_B`, `Flat_C` | 由 $\alpha/\beta$ 壓縮後的 input、matrix、output commitments |
| `Flat_B_g2` | `Flat_B` 的 $G_2$ commitment |
| `Left_x` | $L_i=FlatA_i\cdot FlatB_i$ 的 polynomial commitment |
| `Left_Q_x` | $FlatA(X)FlatB(X)-L(X)$ 除以 $X^m-1$ 的 quotient commitment |
| `Left_zero` | $L(0)=\frac1m\sum_iL_i$ 的 constant commitment |
| `Left_zero_div` | $(L(X)-L(0))/X$ 的 commitment |
| `Beta_pow_g2` | $(1,\beta,\beta^2,\ldots)$ 所形成 polynomial 的 $G_2$ commitment |
| `Right_x` | $R_j=FlatC_j\beta^j$ 的 polynomial commitment |
| `Right_Q_x` | $FlatC(X)Beta(X)-R(X)$ 除以 $X^n-1$ 的 quotient commitment |
| `Right_zero_div` | $(R(X)-R(0))/X$ 的 commitment |
| `Corr1`～`Corr4` | 四條 blinded identities 的 correction terms |
| `Err_Q`, `Err_l`, `Err_C`, `Err_Gt` | 第一條乘法 pairing 式的 accumulated cross-term errors |

Prover 內部另保留 `Part_corr1`、`Flat_A_no_blind`、`Flat_B_no_blind`、`Flat_A_r`、`Flat_B_r`，只用於更新 `Corr1`。

#### Final decider：5 條式子

$$
e(Flat_A,Flat_{B,g2})e(-\mu Left_x,[1]_2)e(-\mu Left_{Q,x},[\tau^m-1]_2)e(-Corr1,[y]_2)E_1=1_{G_T},
$$

$$
e(Flat_B,[1]_2)e(-[1]_1,Flat_{B,g2})=1_{G_T},
$$

$$
e(Left_x-Left_{zero},[1]_2)e(-Left_{zero\_div},[\tau]_2)e(-Corr2,[y]_2)=1_{G_T},
$$

$$
e(Flat_C,Beta_{pow,g2})e(-Right_x,[1]_2)e(-Right_{Q,x},[\tau^n-1]_2)e(-Corr3,[y]_2)=1_{G_T},
$$

$$
e\!\left(Right_x-\frac{m}{n}Left_{zero},[1]_2\right)e(-Right_{zero\_div},[\tau]_2)e(-Corr4,[y]_2)=1_{G_T}.
$$

前兩條證明壓縮後的 elementwise products；後三條把兩側總和連起來，得到 matrix inner-product relation。

### 3.4 為什麼三種 block 不能直接 fold

三者雖然都使用 KZG 和 pairing，但同一 index 的欄位沒有共同語意：

```text
Mul.Tx        = elementwise multiplication quotient
CQLin.R_x     = fixed-matrix product remainder
MatMul.Left_x = compressed inner-product polynomial
```

若強行計算 `Mul.Tx + rho * CQLin.R_x`，結果既不是 quotient 也不是 remainder；而且 Mul、CQLin、MatMul 分別需要 2、6、5 組 final pairing checks。因此沒有任何一種現有 `acc_decide()` 能驗證混合後的 accumulator。







