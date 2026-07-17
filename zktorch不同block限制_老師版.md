# ZkTorch 不同 BasicBlock 的 Mira Folding 限制

本文目的：

> 說明 `MulBasicBlock`、`CQLinBasicBlock`、`MatMulBasicBlock` 為什麼可以各自做 Mira-style folding，但目前不能直接彼此混合 folding。


## 1. 兩個 proof 能直接 fold 的條件

兩個 proof 至少要具有：

1. 相同的 algebraic relation
2. 相同的 accumulator 欄位和欄位語意
3. 相同的 final decider equation
4. 相容的 shape、domain 與 SRS range

folding transition 的核心為：

$$
\mathrm{acc}_{new}=
\mathrm{acc}_1+\gamma\,\mathrm{acc}_2,
$$

其中 $\gamma$ 由 Fiat–Shamir transcript 產生。這是逐欄位運算，所以左右兩邊的欄位必須表示同一件事。

---

## 2. 三種 BasicBlock 的差異

| Block | 要證明的運算 | 主要 proof/accumulator layout | 限制 |
|---|---|---|---|
| `MulBasicBlock` | 向量逐點相乘 $c_i=a_ib_i$ | 5 個 public $G_1$、1 個 public $G_2$ | vector length/domain 需一致 |
| `CQLinBasicBlock` | 固定矩陣的線性層 $Y=AM$ | 17 個 public $G_1$、1 個 public $G_2$、$(\log_2n+1)$ 個 public $Fr$ | model shape 需一致 |
| `MatMulBasicBlock` | 一般動態矩陣乘法 $C=AB$ | 14 個 public $G_1$、2 個 public $G_2$ | matrix dimensions layout 需一致 |

### 2.1 Mul

Mul 先把向量插值成 polynomials，證明：

$$
f(X)g(X)-h(X)=t(X)(X^n-1).
$$

公開 accumulator terms 主要是：

```text
G1: Tx, C, Inp0, Inp1, Out
G2: Inp1_2
```

final decider 檢查 multiplication quotient pairing 與 $G_1/G_2$ commitment consistency。

### 2.2 CQLin

CQLin 處理：

$$
Y=AM,
$$

其中 $M$ 是 compile/setup 時固定的矩陣。它使用 CQLin-specific commitments、quotient checks 和 pairing equations，不是單純檢查一條 commitment 加法。

### 2.3 MatMul

MatMul 處理：

$$
C_{i,j}=\sum_k A_{i,k}B_{k,j}.
$$

它需要壓縮 row/column 與 inner-product relation，因此 accumulator 含有 `Left_*`、`Right_*`、`Flat_*` 和兩個 $G_2$ terms，與 Mul 的逐點相乘 layout 不同。

---

# 所有可以 folding 的 block
|BasicBlock | Category |
|-|-|
|Add |ArithmeticOperations|
|Mul| ArithmeticOperations|
|MulConst| ArithmeticOperations|
|MulScalar| ArithmeticOperations|
|Sub| ArithmeticOperations|
|Sum |ArithmeticOperations|
|Eq |BooleanOperations|
|Concat| ShapeOperations|
|Permute |ShapeOperations|
|CQ |Tables|
|CQ2 |Tables|
|CQLin |MatrixMultiplication|
|MatMul |MatrixMultiplication|



