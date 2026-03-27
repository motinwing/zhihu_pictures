# Lightning Indexer

## 简介

DSA 包含一个专门用于产生 KV 重要性评分的模型，称为 闪电索引器（lightning indexer）。输入为专用于重要性评分的<img src="https://www.zhihu.com/equation?tex=%5Cmathbf%7Bq%7D_%7Bt%2Cj%7D%5E%7BI%7D" alt="\mathbf{q}_{t,j}^{I}" class="ee_img tr_noresize" eeimg="1">，<img src="https://www.zhihu.com/equation?tex=%5Cmathbf%7Bk%7D_s%5EI" alt="\mathbf{k}_s^I" class="ee_img tr_noresize" eeimg="1">以及权重参数<img src="https://www.zhihu.com/equation?tex=w_%7Bt%2Cj%7D%5E%7BI%7D" alt="w_{t,j}^{I}" class="ee_img tr_noresize" eeimg="1"> （由<img src="https://www.zhihu.com/equation?tex=%5Cmathbf%7Bc%7D_t%5E%7BKV%7D" alt="\mathbf{c}_t^{KV}" class="ee_img tr_noresize" eeimg="1">经过 mlp 映射而来），上标 I 表示它们都由 Input Hidden <img src="https://www.zhihu.com/equation?tex=%5Cmathbf%7Bh%7D_t" alt="\mathbf{h}_t" class="ee_img tr_noresize" eeimg="1">经 MLP 映射而来（规模比用于做 attention 的对应参数要小很多）。MLA被设计为多个Q头对单个K头的结构，而稀疏选择的对象是K，因此需要对同一个K头下多个Q头的相关性评估结果做规约操作。

计算公式如下：

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/263a7cdaf39fa2e4-DSA_Triton_Repo-image.png)

<img src="https://www.zhihu.com/equation?tex=w_%7Bt%2Cj%7D%5E%7BI%7D" alt="w_{t,j}^{I}" class="ee_img tr_noresize" eeimg="1">的作用是估测 SE（Sum Exp，即 LSE 去掉 log），ReLU 的作用是避免负数的出现。不用 exp 是为了避免 Inf 的出现，不用 safe softmax 是为了避免全局 max 依赖导致二次扫描。

## 算法流程及特点

与 flash_attn 算子的写法非常类似，并且更为简单，因为只需要输出 logit 张量，而非 token vectors 。

算法支持 variable length，实现方式与当前广泛使用的 varlen 实现方式相似。

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/59094b5cc572d5d7-DSA_Triton_Repo-image-1.png)

针对只需输出 logit 这一特性（意味着各个输出值之间没有依赖，都可以同时独立计算），kernel 沿 seqlen_query 以及 seqlen_key 两个维度分 grid 。由于 Lighting Indexer 向量维度和头数均较少，因此 seqlen_query 每个 grid分块中包括若干 Queries 以及它们所有的头。而 Keys 既沿 seqlen_key 维度被分成若干大块，以 external loop 形式运行, 每个大块内部又沿同样的维度被被分成若干小块，以 inner loop 形式迭代运行，这样可以降低因 variable length 模式下每个 batch 长短不一所造成的负载不均问题（简而言之，绝大部分短 batch 已经跑完了，但总有几个非常长的 batch 一直在少数 block 中运行，无法充分利用所有计算资源）。下图描述了这种 tiling 策略的具体细节。

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/c2d310888812ee6a-DSA_Triton_Repo-image-2.png)

流程大致分为三步：

1.  **索引：**

    ![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/c3cdd6cca47dc7c7-DSA_Triton_Repo-image-3.png)

    如所有支持 variable length 特性的 kernel 一样，首先需要从输入中获取当前线程块所需的 KV Cache 载入范围。

    这些范围通常与当前线程块需要处理的 Queries 具有一一对应关系。

    比如，示例图中出现了 [44,50]，[46, 55] 这两组 KV Cache 起始索引，分别对应需要与当前线程块所负责的 2 个 Queries 进行 Attention 内积计算的 Key tokens 的编号范围。

1.  **载入：**

    ![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/c3cdd6cca47dc7c7-DSA_Triton_Repo-image-4.png)

    载入需要综合计算索引范围，对于过长的载入区间，每个线程块只载入本块所需长度范围（TK）内的 Key tokens 即可。

    比如，示例图中的两个 Queries 需要合并载入从编号 44 至编号 55 之间的 10 个 Key tokens，但 (TK=8) < 10，因此整段 Key tokens 被分割为 [44, 53]，[53, 55] 两个部分，分别由 thread block 1 和 thread block 2 载入。

1.  **计算：**

    ![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/0fa67476440f068c-DSA_Triton_Repo-image-5.png)

    Query tokens 与 Key tokens 间的点积计算范围与载入范围一致，但后续输出过程需要加入根据各种边界条件调制好的 mask，以防止计算越界。

    比如，示例图中 thread block 1 的计算结果中，Q_1 对应的计算结果输出应满足 [44, 50] 的原始索引范围，而Q_2 对应的计算结果输出则应满足 [46, 53] 的原始起始索引与 thread block 限制载入范围 TK。

## 代码

### 分块及维度命名：

**解释：**

代码中，TK表示Key维度在external loop层面下的分块大小，BK表示Key维度在inner loop层面下的分块大小，BQ表示Query维度在external loop层面下的分块大小，CU代表指示变长序列起始位置的数组大小。

**源代码：**

```yaml
    Q: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    TK: tl.constexpr, # tiling K
    D: tl.constexpr,
    CU: tl.constexpr, # varlen batch size
    BQ: tl.constexpr,
    BK: tl.constexpr, # block K
```

### 变长序列：

**解释：**

1.  `bos_vec, eos_vec = tl.load(`
    `cu_bg_seqlens + offs_cu, mask_cu, 1000000000`
    `) + i_k * TK, tl.load(`
    `cu_ed_seqlens + offs_cu, mask_cu, -1000000000`
    `) # [BQ]`

载入当前线程块所负责的queries的序列长度上下界参数，，同时结合tiling边界修正上界参数

-   `eos_vec = tl.minimum(eos_vec, bos_vec + (i_k + 1) * TK)`

结合tiling边界分割出本线程块中各queries需要载入的下界参数

-   `bos, eos = max(bos_vec.min(0), 0), min(eos_vec.max(0), K)`

计算本线程块一次性载入所有 key tokens 所需的上下界。

以上三步完成如下图所示任务：

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/0b23df67d873ae90-DSA_Triton_Repo-image-6.png)

-   `CK = eos - bos`
    `if CK > 0:`

如果本线程块没有需要载入的Key tokens，则直接结束，不进行后续计算。

**源代码：**

```python
    offs_cu = tl.arange(0, BQ) + i_sh * BQ
    mask_cu = offs_cu < CU
    bos_vec, eos_vec = tl.load(
        cu_bg_seqlens + offs_cu, mask_cu, 1000000000
    ) + i_k * TK, tl.load(
        cu_ed_seqlens + offs_cu, mask_cu, -1000000000
    )  # [BQ]
    eos_vec = tl.minimum(eos_vec, bos_vec + (i_k + 1) * TK)
    bos, eos = max(bos_vec.min(0), 0), min(eos_vec.max(0), K)
    CK = eos - bos
    if CK > 0:
        ...
```

### **完整代码：**

```python
def triton_lighting_indexer_k_tiled(
    q_index,
    k_index,
    cu_bg_seqlens,
    cu_ed_seqlens,
    weights,
    logits,
    stride_qh,
    stride_qd,
    stride_kn,
    stride_kd,
    stride_wh,
    stride_lm,
    stride_ln,
    Q: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    TK: tl.constexpr, # tiling K
    D: tl.constexpr,
    CU: tl.constexpr,
    BQ: tl.constexpr,
    BK: tl.constexpr, # block K
):
    i_sh, i_k = tl.program_id(0), tl.program_id(1)

    offs_cu = tl.arange(0, BQ) + i_sh * BQ
    mask_cu = offs_cu < CU
    bos_vec, eos_vec = tl.load(
        cu_bg_seqlens + offs_cu, mask_cu, 1000000000
    ) + i_k * TK, tl.load(
        cu_ed_seqlens + offs_cu, mask_cu, -1000000000
    )  # [BQ]
    eos_vec = tl.minimum(eos_vec, bos_vec + (i_k + 1) * TK)
    bos, eos = max(bos_vec.min(0), 0), min(eos_vec.max(0), K)
    CK = eos - bos
    if CK > 0:
        q_base = q_index
        k_base = k_index + bos * stride_kn
        w_base = weights
        o_base = logits + bos * stride_ln
        offs_bq = tl.arange(0, BQ * H) + i_sh * (BQ * H)
        offs_boq = tl.arange(0, BQ) + i_sh * BQ
        offs_d = tl.arange(0, D)
        offs_w = offs_bq
        mask_bq = offs_bq < Q * H
        mask_d = offs_d < D
        mask_boq = offs_boq < Q

        q_ptr = q_base + offs_bq[:, None] * stride_qh + offs_d[None, :] * stride_qd
        q_msk = mask_bq[:, None] & mask_d[None, :]
        q_blk = tl.load(q_ptr, q_msk, 0.0).to(tl.float16)  # [BQ*H, D]

        w_ptr = w_base + offs_w * stride_wh
        w_msk = mask_bq
        w_blk = tl.load(w_ptr, w_msk, 0.0).to(tl.float16)  # [BQ*H]

        CK = tl.cdiv(CK, BK)
        for ck in range(CK, warp_specialize=True):
            offs_bk = ck * BK + tl.arange(0, BK)
            mask_bk = bos + offs_bk < eos
            k_ptr = k_base + offs_d[:, None] * stride_kd + offs_bk[None, :] * stride_kn
            k_msk = mask_d[:, None] & mask_bk[None, :]
            k_blk = tl.load(k_ptr, k_msk, 0.0).to(tl.float16)
            acc = tl.dot(q_blk, k_blk, out_dtype=tl.float16)  # [BQ*H, BK]
            acc = tl.maximum(acc, 0.0) * w_blk[:, None]
            out_blk = acc.trans().reshape(BK, BQ, H).sum(-1).trans()  # [BQ, BK]
            out_ptr = (
                o_base + offs_boq[:, None] * stride_lm + offs_bk[None, :] * stride_ln
            )
            out_msk = (
                mask_boq[:, None]
                & mask_bk[None, :]
                & (bos_vec[:, None] <= offs_bk[None, :] + bos)
                & (eos_vec[:, None] > offs_bk[None, :] + bos)
            )
            tl.store(out_ptr, out_blk.to(tl.float16), out_msk)

```

# Top-k

## **简介**

top_k 的实现比较复杂，考虑到 fp32 数据比特位较少的特性（可以用 256 个桶，一次处理 8 个比特位）以及 softmax 输出值的长尾分布特性（比如前 10% 的 score 占据了 90% 的注意力），采用桶排序进行筛选是高效的办法。

## 算法流程及特点

简洁起见，假设输入仅为 fp8 数据，一共设置16个桶（4位）。topk 算法步骤如下：

1.  **保序变换：**

    浮点数无法直接按位分割做分桶，因为其二进制码不保序，会导致负数（最高位为1）被分到比正数（最高位为0）更靠后的桶（因为1xxx > 0xxx），从而使负数比正数优先入桶，因此需要通过保序映射将float变换成符合大小顺序的 uint 数据，保序变换的数学定义如下，a, b 是原浮点数，f 是变换函数：

<img src="https://www.zhihu.com/equation?tex=a%20%5Cgt%20b%20%5CRightarrow%20f%28a%29%5Cgtf%28b%29%5C%5C" alt="a \gt b \Rightarrow f(a)\gtf(b)\\" class="ee_img tr_noresize" eeimg="1">

直接将 float 二进制编码解释为 uint 会破坏其本来的大小关系，对于float8，需要在数轴上对负数编码顺序做扭转，同时需要将正数整体平移以保证任何正数的编码都大于负数。下图展示了保序映射下，由float8产生的三种编码形式的数据（original value，converted int8, orightal code）在数轴上的分布及顺序变化关系：

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/6d61655568a9a681-DSA_Triton_Repo-image-7.png)

-   **分桶：**

    首先对所有 input 做一遍扫描，转化为 uint8 后取高 4 位做直方图统计（工程上实际上是将 fp32 转型为 fp16 再映射为 uint16, 并且第一次分桶仅取高 8 位做为哈希码，这样可以使第一轮分桶尽量均匀，保证下一轮分桶时候选值尽可能少）。

    然后将直方图做后缀和处理，找到满足 `histogram_suffix[i+1] <= k < histogram_suffix[i]` 的唯一 i 作为阈值 threshold。（如图中，6>topk=5>4，所以suffix值为6，即编号为5的桶，是阈值桶，因此5是阈值）

    算法示意图如下：

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/bcb7a6d142e2a81e-DSA_Triton_Repo-image-8.png)

-   **筛选：**

    再次扫描 input ，同样的方式转换为 uint8 并取高 4 位，将其与阈值做比较，大于阈值的存入 topk idx （即输出数组），等于阈值的存入 smem 留待下一次循环进一步筛选。

    ![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/55ea3ba9335c863c-DSA_Triton_Repo-image-9.png)

-   **循环：**

如此循环直至 topk 数组被填满，对于 fp32，使用用 256 个桶（8位），最多循环4次即可筛出所有 topk。（此时直接用fp32形式的候选值做分桶即可，第一轮分桶足以保证后续的循环分桶的候选值数量远小于原始输入数据规模）

## 代码

### 保序映射函数：

**关键代码及解释：**

1.  `bits_uint = tl.where(x < 0, ~bits_uint & (0xFFFF), bits_uint | (0x8000))`

对于负数，将其取反，这是因为浮点数的指数位和尾数位都采用原码表示，导致其无符号二进制编码大小与实际大小相反。对于正数，将其同`0x8000`做按位与运算，保证转换后正数大于负数。如对 float8 做`x = x<0 ? ~x : (x | 0x80)`则可以使产生的 uint8 数组保持对应 float 数组的大小关系。示意图如下：

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/c0372abf2024bcf8-DSA_Triton_Repo-image-10.png)

**源代码：**

```python
@triton.jit
def convert_to_uint16(x):
    hval = x.cast(dtype=tl.float16)
    bits_uint = hval.cast(dtype=tl.uint16, bitcast=True)  # Equivalent to reinterpret
    bits_uint = tl.where(x < 0, ~bits_uint & (0xFFFF), bits_uint | (0x8000))
    return bits_uint >> 8

@triton.jit
def convert_to_uint32(x):
    bits_uint = x.cast(dtype=tl.uint32, bitcast=True)
    bits_uint = tl.where(
        x < 0,
        ~bits_uint & tl.cast((0xFFFFFFFF), tl.uint32, bitcast=True),
        bits_uint | tl.cast((0x80000000), tl.uint32, bitcast=True),
    )
    return bits_uint

```

### 主核函数定义：

**关键代码及解释：**

1.  `s_input_ids, # Data indices to be filtered in the next round`

这部分存储空间本应声明在share mem中，但triton缺乏对share mem的精细操作手段，因此只能借助global mem实现。这一定程度上拖慢了算子的整体效率。

-   `BS: tl.constexpr, # block size of S`
    `BSS: tl.constexpr, # block size of SMEM_INPUT`

由于第一轮分桶是全局扫描，而后续的分桶处理规模远小于第一次，因此采用不同的分块大小能够降低padding带来的效率损失。

**源代码：**

```yaml
@triton.jit
def kernel_bucket_sort_topk(  # grid(B, BS)
    inputs,  # (B, S) Note: no H because MLA is based on MQA and MHA, not GQA
    indices,  # (B, K) topk index array
    s_input_ids,  # Data indices to be filtered in the next round
    starts,  # for variable length
    ends,  # for variable length
    S: tl.constexpr,  # sequence length
    K: tl.constexpr,  # k of topk
    HISTOGRAM_SIZE: tl.constexpr,
    SMEM_INPUT_SIZE: tl.constexpr,  # to save candidates of next loop
    BS: tl.constexpr,  # block size of S
    BSS: tl.constexpr,  # block size of SMEM_INPUT
):
```

### 初始化：

**关键代码及解释：**

1.  `s_histogram = tl.zeros([HISTOGRAM_SIZE], dtype=tl.int32)`

histogram是声明在kernel内部的。这得益于triton的.histogram()方法，可以直接用于统计tensor内元素的分布。

**源代码：**

```python
    # Get thread block id
    i_b = tl.program_id(0)

    # Block base pointer definitions
    s_base = inputs + i_b * S
    indices_base = indices + i_b * K
    s_input_ids_base = s_input_ids + i_b * SMEM_INPUT_SIZE

    # Histogram initialization
    s_histogram = tl.zeros([HISTOGRAM_SIZE], dtype=tl.int32)

    # Support variable length
    l_start_idx = tl.load(starts + i_b).to(tl.int32)
    l_end_idx = tl.load(ends + i_b).to(tl.int32)

    # Record how many positions remain to fill the topk array
    l_new_topk = K

```

### 分桶（直方图统计）+后缀和

**关键代码及解释：**

1.  `inval_int16 = convert_to_uint16(input)`

调用保序映射函数，将float32转化为float16，然后再转化为uint16并取出前8位。也就是符号位+指数位部分。

这里可以注意到，前8位包括float16的符号位（1位）+指数位（5位）+尾数前2位，可以迅速准确地概括每个值的大小范围，在第一次分桶时就能产生更均匀的统计分布。如果直接采用float32，前8位只包含符号位和部分指数位，考虑到softmax输出值绝大部分具有相似的量级（长尾分布），第一轮分桶会导致更集中的分布，对后续分桶的效率产生消极影响。

第一轮分桶以float16形式完成，目的是使数据尽可能均匀地分布在histogram上，避免数据分布过于集中导致的效率下降以及下一轮分桶候选区溢出（s_input_ids）。

-   `s_histogram += inval_int16.to(tl.int32).histogram(HISTOGRAM_SIZE)`

得益于triton提供的`histogram`方法，我们可以迅速地在kernel内完成统计。

-   `s_histogram = s_histogram.cumsum(0, reverse=True)`

求后缀和以获取本轮分桶阈值。

**源代码：**

```python
    TS = tl.cdiv(S, BS)
    for s in range(TS):
        input_idx = s * BS + tl.arange(0, BS)
        input_mask = (
            (input_idx < l_end_idx) & (input_idx >= l_start_idx) & (input_idx < S)
        )
        input = tl.load(s_base + input_idx, input_mask, other=float("-inf")).to(
            tl.float32
        )
        inval_int16 = convert_to_uint16(input)
        s_histogram += inval_int16.to(tl.int32).histogram(HISTOGRAM_SIZE)

    s_histogram = s_histogram.cumsum(0, reverse=True)  # Suffix sum
```

### 获取 threshold bin 索引：

**关键代码及解释：**

接下来的任务是根据已经获得的histogram_suffix数组，计算本轮筛选的treshold。

对于同时支持线程级编程的DSL，完成这部分只需：

```plain&#x20;text
if (s_histogram[i] > l_new_topk and s_histogram[i+1] <= l_new_topk) or mv_idx[i] == 0:
    l_threshold_bin_id = i
```

由于triton既不支持线程级编程，也不支持对kernel内部的tensor做元素级访存，我们只能通过tensor级操作实现相似的功能。该部分的处理流程示意图如下：

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/0ad432f8ab3771fa-DSA_Triton_Repo-image-11.png)

1.  `mv_idx = ( tl.arange(1, HISTOGRAM_SIZE + 1) % HISTOGRAM_SIZE ) # Construct offset index matrix cond = ... s_histogram.gather(mv_idx, 0) ...`

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/c6d425a8a66c83f2-DSA_Triton_Repo-image-12.png)

这段代码构造了一个让tensor整体向左移动一个单元的tensor位移索引矩阵。配合tl.gather可以实现对任意目标张量的移位操作。

-   `cond = (s_histogram > l_new_topk) & ( (s_histogram.gather(mv_idx, 0) <= l_new_topk) | (mv_idx == 0) )`

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/61c48f8cbe73cd70-DSA_Triton_Repo-image-13.png)

triton 不支持 kernel 内部张量的随机访存，因此并未提供如 `a[i]` 这样的访存手段，我们只能通过对张量整体操作来间接达到目的。

-   `l_threshold_bin_id = cond.argmax(0)`

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/ec0b1eb7c83eeb46-DSA_Triton_Repo-image-14.png)

上一步与这一步操作起到的作用等价于：

`if (s_histogram[i] > l_new_topk and s_histogram[i+1] <= l_new_topk) or mv_idx[i] == 0:`
`l_threshold_bin_id = i`

-   `l_new_topk -= tl.where(`
    `tl.arange(0, HISTOGRAM_SIZE) == l_threshold_bin_id + 1, s_histogram, 0`
    `).max(0)`

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/085c822fccc0f802-DSA_Triton_Repo-image-15.png)

上一轮剩余topk - 本轮筛出的topk数据总数 = 下一轮剩余topk

**源代码：**

```plain&#x20;text
    mv_idx = (
        tl.arange(1, HISTOGRAM_SIZE + 1) % HISTOGRAM_SIZE
    )  # Construct offset index matrix

    cond = (s_histogram > l_new_topk) & (
        (s_histogram.gather(mv_idx, 0) <= l_new_topk) | (mv_idx == 0)
    )
    l_threshold_bin_id = cond.argmax(0)

    l_new_topk -= tl.where(
        tl.arange(0, HISTOGRAM_SIZE) == l_threshold_bin_id + 1, s_histogram, 0
    ).max(0)

```

### 筛选+保存：

**关键代码及解释：**

1.  `concat_mask = tl.cat(over_thre, eq_thre, True)`
    `concat_input = tl.cat(input_idx, input_idx, True)`
    `concat_pointer_matrix = tl.cat(`
    `indices_base + sum + topk_idx - 1,`
    `s_input_ids_base + thre_bin_sum + thre_bin_idx - 1,`
    `True,`
    `)`
    `tl.store(concat_pointer_matrix, concat_input, mask=concat_mask)`

采用拼接后再保存的方式可以更好地利用 triton 自动布局优化，提高并发效率。

**源代码：**

```python
    sum = 0
    thre_bin_sum = 0
    for s in range(TS):
        input_idx = s * BS + tl.arange(0, BS)
        input_mask = (
            (input_idx < l_end_idx) & (input_idx >= l_start_idx) & (input_idx < S)
        )
        input = tl.load(s_base + input_idx, input_mask, other=float("-inf")).to(
            tl.float32
        )
        inval_int16 = convert_to_uint16(input)
        # inval_int16 = tl.where(input_mask, inval_int16, 0)
        # This method would slow down the speed, so using other=float("-inf") saves time.

        over_thre = inval_int16.to(tl.int32) > l_threshold_bin_id
        cur_sum = over_thre.to(tl.int32).sum(-1)

        eq_thre = inval_int16.to(tl.int32) == l_threshold_bin_id
        thre_bin_cur_sum = eq_thre.to(tl.int32).sum(-1)

        topk_idx = over_thre.to(tl.int32).cumsum(-1)
        thre_bin_idx = eq_thre.to(tl.int32).cumsum(-1)

        concat_mask = tl.cat(over_thre, eq_thre, True)
        concat_input = tl.cat(input_idx, input_idx, True)
        concat_pointer_matrix = tl.cat(
            indices_base + sum + topk_idx - 1,
            s_input_ids_base + thre_bin_sum + thre_bin_idx - 1,
            True,
        )
        tl.store(concat_pointer_matrix, concat_input, mask=concat_mask)

        thre_bin_sum += thre_bin_cur_sum
        sum += cur_sum
```

### 移位+循环：

**关键代码及解释：**

1.  `padding_num = 0.0 if round else float("-inf")`

这样设计是为了让padding值每一轮都被分到最小的桶（即`histogram[0]`），以免它们出现在候选集合甚至输出集合中。

`0xFFFFFFFF`似乎是好的padding值，但`0xFFFFFFFF`会被识别为NaN且NaN>0，因此`convert_to_uint32(0xFFFFFFFF)`不等于`0x00000000`而仍然等于`0xFFFFFFFF`，这会导致每轮分桶都有padding值占据最大的位置（即`histogram[255]`）从而比所有输入更早被分入输出集，并且其溢出索引值可能会导致非法访存。

`0.0`似乎是好的padding值，但`0x00000000`会被转换为`0x80000000`，会导致第一轮分桶时出现相同的错误。

`-inf`看似是理想的padding值，但`-inf`的二进制编码为`0xFFFFE000`，`convert_to_uint32(-inf)=0x00001FFF`这意味着最后一轮分桶时，padding值的histogram哈希码为`0xFF = 255`，错误依然没有消除。

但是`-inf`在第一轮分桶时能够正确起效，而0.0则能够在之后的三轮分桶中正确起效，因此`padding_num = 0.0 if round else float("-inf")`成为了避免这一错误非常有效的方法。它可以保证padding值在任何一轮分桶中都不会处于输入值前面。

需要注意的是：

`inval_int32 = tl.where(input_mask, inval_int32, 0)`也是一种有效的办法，但它引入了多余的`tl.where`，会造成一定的性能损失。

-   `convert_to_uint32(s_input) >> (24 - round * 8)`

在经过之前的float16全局扫描分桶后，仅扫描候选区`s_input_ids`中索引所指向的数据。此时候选数据规模远小于原始数据规模，因此可以以较低的计算代价在float32全精度条件下对候选数据进行多轮分桶，每轮分桶取float32中的8位做哈希码，并用`tl.histogram()`统计。

-   `concat_pointer_matrix = tl.cat(`
    `indices_base + sum + topk_idx - 1,`
    `s_input_ids_base + thre_bin_sum + thre_bin_idx - 1,`
    `True,`
    `)`

从`s_input_ids`取出的数据经过处理后由直接存回`s_input_ids`，这样比双buffer的方式更快。

实际测试中发现这样并不会造成访问冲突，因为每轮分桶只进行一遍扫描，并且需要存入的数据数量一定小于读取数据的数量。可以避免任何一个地址在被读取之前就存入新的候选数据。

（这一点存疑，测试中没有发现明显错误，理论上讲多warp并发可能会造成访问冲突，因为不同warp的访存进度不一定同步，可能是triton对访存次序做了自动同步。）

**源代码：**

```python
    round = 0
    # print("l_new_topk:", l_new_topk)
    while round < 4 and l_new_topk > 0:
        ss = tl.cdiv(thre_bin_sum, BSS)
        s_histogram = tl.zeros([HISTOGRAM_SIZE], dtype=tl.int32)
        padding_num = 0.0 if round else float("-inf")
        # When round == 0, if the padding value is set to 0.0, the following problem occurs:
        #
        # 0.0 = 0x00000000, inval_int32(0x|00|000000, round=0) = 0x80
        # This causes the padding bucket to be larger than negative candidates,
        #  thus being prioritized and assigned to the next bucket
        #  or even directly into the topk sequence.
        #
        # However, if the padding value is set to "-inf":
        # float("-inf") = 0xFFFFE000, inval_int32(0x|FF|FFE000, round=0) = 0x00
        # This ensures the padding value is placed in the smallest bin,
        #  not affecting the sorting of all normal candidate numbers before it.
        #
        # But when round > 0, if the padding value remains "-inf", the following problem occurs:
        # float("-inf") = 0xFFFFE000, inval_int32(0xFFFFE0|00|, round=3) = 0xFF
        # This causes the padding bucket to be larger than all values,
        # thus preferentially entering the topk sequence and causing errors.
        # Therefore, the padding value should be set to 0.0
        for s in range(ss):
            s_input_idx = s * BSS + tl.arange(0, BSS)
            s_input_idx_mask = s_input_idx < thre_bin_sum
            input_idx = tl.load(
                s_input_ids_base + s_input_idx, s_input_idx_mask, other=-1
            )
            s_input_mask = s_input_idx_mask
            s_input = tl.load(s_base + input_idx, s_input_mask, other=padding_num).to(
                tl.float32
            )
            inval_int32 = (
                convert_to_uint32(s_input) >> (24 - round * 8)
            ) & 0xFF  # Ensure all bits except the last eight are zero
            s_histogram += inval_int32.to(tl.int32).histogram(HISTOGRAM_SIZE)
        s_histogram = s_histogram.cumsum(0, reverse=True)  # Suffix sum
        mv_idx = (
            tl.arange(1, HISTOGRAM_SIZE + 1) % HISTOGRAM_SIZE
        )  # Construct offset index matrix
        cond = (s_histogram > l_new_topk) & (
            (s_histogram.gather(mv_idx, 0) <= l_new_topk) | (mv_idx == 0)
        )
        l_threshold_bin_id = cond.argmax(0)
        l_new_topk -= tl.where(
            tl.arange(0, HISTOGRAM_SIZE) == l_threshold_bin_id + 1, s_histogram, 0
        ).max(0)
        thre_bin_sum, old_thre_bin_sum = 0, thre_bin_sum

        for s in range(ss):
            s_input_idx = s * BSS + tl.arange(0, BSS)
            s_input_idx_mask = s_input_idx < old_thre_bin_sum
            input_idx = tl.load(
                s_input_ids_base + s_input_idx, s_input_idx_mask, other=-1
            )
            s_input_mask = s_input_idx_mask
            s_input = tl.load(s_base + input_idx, s_input_mask, other=padding_num).to(
                tl.float32
            )
            inval_int32 = (convert_to_uint32(s_input) >> (24 - round * 8)) & 0xFF

            over_thre = inval_int32.to(tl.int32) > l_threshold_bin_id
            cur_sum = over_thre.to(tl.int32).sum(-1)
            eq_thre = inval_int32.to(tl.int32) == l_threshold_bin_id
            thre_bin_cur_sum = eq_thre.to(tl.int32).sum(-1)

            topk_idx = over_thre.to(tl.int32).cumsum(-1)
            thre_bin_idx = eq_thre.to(tl.int32).cumsum(-1)

            concat_mask = tl.cat(over_thre, eq_thre, True)
            concat_input = tl.cat(input_idx, input_idx, True)
            concat_pointer_matrix = tl.cat(
                indices_base + sum + topk_idx - 1,
                s_input_ids_base + thre_bin_sum + thre_bin_idx - 1,
                True,
            )

            tl.store(concat_pointer_matrix, concat_input, mask=concat_mask)

            thre_bin_sum += thre_bin_cur_sum
            sum += cur_sum

        round += 1
```

### 等值处理：

**关键代码及解释：**

1.  `if l_new_topk > 0:`

当所有分桶流程结束时，如果仍未集齐所有topk，则可以确定候选集中存在多个等值候选数据，在候选集中从前往后依次选取足够的数据存入输出集，这样可以避免选到padding值。

**源代码：**

```plain&#x20;text
    if l_new_topk > 0:
        ss = tl.cdiv(l_new_topk, BSS)
        for s in range(ss):
            s_input_idx = s * BSS + tl.arange(0, BSS)
            s_input_idx_mask = s_input_idx < l_new_topk
            input_idx = tl.load(
                s_input_ids_base + s_input_idx, s_input_idx_mask, other=-1
            )
            s_input_mask = s_input_idx_mask
            tl.store(
                indices_base + sum + tl.arange(0, BSS), input_idx, mask=s_input_mask
            )
            sum += BSS
```

### 完整代码：

```python
import torch
import triton
import triton.language as tl

@triton.jit
def convert_to_uint16(x):
    hval = x.cast(dtype=tl.float16)
    bits_uint = hval.cast(dtype=tl.uint16, bitcast=True)  # Equivalent to reinterpret
    bits_uint = tl.where(x < 0, ~bits_uint & (0xFFFF), bits_uint | (0x8000))
    return bits_uint >> 8

@triton.jit
def convert_to_uint32(x):
    bits_uint = x.cast(dtype=tl.uint32, bitcast=True)
    bits_uint = tl.where(
        x < 0,
        ~bits_uint & tl.cast((0xFFFFFFFF), tl.uint32, bitcast=True),
        bits_uint | tl.cast((0x80000000), tl.uint32, bitcast=True),
    )
    return bits_uint

@triton.autotune(
    configs=[
        triton.Config({"BS": 32, "BSS": 32}, num_stages=1, num_warps=1),
        triton.Config({"BS": 64, "BSS": 32}, num_stages=1, num_warps=1),
        triton.Config({"BS": 128, "BSS": 32}, num_stages=2, num_warps=1),
        triton.Config({"BS": 256, "BSS": 32}, num_stages=2, num_warps=2),
        triton.Config({"BS": 512, "BSS": 64}, num_stages=2, num_warps=2),
        triton.Config({"BS": 1024, "BSS": 256}, num_stages=2, num_warps=2),
        triton.Config({"BS": 2048, "BSS": 256}, num_stages=2, num_warps=4),
        triton.Config({"BS": 4096, "BSS": 512}, num_stages=3, num_warps=4),
        triton.Config({"BS": 8192, "BSS": 512}, num_stages=3, num_warps=8),
        triton.Config({"BS": 8192, "BSS": 1024}, num_stages=3, num_warps=8),
    ],
    key=["S", "K"],
)
@triton.jit
def kernel_bucket_sort_topk(  # grid(B, BS)
    inputs,  # (B, S) Note: no H because MLA is based on MQA and MHA, not GQA
    indices,  # (B, K) topk index array
    s_input_ids,  # Data indices to be filtered in the next round
    starts,  # for variable length
    ends,  # for variable length
    S: tl.constexpr,  # sequence length
    K: tl.constexpr,  # k of topk
    HISTOGRAM_SIZE: tl.constexpr,
    SMEM_INPUT_SIZE: tl.constexpr,  # to save candidates of next loop
    BS: tl.constexpr,  # block size of S
    BSS: tl.constexpr,  # block size of SMEM_INPUT
):
    # Get thread block id
    i_b = tl.program_id(0)

    # Block base pointer definitions
    s_base = inputs + i_b * S
    indices_base = indices + i_b * K
    s_input_ids_base = s_input_ids + i_b * SMEM_INPUT_SIZE

    # Histogram initialization
    s_histogram = tl.zeros([HISTOGRAM_SIZE], dtype=tl.int32)

    # Support variable length
    l_start_idx = tl.load(starts + i_b).to(tl.int32)
    l_end_idx = tl.load(ends + i_b).to(tl.int32)

    # Record how many positions remain to fill the topk array
    l_new_topk = K

    TS = tl.cdiv(S, BS)
    for s in range(TS):
        input_idx = s * BS + tl.arange(0, BS)
        input_mask = (
            (input_idx < l_end_idx) & (input_idx >= l_start_idx) & (input_idx < S)
        )
        input = tl.load(s_base + input_idx, input_mask, other=float("-inf")).to(
            tl.float32
        )
        inval_int16 = convert_to_uint16(input)
        s_histogram += inval_int16.to(tl.int32).histogram(HISTOGRAM_SIZE)

    s_histogram = s_histogram.cumsum(0, reverse=True)  # Suffix sum

    mv_idx = (
        tl.arange(1, HISTOGRAM_SIZE + 1) % HISTOGRAM_SIZE
    )  # Construct offset index matrix

    cond = (s_histogram > l_new_topk) & (
        (s_histogram.gather(mv_idx, 0) <= l_new_topk) | (mv_idx == 0)
    )
    l_threshold_bin_id = cond.argmax(0)

    l_new_topk -= tl.where(
        tl.arange(0, HISTOGRAM_SIZE) == l_threshold_bin_id + 1, s_histogram, 0
    ).max(0)
    sum = 0
    thre_bin_sum = 0
    for s in range(TS):
        input_idx = s * BS + tl.arange(0, BS)
        input_mask = (
            (input_idx < l_end_idx) & (input_idx >= l_start_idx) & (input_idx < S)
        )
        input = tl.load(s_base + input_idx, input_mask, other=float("-inf")).to(
            tl.float32
        )
        inval_int16 = convert_to_uint16(input)
        # inval_int16 = tl.where(input_mask, inval_int16, 0)
        # This method would slow down the speed, so using other=float("-inf") saves time.

        over_thre = inval_int16.to(tl.int32) > l_threshold_bin_id
        cur_sum = over_thre.to(tl.int32).sum(-1)

        eq_thre = inval_int16.to(tl.int32) == l_threshold_bin_id
        thre_bin_cur_sum = eq_thre.to(tl.int32).sum(-1)

        topk_idx = over_thre.to(tl.int32).cumsum(-1)
        thre_bin_idx = eq_thre.to(tl.int32).cumsum(-1)

        concat_mask = tl.cat(over_thre, eq_thre, True)
        concat_input = tl.cat(input_idx, input_idx, True)
        concat_pointer_matrix = tl.cat(
            indices_base + sum + topk_idx - 1,
            s_input_ids_base + thre_bin_sum + thre_bin_idx - 1,
            True,
        )
        tl.store(concat_pointer_matrix, concat_input, mask=concat_mask)

        thre_bin_sum += thre_bin_cur_sum
        sum += cur_sum

    round = 0
    # print("l_new_topk:", l_new_topk)
    while round < 4 and l_new_topk > 0:
        ss = tl.cdiv(thre_bin_sum, BSS)
        s_histogram = tl.zeros([HISTOGRAM_SIZE], dtype=tl.int32)
        padding_num = 0.0 if round else float("-inf")
        # When round == 0, if the padding value is set to 0.0, the following problem occurs:
        #
        # 0.0 = 0x00000000, inval_int32(0x|00|000000, round=0) = 0x80
        # This causes the padding bucket to be larger than negative candidates,
        #  thus being prioritized and assigned to the next bucket
        #  or even directly into the topk sequence.
        #
        # However, if the padding value is set to "-inf":
        # float("-inf") = 0xFFFFE000, inval_int32(0x|FF|FFE000, round=0) = 0x00
        # This ensures the padding value is placed in the smallest bin,
        #  not affecting the sorting of all normal candidate numbers before it.
        #
        # But when round > 0, if the padding value remains "-inf", the following problem occurs:
        # float("-inf") = 0xFFFFE000, inval_int32(0xFFFFE0|00|, round=3) = 0xFF
        # This causes the padding bucket to be larger than all values,
        # thus preferentially entering the topk sequence and causing errors.
        # Therefore, the padding value should be set to 0.0
        for s in range(ss):
            s_input_idx = s * BSS + tl.arange(0, BSS)
            s_input_idx_mask = s_input_idx < thre_bin_sum
            input_idx = tl.load(
                s_input_ids_base + s_input_idx, s_input_idx_mask, other=-1
            )
            s_input_mask = s_input_idx_mask
            s_input = tl.load(s_base + input_idx, s_input_mask, other=padding_num).to(
                tl.float32
            )
            inval_int32 = (
                convert_to_uint32(s_input) >> (24 - round * 8)
            ) & 0xFF  # Ensure all bits except the last eight are zero
            s_histogram += inval_int32.to(tl.int32).histogram(HISTOGRAM_SIZE)
        s_histogram = s_histogram.cumsum(0, reverse=True)  # Suffix sum
        mv_idx = (
            tl.arange(1, HISTOGRAM_SIZE + 1) % HISTOGRAM_SIZE
        )  # Construct offset index matrix
        cond = (s_histogram > l_new_topk) & (
            (s_histogram.gather(mv_idx, 0) <= l_new_topk) | (mv_idx == 0)
        )
        l_threshold_bin_id = cond.argmax(0)
        l_new_topk -= tl.where(
            tl.arange(0, HISTOGRAM_SIZE) == l_threshold_bin_id + 1, s_histogram, 0
        ).max(0)
        thre_bin_sum, old_thre_bin_sum = 0, thre_bin_sum

        for s in range(ss):
            s_input_idx = s * BSS + tl.arange(0, BSS)
            s_input_idx_mask = s_input_idx < old_thre_bin_sum
            input_idx = tl.load(
                s_input_ids_base + s_input_idx, s_input_idx_mask, other=-1
            )
            s_input_mask = s_input_idx_mask
            s_input = tl.load(s_base + input_idx, s_input_mask, other=padding_num).to(
                tl.float32
            )
            inval_int32 = (convert_to_uint32(s_input) >> (24 - round * 8)) & 0xFF

            over_thre = inval_int32.to(tl.int32) > l_threshold_bin_id
            cur_sum = over_thre.to(tl.int32).sum(-1)
            eq_thre = inval_int32.to(tl.int32) == l_threshold_bin_id
            thre_bin_cur_sum = eq_thre.to(tl.int32).sum(-1)

            topk_idx = over_thre.to(tl.int32).cumsum(-1)
            thre_bin_idx = eq_thre.to(tl.int32).cumsum(-1)

            concat_mask = tl.cat(over_thre, eq_thre, True)
            concat_input = tl.cat(input_idx, input_idx, True)
            concat_pointer_matrix = tl.cat(
                indices_base + sum + topk_idx - 1,
                s_input_ids_base + thre_bin_sum + thre_bin_idx - 1,
                True,
            )

            tl.store(concat_pointer_matrix, concat_input, mask=concat_mask)

            thre_bin_sum += thre_bin_cur_sum
            sum += cur_sum

        round += 1

    if l_new_topk > 0:
        ss = tl.cdiv(l_new_topk, BSS)
        for s in range(ss):
            s_input_idx = s * BSS + tl.arange(0, BSS)
            s_input_idx_mask = s_input_idx < l_new_topk
            input_idx = tl.load(
                s_input_ids_base + s_input_idx, s_input_idx_mask, other=-1
            )
            s_input_mask = s_input_idx_mask
            tl.store(
                indices_base + sum + tl.arange(0, BSS), input_idx, mask=s_input_mask
            )
            sum += BSS

def bucket_sort_topk(inputs, starts, ends, topk):
    B, S = inputs.shape
    K = topk
    HISTOGRAM_SIZE = 256
    SMEM_INPUT_SIZE = 4096
    indices = torch.full((B, topk), -1, dtype=torch.int32, device=inputs.device)
    s_input_idx = torch.zeros(
        B, SMEM_INPUT_SIZE, dtype=torch.int32, device=inputs.device
    )
    grid = (B,)
    kernel_bucket_sort_topk[grid](
        inputs,
        indices,
        s_input_idx,
        starts,
        ends,
        S,
        K,
        HISTOGRAM_SIZE,
        SMEM_INPUT_SIZE,
    )
    return indices

```

# Sparse MLA

## 简介

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/c6fafec68ffacc56-DSA_Triton_Repo-image-16.png)

DSA 以 MLA 为基础架构，在此基础上添加了一个**可训练的**lightning indexer模块，用于生成以 token 为粒度的稀疏索引。随后仅从 KV Cache 中调用系数索引所指向的部分 <img src="https://www.zhihu.com/equation?tex=%5Cmathbf%7Bc%7D_t%5E%7BKV%7D" alt="\mathbf{c}_t^{KV}" class="ee_img tr_noresize" eeimg="1"> tokens 进行稀疏 attention 计算，从而减少所需的计算次数，避免计算量随 KV Cache 长度增加而增加。

## 算法流程及特点

从流程上看，Sparse MLA仅比MLA多一步索引操作，即，对每一个query token（Q_i），根据Topk tokens索引块，从KV Cache中载入对应的tokens，组成Sparse KV块并与对应的Q_i做attention运算，后续步骤与MLA相同。

![](https://cdn.jsdelivr.net/gh/motinwing/zhihu_pictures@_md2zhihu_DSA_Triton_Repo_95acf125/DSA_Triton_Repo/67189f6ea8120e9d-DSA_Triton_Repo-image-17.png)

External loop层面，由于每个Q_i都对应不同的Sparse KV块，因此同一个triton block只负责一个Q_i的计算，这样可以最大程度复用Sparse KV，降低Sparse KV乱序索引产生的时间消耗。每个query自身又按query heads进一步分块，这可以分散单个inner loop中tl.dot()操作的计算压力。

## 代码

### 获取 Topk Indices:

**关键代码及解释：**

这部分所需的indices数据由是topk算子对lightning indexer输出进行排序筛选后产生的。通过一轮标准的访存操作进行提取，判断提取出的indices是否符合条件并生成mask，以备后续的Sparse KV块提取。

**源代码：**

```plain&#x20;text
        t_ptr = (BK * ck + offs_t) * stride_tt
        t_msk = t_ptr < K
        t_ptr += t_base
        kv_ids = tl.load(t_ptr, t_msk, other=-1)
        mask_ids = (kv_ids <= max_col) & (kv_ids >= 0)
```

### 获取 Sparse KV:

**关键代码及解释：**

1.  `# if mask_ids.max(0) > 0: if ck * BK <= max_col:`

当mask_ids为全0时，没有KV token需要被载入，跳过本次循环以节约时间。

如果输入`indices`已经做好了mask处理以及压紧操作，可以直接使用`if ck * BK <= max_col:`以获取更快的处理速度。

-   `kv_ptr = (`
    `kv_base + offs_d[:, None] * stride_kvd + kv_ids[None, :] * stride_kvn`
    `)`
    `kv_msk = mask_d[:, None] & mask_ids[None, :]`
    `kv_blk = tl.load(kv_ptr, kv_msk, other=0.0).to(tl.float16) # [DP, BK]`

这部分根据之前提取的`kv_ids`进一步提取Sparse KV块。

-   `tkv_blk = tl.load(tkv_ptr, tkv_msk, other=0.0).to(tl.float16)`

MLA的position embeding（PE）是以拼接形式缀于token vector末尾的。因为PE部分的vector dimension远比token vector dimension小，而triton不允许创建非2幂次大小的tensor，因此只能分两批载入，比如token vector dim + PE dim = 512 + 64，载入也只能分为两次，一次载入512维，另一次载入剩下的64维。

**源代码：**

```python
        # if mask_ids.max(0) > 0:
        if ck * BK <= max_col:
            kv_ptr = (
                kv_base + offs_d[:, None] * stride_kvd + kv_ids[None, :] * stride_kvn
            )
            kv_msk = mask_d[:, None] & mask_ids[None, :]
            kv_blk = tl.load(kv_ptr, kv_msk, other=0.0).to(tl.float16)  # [DP, BK]

            tkv_ptr = (
                tkv_base + offs_td[:, None] * stride_kvd + kv_ids[None, :] * stride_kvn
            )
            tkv_msk = mask_td[:, None] & mask_ids[None, :]
            tkv_blk = tl.load(tkv_ptr, tkv_msk, other=0.0).to(tl.float16)  # [TDP, BK]
```

### **完整代码：**

```python
@triton.jit
def triton_sparse_mla_fwd(
    q,
    kv,
    indices,
    sm_scale: tl.constexpr,
    output,
    lse,
    stride_qb,
    stride_qh,
    stride_qm,
    stride_qd,
    stride_kvb,
    stride_kvg,
    stride_kvn,
    stride_kvd,
    stride_tb,
    stride_tg,
    stride_tm,
    stride_tt,  # indices dim
    stride_ob,
    stride_oh,
    stride_om,
    stride_od,
    stride_lb,
    stride_lh,
    stride_lm,
    SQ: tl.constexpr,  # seqlen
    K: tl.constexpr,  # topk
    D: tl.constexpr,  # QKV dim
    TD: tl.constexpr,  # tail dim
    DP: tl.constexpr,
    TDP: tl.constexpr,
    G: tl.constexpr,  # group_size
    BK: tl.constexpr,
    BH: tl.constexpr,
    is_causal: tl.constexpr,
):
    i_b, i_sq, i_gbh = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    i_g, i_bh = i_gbh // G, i_gbh % G
    q_base = q + i_b * stride_qb + i_sq * stride_qm + i_gbh * (BH * stride_qh)
    tq_base = q_base + D * stride_qd
    kv_base = kv + i_b * stride_kvb + i_g * stride_kvg
    tkv_base = kv_base + D * stride_kvd
    t_base = indices + i_b * stride_tb + i_sq * stride_tm + i_g * stride_tg
    o_base = output + i_b * stride_ob + i_sq * stride_om + i_gbh * (BH * stride_oh)
    l_base = lse + i_b * stride_lb + i_sq * stride_lm + i_gbh * (BH * stride_lh)

    offs_h = tl.arange(0, BH)
    offs_d = tl.arange(0, DP)
    offs_td = tl.arange(0, TDP)
    offs_od = tl.arange(0, DP)
    offs_t = tl.arange(0, BK)
    mask_h = i_bh * BH + offs_h < G
    mask_d = offs_d < D
    mask_td = offs_td < TD
    mask_od = mask_d

    q_ptr = q_base + offs_h[:, None] * stride_qh + offs_d[None, :] * stride_qd
    q_msk = mask_h[:, None] & mask_d[None, :]
    q_blk = tl.load(q_ptr, q_msk, other=0.0).to(tl.float16)

    tq_ptr = tq_base + offs_h[:, None] * stride_qh + offs_td[None, :] * stride_qd
    tq_msk = mask_h[:, None] & mask_td[None, :]
    tq_blk = tl.load(tq_ptr, tq_msk, other=0.0).to(tl.float16)

    max_log = tl.full([BH], float("-inf"), dtype=tl.float16)
    sum_exp = tl.full([BH], 1.0, dtype=tl.float16)
    acc = tl.zeros([BH, DP], dtype=tl.float16)
    qk = tl.zeros([BH, BK], dtype=tl.float16)

    log_scale: tl.constexpr = sm_scale * 1.44269504

    # max_col = max(0, i_sq + SKV - SQ) if is_causal else SKV-1
    max_col = i_sq if is_causal else SQ - 1

    NK = tl.cdiv(K, BK)
    for ck in range(NK):
        t_ptr = (BK * ck + offs_t) * stride_tt
        t_msk = t_ptr < K
        t_ptr += t_base
        kv_ids = tl.load(t_ptr, t_msk, other=-1)
        mask_ids = (kv_ids <= max_col) & (kv_ids >= 0)

        # if mask_ids.max(0) > 0:
        if ck * BK <= max_col:
            kv_ptr = (
                kv_base + offs_d[:, None] * stride_kvd + kv_ids[None, :] * stride_kvn
            )
            kv_msk = mask_d[:, None] & mask_ids[None, :]
            kv_blk = tl.load(kv_ptr, kv_msk, other=0.0).to(tl.float16)  # [DP, BK]

            tkv_ptr = (
                tkv_base + offs_td[:, None] * stride_kvd + kv_ids[None, :] * stride_kvn
            )
            tkv_msk = mask_td[:, None] & mask_ids[None, :]
            tkv_blk = tl.load(tkv_ptr, tkv_msk, other=0.0).to(tl.float16)  # [TDP, BK]

            qk = tl.dot(q_blk, kv_blk, out_dtype=tl.float16)
            qk = tl.dot(tq_blk, tkv_blk, qk, out_dtype=tl.float16) * log_scale
            # qk = tl.dot(tq_blk, tkv_blk, qk, out_dtype=tl.float16) * sm_scale

            qk = tl.where(mask_ids[None, :], qk, float("-inf"))  # [BH, BK]

            new_max = tl.maximum(max_log, tl.max(qk, axis=1))
            exp_qk = tl.math.exp2(qk - new_max[:, None]).to(tl.float16)
            # exp_qk = tl.math.exp(qk - new_max[:, None]).to(tl.float16)
            sum_qk = tl.sum(exp_qk, axis=1)
            alpha = tl.math.exp2(max_log - new_max).to(tl.float16)
            # alpha = tl.math.exp(max_log - new_max).to(tl.float16)
            sum_exp = sum_exp * alpha + sum_qk
            acc = acc * alpha[:, None]
            acc = tl.dot(
                exp_qk, kv_blk.trans(), acc, out_dtype=tl.float16
            )  # [BH, BK] @ [BK, DP] = [BH, DP]

            max_log = new_max.to(tl.float16)

    out_vals = acc / sum_exp[:, None]
    o_ptr = o_base + offs_h[:, None] * stride_oh + offs_od[None, :] * stride_od
    o_msk = mask_h[:, None] & mask_od[None, :]
    # o_msk &= tl.zeros_like(o_msk)
    tl.store(o_ptr, out_vals.to(q_blk.dtype), o_msk)

    fin_log = max_log + tl.math.log2(sum_exp.to(tl.float32))  # return lse / ln2
    # fin_log *= 0.69314718
    # fin_log = max_log + tl.math.log(sum_exp.to(tl.float32))
    # fin_log *= 1.44269504 # return lse / ln2
    l_ptr = l_base + offs_h * stride_lh
    l_msk = mask_h
    tl.store(l_ptr, fin_log.to(q_blk.dtype), l_msk)

def triton_sparse_mla_fwd_interface(
    q, kv, indices, sm_scale=None, return_p_sum: bool = False, d_v=512
):
    is_causal = True
    assert return_p_sum is False, "This kernel file is for fwd only"
    assert q.is_contiguous() and kv.is_contiguous() and indices.is_contiguous()
    B, SQ, H, DT = q.shape
    _, _, VG, _ = kv.shape

    # assert DT == 576, "you should assign dim otherwise"
    D = d_v

    assert kv.shape[-1] == DT
    TD = DT - D
    DP = triton.next_power_of_2(D)
    TDP = triton.next_power_of_2(TD)
    assert kv.shape[0] == B
    _, _, _, K = indices.shape
    assert indices.shape == (B, SQ, VG, K)
    G = H // VG
    if sm_scale is None:
        sm_scale = DT**-0.5
    BH = max(16, min(64, triton.next_power_of_2(G)))
    NH = triton.cdiv(G, BH)
    BK = 32
    output = torch.zeros((B, SQ, H, D), device=q.device, dtype=q.dtype)
    lse = torch.full((B, SQ, H), float("-inf"), device=q.device, dtype=q.dtype)
    grid = (B, SQ, VG * NH)  # (SQ//BQ, B*H)
    triton_sparse_mla_fwd[grid](
        q,
        kv,
        indices,
        sm_scale,
        output,
        lse,
        q.stride(0),
        q.stride(2),
        q.stride(1),
        q.stride(3),  # [B, H, SQ, DT]
        kv.stride(0),
        kv.stride(2),
        kv.stride(1),
        kv.stride(3),  # [B, VG, SKV, DT]
        indices.stride(0),
        indices.stride(2),
        indices.stride(1),
        indices.stride(3),  # [B, VG, SQ, K]
        output.stride(0),
        output.stride(2),
        output.stride(1),
        output.stride(3),  # [B, H, SQ, D]
        lse.stride(0),
        lse.stride(2),
        lse.stride(1),  # [B, H, SQ]
        SQ,
        K,
        D,
        TD,
        DP,
        TDP,
        G,
        BK,
        BH,
        is_causal,
    )
    return output, lse
```



Reference:

