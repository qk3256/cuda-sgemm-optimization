# Outer BK Loop `#pragma unroll` 与 Compiler Stack Frame 调查

## 结论

在固定的 SM80、CTA Tile `128×64×8`、Thread Tile `8×8`、K-aware A swizzle、128 threads/CTA、`__launch_bounds__(128, 4)` 下，CUDA 12.4.131 的结果是：

- 不写显式 unroll 与 `#pragma unroll 1` 生成的 SASS 完全相同。两者均使用 128 个寄存器、8 字节栈帧，并产生 8 字节 spill store 和 8 字节 spill load。
- `#pragma unroll 2` 与 `#pragma unroll 4` 均使用 128 个寄存器，但栈帧和 spill 都降为 0。
- 这 8 字节栈帧来自 ptxas 的寄存器溢出。它不是 `sum[]`、`reg_a[]` 或 `reg_b[]` 等局部数组被放进 local memory；四份 PTX 都没有 `.local`、`ld.local` 或 `st.local`。
- 被溢出的是两个 32 位的 A shared-memory 写地址偏移，分别对应 `a_row0` 和 `a_row1` 经过 K-aware permutation 后的字节偏移。无展开版本把它们跨越整个 `compute_tile` 的大段 FFMA 指令保存到栈中，之后在提交预取的 A tile 时再读回。
- 双缓冲恰好以 2 为周期。展开 2 次后，同一展开组内的两次迭代分别成为固定的 `stage 0 → stage 1` 和 `stage 1 → stage 0`；组结束后状态回到原值。编译器因此把主循环中的 stage 选择常量化，并在两个展开体附近分别计算或分配 shared-memory 地址，缩短了地址值与其它寄存器的生存期重叠，最终在 128 寄存器硬上限内避免了那两个 spill。
- 上述“具体 spill 值、stage 常量化、live range 形态改变”都有 PTX/SASS 证据。寄存器分配器内部的打分和选择属于 ptxas 实现细节，无法从公开输出中证明；因此更严谨的表述是：**二次展开通过双缓冲周期常量化和调度窗口扩大改变了 live-range interference，ptxas 随后不再选择溢出这两个地址值。**

历史记录中的 kernel 19 曾有 32 字节栈帧，而本次严格单变量实验的无展开版本是 8 字节。历史上的 K-aware swizzle、地址写法等变化也改变过寄存器分配，因此不能把历史的 `32 → 0` 全部归因于这一条 pragma。本实验能够单独验证的是：在当前 kernel 23/26 的主体结构中，只改变 outer loop unroll，`8 → 0` 由 unroll 2（或 4）触发。

## 1. 实验控制

实验代码单独放在本目录，没有修改原最优 kernel：

- `outer_bk_kernel_impl.cuh`：从 `src/kernels/19_kernel_cutlass_register_pipeline.cuh` 抽出的固定实验体；唯一变量是 outer BK loop 前的 pragma。
- `variant_none.cu`、`variant_u1.cu`、`variant_u2.cu`、`variant_u4.cu`：四个独立翻译单元，防止模板或链接期处理互相影响。
- `outer_bk_bench.cu`：同一进程内交错测量四个版本，并和 strict FP32 cuBLAS 做正确性对照。
- `build.sh`：统一生成 PTX、cubin、ptxas 日志、cuobjdump SASS、带源码行号的 nvdisasm SASS及 benchmark。

固定项如下：

| 项目 | 固定值 |
|---|---:|
| 架构 | `sm_80` |
| CUDA 编译器 | 12.4.131 |
| 编译选项 | `-O3 -DNDEBUG -std=c++17 --generate-line-info` |
| CTA tile | `BM=128, BN=64, BK=8` |
| Thread tile | `TM=8, TN=8` |
| 线程数 | 128 threads/CTA |
| A shared layout | K-aware XOR swizzle |
| CTA swizzle | group 1（关闭跨 CTA group，避免混入另一变量） |
| launch bounds | `__launch_bounds__(128, 4)` |
| double-buffer stages | 2 |

`unroll 2` 实验版和原 runner 中 `<128,64,8,8,8,true,1,4,0,0>` 实例的资源结果一致：128 registers、12,288 B shared、0 B stack。

## 2. 静态资源与指令数量

| Outer loop | Registers/thread | Stack frame | Spill stores | Spill loads | LDL | STL | 静态 SASS 指令 | 静态 FFMA | PTX 行数 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 无显式 unroll | 128 | 8 B | 8 B | 8 B | 2 | 2 | 1,384 | 1,024 | 1,742 |
| `unroll 1` | 128 | 8 B | 8 B | 8 B | 2 | 2 | 1,384 | 1,024 | 1,742 |
| `unroll 2` | 128 | 0 | 0 | 0 | 0 | 0 | 2,520 | 2,048 | 3,092 |
| `unroll 4` | 128 | 0 | 0 | 0 | 0 | 0 | 3,672 | 3,072 | 4,359 |

`unroll 4` 的静态 FFMA 不是 4,096，因为编译器把主循环、尾部路径和部分公共代码组织成了三份完整计算体；表中是 cubin 的静态代码数量，不是运行一次 4096³ GEMM 的动态指令数。

关键 opcode 统计：

| 版本 | LDS | STS | LDG | LEA | IADD3 | IMAD | ULOP3 | BRA | CALL | BAR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| none / u1 | 64 | 18 | 6 | 26 | 20 | 11 | 2 | 4 | 1 | 2 |
| u2 | 128 | 36 | 12 | 18 | 26 | 14 | 0 | 5 | 1 | 4 |
| u4 | 192 | 54 | 18 | 26 | 30 | 16 | 3 | 6 | 2 | 6 |

none 与 u1 在只归一化 kernel 符号名后逐字节比较，SASS 完全一致。这说明当前编译器默认没有自动展开这个外循环；`unroll 1` 只是显式确认同一决定。

## 3. Stack Frame 到底装了什么

### 3.1 PTX 阶段没有局部对象

四个 PTX 文件都没有以下内容：

```text
.local
ld.local
st.local
```

none/u1 的 ptxas 输出却明确写着：

```text
8 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
Used 128 registers
```

因此 local-memory 访问是在 PTX→SASS 的物理寄存器分配阶段才被引入的。`sum[64]`、`reg_a[8]` 和 `reg_b[8]` 已被标量化；它们没有形成真实 local array。

### 3.2 精确的四条栈指令

无展开和 u1 的 SASS 只有以下 2 次写栈、2 次读栈：

```sass
/*0390*/ SHF.L.U32 R2, R19, 0x2, RZ
/*03b0*/ SHF.L.U32 R0, R21, 0x2, RZ
/*03d0*/ STL [R1],     R0
/*03f0*/ STL [R1+0x4], R2

... 大段 shared load 与 8×8 accumulator FFMA ...

/*2680*/ LDL R22, [R1+0x4]
/*2700*/ LDL R21, [R1]

/*2ef0*/ LEA R0, R0, R22, 0xc
/*2f00*/ STS [R0],       R40
/*2f10*/ STS [R0+0x200], R41
/*2f30*/ STS [R0+0x400], R42
/*2f40*/ STS [R0+0x600], R43

/*2f20*/ LEA R7, R7, R21, 0xc
/*2f50*/ STS [R7],       R44
/*2f60*/ STS [R7+0x200], R45
/*2f70*/ STS [R7+0x400], R46
/*2f80*/ STS [R7+0x600], R47
```

源码映射说明：

- R19 是初次写 `a_row0` 那组 A 元素使用的 permuted shared index，R2=`R19<<2` 是字节偏移。
- R21 是初次写 `a_row1` 那组 A 元素使用的 permuted shared index，R0=`R21<<2` 是字节偏移。
- reload 后，R22 用于源码 141–144 行的 `next_a0` 四次 shared store；R21 用于源码 145–148 行的 `next_a1` 四次 shared store。

恰好两个 32 位值被写出又读回，所以 ptxas 报 8 B spill stores 和 8 B spill loads。栈帧大小也恰好是 8 B。

## 4. 为什么二次展开会改变地址和生存期

### 4.1 无展开：stage 是循环携带状态

源码每轮执行：

```cpp
compute_tile(..., read_stage, ...);
As_write = As + write_stage * BK * BM;
Bs_write = Bs + write_stage * BK * BN;
...
read_stage ^= 1;
write_stage ^= 1;
```

无展开 PTX 保留动态 stage：

```ptx
shl.b32 %r119, %r197, 12;  // A stage * 4096 B
...
shl.b32 %r128, %r197, 11;  // B stage * 2048 B
...
xor.b32 %r198, %r18, 1;
xor.b32 %r197, %r197, 1;
```

SASS 中两个 stage toggle 仍然存在：

```sass
/*2c40*/ ULOP3.LUT UR4, UR4, 0x1, URZ, 0x3c, !UPT
/*2c60*/ ULOP3.LUT UR7, UR7, 0x1, URZ, 0x3c, !UPT
```

编译器需要让动态 stage、预取数据、64 个累加器、shared load 暂存值和 A 写地址共同穿过同一个循环体。在 `launch_bounds(128,4)` 带来的 128-register 上限下，两个 A row byte offset 成为被选择的 spill 候选。

### 4.2 展开 2：双缓冲的周期被完整展开

两阶段缓冲的状态序列是：

```text
迭代 q:     read=0, write=1
迭代 q+1:   read=1, write=0
下一组开始: read=0, write=1
```

展开因子正好等于状态周期，所以主循环每个展开组开始和结束时的 stage 状态相同。u2 PTX/SASS 直接编码固定偏移：

第一份展开体写 stage 1：

```sass
/*29e0*/ STS     [R105.X4+0x1000], R16  // A stage 1: +4096 B
...
/*2a60*/ STS.128 [R5.X16+0x2800], R40   // B base 0x2000 + stage 1 0x800
```

第二份展开体写 stage 0：

```sass
/*4be0*/ STS     [R105.X4], R24
...
/*4d30*/ STS.128 [R5.X16+0x2000], R32
```

主 pair 中不再需要逐轮执行 stage XOR，也不再需要把“同一个动态地址值”跨越整段计算保存下来。地址计算被分散到对应 store 附近，物理寄存器可以在两个展开体之间复用。结果是仍然使用 128 个物理寄存器，但 2 个 STL/LDL 全部消失。

动态 K 仍然需要 remainder 路径，因此 u2 不是把所有控制都删除。对于 K=4096，初始 tile 之后还有 511 个 outer iterations，主循环处理 255 对，最后保留 1 个单迭代尾部。这个尾部解释了额外控制代码，也说明“stage 常量化”应限定为成对的主循环路径。

### 4.3 三个假设的判定

| 假设 | 判定 | 证据 |
|---|---|---|
| unroll 2 使 double-buffer stage 常量化并简化地址 | **已验证** | 主 pair 的 `ULOP3` stage toggle 消失；A/B store 出现固定 `+0x1000/+0x2800` 与 `+0/+0x2000` 两份路径 |
| 改变 live range 或寄存器复用 | **已验证到 SASS 结果；分配器内部原因属于推断** | spill 地址原本跨越长 FFMA 区域；u2 在各 store 点附近用不同寄存器形成地址，LDL/STL 消失，物理寄存器总数仍为 128 |
| 消除了某些局部对象的实际内存访问 | **否** | PTX 前后都没有真实 local object；消除的是 ptxas 后端产生的 register spill，不是局部数组本身 |

## 5. A100 性能结果

硬件：NVIDIA A100-SXM4-40GB，compute capability 8.0，driver 570.133.20。测试 shape 为 `M=N=K=4096`，四个版本在同一进程中交错运行，CUDA Event 计时。四个版本与 strict FP32 cuBLAS 对照均为 `max_abs=0, norm_l2=0`。

160 轮主结果：

| 版本 | median ms | mean ms | p95 ms | TFLOP/s | 相对 none 延迟 |
|---|---:|---:|---:|---:|---:|
| none | 8.12954 | 8.13011 | 8.13568 | 16.9061 | 100% |
| unroll 1 | 8.13056 | 8.13029 | 8.13568 | 16.9040 | 100.01% |
| unroll 2 | 7.97696 | 7.97747 | 7.98003 | 17.2295 | **98.12%** |
| unroll 4 | 7.89914 | 7.89934 | 7.90835 | 17.3992 | **97.17%** |

三次额外 100 轮复测中：

- none 与 u1 始终不可区分。
- u2 相对 none 的中位延迟改善约 1.88%–1.90%。
- u4 相对 u2 继续改善约 0.90%–0.98%，相对 none 约 2.76%–2.84%。

因此“unroll 2 消除 stack”是确定的，但它不是本次受控实验的性能最优展开因子；u4 同样消除 stack，并在 4096³ 上略快。是否把原最优 kernel 改为 u4 需要重新对其它 shape、最终 CTA group swizzle 和完整稳定性做单独实验，本调查没有修改原 kernel。

## 6. Nsight Compute 状态

已用 `ncu --mps control/client` 在 A100 上成功连接到目标进程，但服务器返回：

```text
ERR_NVGPUCTRPERM: The user does not have permission to access NVIDIA GPU Performance Counters
```

因此本次没有可用的 NCU counter 报告，不能声称验证了 issue active、stall 或 memory throughput 的变化。控制端和客户端日志保存在 `artifacts/ncu_none_*.txt`。若管理员开放计数器权限，可直接对四个 variant 分别采集同一 metric set；本报告的编译器因果链不依赖 NCU counter。

## 7. 复现

```bash
cd new_opt/outer_bk_unroll_investigation
./build.sh

# 在 A100 上运行；服务器使用 MPS 时按本机策略启动/连接 MPS
./artifacts/outer_bk_bench --M 4096 --N 4096 --K 4096 --rounds 160
```

主要原始文件：

- `artifacts/{none,u1,u2,u4}.ptx`
- `artifacts/{none,u1,u2,u4}.ptxas.txt`
- `artifacts/{none,u1,u2,u4}.resources.txt`
- `artifacts/{none,u1,u2,u4}.cuobjdump.sass`
- `artifacts/{none,u1,u2,u4}.nvdisasm.sass`
- `artifacts/{none,u1,u2,u4}.life.sass`
- `artifacts/benchmark_4096_a100.txt`
- `artifacts/benchmark_repeat{1,2,3}.txt`

`artifacts/benchmark_discarded_rtx4090.txt` 是最初 MPS 设备映射错误时采到的 RTX 4090 数据，只作为排错记录保留，不能与 A100 结果混用。
