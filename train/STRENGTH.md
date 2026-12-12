# 自博弈与棋力评测

## Value14 与 Lite Policy

在仓库根目录启动服务器自博弈。

```sh
./.venv/bin/python -m train.selfplay --config selfplay.server.toml
```

服务器配置采用纯 MCTS 自博弈，每手最多 256 次模拟，保留原有战术证明。CPU 进程用同一次网络前向得到落子先验和胜和负概率，GPU 用访问分布和终局结果更新网络。训练不调用 AB 复排或 Rapfi。

首次训练从 `models/value14-lite.pt` 启动。这是 Value14 Swift 的 sguard0 权重与配套 Lite Policy，已将冻结的四线编码器折叠为码表。只更新两步估值修正头和策略空间塔，初始学习率分别为 0.00030 和 0.00012。服务器输出目录为 `target/alphazero-value14-lite-server`，再次运行会接续已完成的轮次。

每轮的 `value.pt` 同时保存两个网络，`optimizers.pt` 保存两组优化器状态。命令行和 Web 默认读取仓库内的起始权重，使用 `--value <轮次目录>/value.pt` 指定新权重。实战使用纯 AB，Lite 参与根走法排序，主变叶节点评估使用完整 Value14，零窗口试探用四线底座快速估值。

## 固定棋力评测

先编译规则库，再指定基准权重和待晋级权重。新模型可传联合权重文件或轮次目录。旧 CNN32 轮次需要目录内同时存在 `policy.pt` 和 `value.pt`。

```text
cargo build --release -p wuziqi-rules
python -m train.strength --config selfplay.server.toml --old <基准轮次目录> --new <候选轮次目录> --output target/strength-report.json
```

同一份配置、两份固定权重、同一批开局，各下黑白两局。开局由配置的种子确定，剔除对称重复，默认 64 对。模拟次数取自配置，两方共用当前搜索的 VCT 战术验证，关闭根噪声与随机落子。报告保存每局棋谱和权重哈希。

评估 Web 使用的 Value 时，在命令后加 `--alpha-beta-ms 1000 --alpha-beta-workers 8`。同一批开局再跑一组 Alpha–Beta 换色对局，双方各直接加载 `value.pt`。每步单线程独立搜索，`--alpha-beta-workers` 控制并行开局对数。报告的 `alpha_beta` 保存每对开局结果和得分区间。启用后，MCTS 与 Alpha–Beta 的得分区间下界都须超过晋级门槛。

## 报告怎么读

- `arena` 给出换色得分和按开局成对计算的 95% 后验区间。
- `tactics.fixtures` 给出每个局面的证明、实际选着、后悔值区间和两份权重的比较。验证通过的 VCT 和最多剩四格的穷举末局用于确定胜、和、负。证明超时或未知会保留区间。胜、和、负各记 1、0.5、0 分。
- `tactics.old` 和 `tactics.new` 同时报已解比例和全套局面的平均后悔值上下界。比较不同权重时优先看同局面对照和上下界。
- `tactics.value` 在同一批事先证出的局面上计算双方的 WDL 交叉熵和 Brier 分数，均为越低越好。
- `promotion` 给出晋级结论。默认得分区间下界须高于 50%，且已证局面上没有未解决的潜在回归。明确退步的着法会否决晋级。加 `--require-promotion` 可在未晋级时返回退出码 1，用于外部发布脚本。命令只写评测报告。

内置局面用于跑通命令并检出基本战术、胜负方向和末局回归。正式评测可用 `--positions` 替换为事先固定的独立局面集。文件是包含 `id` 和 `moves` 的 JSON 数组，着法按行优先编码为 0–168，首着为黑方。

```json
[
  {"id": "must-answer-four", "moves": [0, 13, 1, 15, 2, 17, 3]}
]
```
