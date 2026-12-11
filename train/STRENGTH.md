# 固定棋力评测

历史实验、运行踩坑及待验证解释见 [五子棋训练、搜索与评测经验](EXPERIENCE.md)。

先编译规则库，再指定基准权重和待晋级权重。权重路径应指向有 `policy.pt` 和 `value.pt` 的已完成轮次目录。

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
