# 第 1 批 Ours 验证集补跑：服务器 A / B 交接

## 目标与分工

只跑 Ours 验证集。完整网格为 `m={1,2,3,4}`、`k_s={10,20,30,40}`，四个数据集共 64 组。服务器 A 原有 20 组验证已完成并落盘，本轮只补剩余 44 组，不重复训练，不跑测试集，不替用户确认最终配置。

| 服务器 | 数据集和执行顺序 | 新增组数 | 串行参考耗时 |
|---|---|---:|---:|
| A（现有服务器） | Email → Wiki-Talk | 11 + 11 = 22 | 约 20 小时 |
| B（接收本文档） | LastFM → Coin | 11 + 11 = 22 | 约 25 小时 |

耗时按 A 上各数据集已完成变体的平均训练加验证耗时外推，只用于分工。`m=4` 和 `k_s=30` 没有历史实测，B 的硬件也可能不同。每台服务器内部按单 GPU 串行，两台服务器之间并行。

## 每个数据集的任务清单

两台服务器对各自两个数据集均执行下表。右列已有结果，不在本轮队列。

| `m` | 本轮要跑的 `k_s` | 已完成、不重跑的 `k_s` |
|---:|---|---|
| 1 | 10、30、40 | 20 |
| 2 | 10、30、40 | 20 |
| 3 | 30 | 10、20、40 |
| 4 | 10、20、30、40 | 无 |

11 组均从头训练，不从其他 `m` 或 `k_s` 配置的权重继续训练。变体权重保存在各自实验目录，不覆盖 `models/<数据集>/Ours/best.pt`。

## 服务器 B 开工前

1. 在项目仓库同步 `main`：`git switch main`，再执行 `git pull --ff-only origin main`。协议代码基线为 `970408e`；正式启动时，两台机器使用 A 公布的同一个补跑脚本提交，并记录实际 `git rev-parse HEAD`。如需并行开发，各用独立分支，不在 B 上改动模型、采样或计时逻辑。
2. 检查 `nvidia-smi`、当前 Python 环境的 PyTorch CUDA 可用性、磁盘容量和数据文件。代码经 Git 同步，但 `data/`、`models/` 和 `outputs/` 不会随 Git 到达。优先使用已有的相同时间片；若缺失或与 A 的查询计划不同，先向 A 获取对应时间片和验证查询计划，不自行改切分或采样设置。
3. 用下方 `--server B` 命令预检，确认只有 LastFM 和 Coin、每个数据集恰好 11 组，没有 `(3,20)` 或其他已完成配置，再以 `nohup` 启动。A 同样先预检自己的 22 组。不带 `--server` 调用脚本仍会排入旧的 20 组，补跑不要使用默认模式。任何预检或冒烟结果都不要混入正式输出。

| 数据集 | 相对于仓库的数据目录 | 验证目标快照 | 计划查询数 / 快照更新数 |
|---|---|---|---:|
| Email | `data/Email/time_slices/step_302400_window_604800` | `105..128` | 1459 / 24 |
| LastFM | `data/LastFM/time_slices/step_604800_window_2419200` | `158..192` | 3500 / 35 |
| Wiki-Talk | `data/Wiki-Talk/time_slices/step_259200_window_604800` | `343..416` | 1102 / 74 |
| Coin | `data/Coin/time_slices/step_86400_window_86400` | `149..181` | 3300 / 33 |

A 提供原始各数据集的 `planned_queries.json`，可从 `outputs/batch1_ours_validation_20261222_212133/<数据集>/m3_ks20/eval-01/` 取得。预检必须与 A 对照同一验证计划，核对 `(t, k, q)` 的内容和顺序；相同的查询总数不代表集合相同。这里的查询阈值 `k` 不是本轮扫描参数 `k_s`。对不上时先排查数据，不继续正式跑该数据集。

## 运行命令

在仓库根目录执行。将 A 提供的查询计划放在 `ref` 指向的目录下，并保留 `<数据集>/m3_ks20/eval-01/planned_queries.json` 结构。B 只需 LastFM 和 Coin 的计划文件，不需要原默认权重。以下是 B 的命令；A 将 `server=B` 改为 `server=A` 即可。

```bash
server=B
ref=outputs/batch1_ours_validation_20261222_212133
out="outputs/batch1_ours_grid_server_${server,,}"
python -m scripts.run_ours_validation_sweep --server "$server" --reference-dir "$ref" --dry-run
```

确认预检通过后再启动。若中断，确认没有旧主进程和训练进程后，用相同参数和输出目录续跑；已结束的项目不会重跑。续跑日志会追加。

```bash
mkdir -p "$out"
nohup python -u -m scripts.run_ours_validation_sweep --server "$server" \
  --reference-dir "$ref" --output-dir "$out" >> "$out/driver.log" 2>&1 < /dev/null &
echo $! > "$out/driver.pid"
```

## 运行口径

- 训练沿用首轮的 `--validation-only`：按快照时间顺序划分 70% / 15% / 15%，只用训练集拟合，验证集选权重；只评估验证窗口。`order=m+1`、`top_l=k_s`、`t_ppr_internal_top_k=k_s`、`alpha=0.3`、`beta=0.5`。固定 seed 42、最多 30 轮、patience 5、batch size 128、学习率 `0.001`、weight decay `0.00001`、每片最多 2000 个训练节点、计算线程数 2。
- 每组训练上限 12 小时；单独的验证上限 8 小时。训练超时、显存不足或失败要单独记录并继续下一项，不能拿其他配置的权重替代。验证超时保留已完成查询和更新：边 F1、点 F1、查询时间按已完成查询求平均，更新时间按已完成更新求平均；无样本留空。保留实际数、计划数和覆盖率，不填 0，不丢失败行。
- 四项主指标：社区边 F1、社区点 F1、平均快照更新时间 `mean_snapshot_update_s`、平均查询时间 `mean_query_s`。时间列单位秒，均沿用 `community_eval_v6_observed_topology_updates`。更新时间从已就绪的当前快照拓扑计到共享查询状态就绪；查询时间只计生成该查询的社区节点和边，不含快照更新、F1 计算和写盘。不要用整次评估耗时 `evaluation_wall_s` 代替任一指标。
- GPU 显存每 30 秒采样一次，不统计主存。同一 GPU 上不并跑训练、验证或其他重负载。记录 GPU 型号、CPU 型号、驱动、Python/PyTorch/CUDA 版本。A 和 B 的时间保留机器来源，硬件或负载不一致时，不把跨机耗时差直接解释成配置造成的加速。

## 交付及合并

- B 将输出放在独立目录，例如 `outputs/batch1_ours_grid_server_b`，不覆盖 A 首轮目录。交付 `results.csv`、`status.json`、`driver.log`，以及各组训练日志、训练得到的 `best.pt`、评估 `summary.json`、`planned_queries.json`、`queries.jsonl`、`snapshot_updates.jsonl` 和显存采样文件（存在时）。同时附提交号和机器环境记录。权重与结果单独打包传回 A，不提交 Git。保留原目录结构；汇总时处理 CSV 中指向 B 的绝对路径，保证 A 能定位归档文件。
- A 对自己新增的 22 组采用同样交付格式。A 以 `dataset,m,k_s` 为唯一键合并原 20 行、A 新增 22 行、B 新增 22 行；检查没有重复或遗漏，每个数据集正好 16 个组合。超时或失败也保留状态行，不能把有 64 行误报为 64 组全部成功。
- A 核对查询计划和覆盖率。若发生部分验证且要比较 F1，用同一数据集各配置共同完成的查询复算；原始部分均值仍保留。合并后只交付结果，不自动选参，不启动第 2 批正式测试。
