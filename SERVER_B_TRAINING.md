# 服务器 B 训练交接：4 个数据集、24 项基线

更新：2026-12-18。适用于 `coreness-prediction` 项目，所有命令从服务器 B 的项目根目录执行。本说明替代 12 月 15 日数据包 `SERVER_B.md` 中的任务分工；原数据解压和校验说明仍有效。

**先盘点 B 上已经启动的批次，再只补缺项。24 是最终要交代的组合数，不是要求重新训练 24 次。** 服务器 A 没有 B 的实时进度。不要直接运行裸 `launch`，它默认选择的是 A 的数据集。

## 1. 工作范围

| 数据集 ID | Zebra | TGN | GraphMixer | DyGFormer | EAGLE-Hybrid | TFWaveFormer |
|---|---|---|---|---|---|---|
| `sx-askubuntu` | 新训 | 盘点 | 盘点 | 盘点 | 盘点 | 盘点 |
| `sx-superuser` | 新训 | 盘点 | 盘点 | 盘点 | 盘点 | 盘点 |
| `tgbl-coin` | 新训 | 盘点 | 盘点 | 盘点 | 盘点 | 专项复核 |
| `sx-stackoverflow` | 新训 | 盘点 | 盘点 | 盘点 | 盘点 | 盘点 |

- 旧批次 23 项中，移除 4 项 `tgat`。已有 TGAT 日志和权重留档，不再派发、评测或计入分母。剩余 **19 项**逐项核验。
- 新增 **4 项 `zebra`**。不使用老归档 Zebra 权重替代本次训练。若 B 已用本次新实现正常完成某项，核对成功即可保留，不重复训练。
- 补入 **1 项 `tgbl-coin:tfwaveformer`**。这项不在原 23 项中。A 之前复用的历史训练约 42.5 小时后超时，不算完成，也不是一次 8 小时实测。先查 B 是否另有合规结果；没有则按第 3 节评估。不能仅按 A 的耗时断定 B 一定超时。
- Ours 的四份权重已在 A 完成，本轮 B 不重训。不要启动 Email、Reddit、LastFM、Wiki-talk 或 MOOC，不操作 A 的进程、目录或远端仓库。

## 2. 第一步：只读盘点，先反馈

先检查 GPU、磁盘、现有调度器、训练进程和所有相关批次。不要先停进程、更新运行中的工作树或覆盖 `results/`。

```bash
git status --short --branch
git rev-parse HEAD
nvidia-smi
df -h .
ps -u "$USER" -o pid,ppid,pgid,etime,args | grep -E '[b]aseline_training_batch|[t]raining.baselines|[t]rain_time.py'
for m in results/baseline_70_15_15_*/manifest.json; do
  [ -f "$m" ] || continue
  printf '\n%s\n' "$m"
  python -B -m scripts.baseline_training_batch status "${m%/manifest.json}"
done
```

以每批 `manifest.json` 的 `jobs` 为准，结合 `jobs/*.json`、`logs/` 和实际文件核对。同一组合有多次尝试时，保留全部记录，只选一份合规结果。若目录迁移导致 JSON 中的绝对路径失效，检查 B 本地对应文件，不能把路径错误判为未训练。`running` 必须与进程命令、GPU 占用和日志进度交叉确认。

**第一份反馈：** 给出上表 24 格的实际状态、原批次路径、当前任务及耗时、拟保留/重训/不重训清单和理由。另列 4 项 TGAT 的处置。遇到训练仍在进行、代码未同步或判断不清的情况，先报告，等负责人确认切换后再动旧队列。

## 3. 每项如何决定

| 实际情况 | 决策 |
|---|---|
| 原任务正常完成，非冒烟，权重存在且可加载，数据、方法配置和划分都一致 | `keep`。保留已有结果，12 小时上限仅约束新启动的任务。 |
| 仍在运行且属于新方案 | `running`。不并发重跑；结束后再判定。切换时如需中断，先保留日志、权重及状态，随后从头重训。 |
| 未启动、失败、缺权重、旧划分、配置不匹配或来源无法核实 | `train`。先查清失败原因，解决环境、显存或磁盘问题再启动。 |
| 实际 8 小时超时，估计 12 小时能跑完或证据不足以排除 | `retry_12h`。独立新目录，从头重训一次，不是追加 12 小时。 |
| 依据 B 的实测速度判断 12 小时仍大概率无法完成 | `timeout_no_retry`。不重训，保留原始超时记录，写明估算依据，不能写成已实测 12 小时。 |
| 新批次已实际运行满 12 小时超时 | `timed_out`。不自动再试，不把部分权重当成正常完成。 |

特别核对 `source_status` 和 `reused_from_job`。若来源超时，外层 `complete` 或存在 `best.pt` 都不足以判为完成。`--smoke`、历史 EAGLE-Time、TGAT 和旧版 55/15/30 结果均不合格。

**估算超时：** 记录完整轮数、最后最佳轮次、单轮耗时和早停规则。优先用完整轮时间估算，不把一个快照当作等量工作。轮次统一从 1 计数，TFWaveFormer 日志中的 `epoch` 从 0 开始。对连续 5 轮无改善就停止的任务，假设后续不再改善，最早结束轮次为 `min(最大轮数, 最佳轮次 + 5)`。用该轮次乘单轮耗时估算从头训练的最早结束时间，并同时估算跑满时间。若最早也明显超过 12 小时，记录超时不重训；若仅跑满时间超限，仍要考虑早停。首次编译、掉卡和 I/O 故障要单独说明，不能全部归为模型超时。不要照搬 A 在其他数据集上的判断。

## 4. 切换前检查新版代码和数据

旧提交 `2d56035` **不包含**新版 Zebra。确认 B 已停止训练和调度、位于 `main` 且工作树干净后，从 `origin/main` 快进同步。若有本地改动或分支分叉，先保留现场并核对差异，不要强制覆盖。已运行的 8 小时调度器不会自动变成 12 小时。

```bash
git status --short --branch
git pull --ff-only origin main
git rev-parse HEAD
```

核对提交号包含 A 提供的 Zebra 提交，再做下面的预检。拉取代码不启动训练，也不需要从 A 复制已有权重。

统一使用 `snapshot_70_15_15_v1`，按快照时间顺序划分。下表是从 0 开始、包含端点的目标快照下标，预测时只使用该目标之前的历史。

| 数据集 | 快照数 | 训练截止 | 验证截止 | 首个测试目标 |
|---|---:|---:|---:|---:|
| `sx-askubuntu` | 293 | 204 | 249 | 250 |
| `sx-superuser` | 348 | 242 | 295 | 296 |
| `tgbl-coin` | 214 | 148 | 181 | 182 |
| `sx-stackoverflow` | 397 | 276 | 337 | 338 |

新环境预检：确认 GPU 0 可用且分配给本项目，磁盘有足够空间保存转换数据、映射和权重。下列命令不启动训练；四行均应为 `OK`。若出现 `Source CSV changed`，先按原数据包说明核对 SHA-256、大小和纳秒时间戳，禁止绕过校验或重新切片。

```bash
python -B - <<'PY'
from pathlib import Path
import torch
from datasets.baseline_split import CURRENT_SPLIT, training_boundaries
from datasets.dataset_builder import load_time_slice_manifest
from datasets.baseline_eval import load_test_samples
from scripts import baseline_training_batch as batch
from training.baselines.zebra import train
from methods.zebra import verify_checkpoint

assert torch.cuda.is_available(), "CUDA unavailable"
assert batch.TRAINING_TIMEOUT_SECONDS == 43200
assert CURRENT_SPLIT == "snapshot_70_15_15_v1"
assert set(batch.METHODS) == {"zebra", "tgn", "graphmixer", "dygformer", "eagle_hybrid", "tfwaveformer"}
expected = {"sx-askubuntu": (293, 204, 249), "sx-superuser": (348, 242, 295),
            "tgbl-coin": (214, 148, 181), "sx-stackoverflow": (397, 276, 337)}
for name, bounds in expected.items():
    dataset, window = batch.DATASETS[name]
    folder = Path("data") / dataset / "time_slices" / window
    n = len(load_time_slice_manifest(folder)["slices"])
    assert (n, *training_boundaries(n)) == bounds, name
    assert (folder / "snapshot_cache/partitioned/index.json").is_file(), name
    queries = load_test_samples(folder, n)
    print("OK", name, bounds, len(queries), "queries")
PY
```

## 5. 只启动确认需要训练的组合

切换前确认旧调度器不会继续派发 TGAT 或重复任务。需要停旧队列时，先备份原状态并核实项目路径、PID 和进程组，先停止对应调度器再处理其子进程；不使用全局 `pkill`。再次检查 GPU 和旧队列，若有新完成任务则从待跑清单移除。

使用 `--job 数据集:方法` 逐项指定，一次提交一个串行批次。方法 ID 只允许 `zebra`、`tgn`、`graphmixer`、`dygformer`、`eagle_hybrid`、`tfwaveformer`。**下面仅是四个 Zebra 都缺失时的示例**。执行前按审批后的清单增删 `--job`，包括需补训的 19 项中的个别任务及 Coin 的 TFWaveFormer。没有待跑项则不执行。

```bash
python -B -m scripts.baseline_training_batch launch \
  --job sx-askubuntu:zebra \
  --job sx-superuser:zebra \
  --job tgbl-coin:zebra \
  --job sx-stackoverflow:zebra
```

启动器自行转入后台。记录返回的目录和 PID，勿重复执行。每项独立限时 43,200 秒，含预处理。使用仓库默认超参数，不另改模型、采样、种子、轮数或早停。首项进入训练后，检查实际 `started_at`、`deadline_at`、`timeout_seconds`、日志和 GPU 进程。若首项因环境或代码错误失败，及时报告，避免后续同类任务连续失败。

```bash
# 将下行替换为本次启动器打印的真实目录
BATCH='results/baseline_70_15_15_实际批次名'
python -B -m scripts.baseline_training_batch status "$BATCH"
tail -n 30 "$BATCH/supervisor.log"
ls -lt "$BATCH/logs"
nvidia-smi
```

## 6. 交付与验收

本轮只做训练及验收，不自行启动全量校准或测试。首次启动后反馈现场状态，结束后交付以下内容：

1. `server_b_tasks.csv`：每个组合一行，共 **24 行数据**，不重复、不含 TGAT。建议字段：`dataset,method,decision,status,source_batch,source_status,elapsed_s,completed_epochs,best_epoch,checkpoint,sha256,reason`。标明失败、超时和不再训练的依据，不能把 24 项全都写成成功。
2. 代码提交号、实际命令、环境及 GPU 信息；所有被保留或新训练任务的原始 `manifest.json`、`jobs/`、`logs/`、`supervisor.log` 和对应的 `artifacts/`，保留原批次层级。不要只交单个权重文件。
3. Zebra 须带 `best.pt`、`best.pt.split.json`、转换元数据、事件 CSV、节点和快照映射；EAGLE-Hybrid 带原运行目录、`run.json`、`inference_config.json` 和模型；TFWaveFormer 带 `run.json` 和训练记录。保留所有模型实际依赖的配套文件。
4. 随交付包提供 SHA-256 清单和 B 上项目根目录。记录中可能有绝对路径，迁移时只在副本中重定位，保留原始证据。交付前按四个数据集各 6 项核对，并将成功、超时、未完成分别汇总。
