# Ours 建边方案

在项目根目录运行。两种方案共用训练好的核值模型和历史聚合图上的 BFS，切换时无需重新训练。

| 参数 | 建边规则 | 返回点集 |
| --- | --- | --- |
| `--edge-strategy legacy`（默认） | 原有传播算法，二跳读取历史 T-PPR | 保留全部 BFS 候选点 |
| `--edge-strategy paper` | 按剩余支持缺口调用 x-operator，两跳都用当前 T-PPR | 删除降至 k 以下的点，仅保留查询点所在的连通分量 |

## 单次查询

```bash
.venv/bin/python -m community.generated_edges 30 7 137 \
  --slices-dir data/Email/time_slices/step_302400_window_604800 \
  --checkpoint models/Email/Ours/best.pt --device cpu --edge-strategy paper
```

三个位置参数依次为查询顶点、k 和从 0 开始的最后一个观测快照编号。输出中的 `bfs_candidate_count` 是建边前候选点数，`community_size` 是最终点数。论文版按目标核值降序处理，核值相同或候选分数相同时按顶点 ID 升序选择。查询点不在候选集或被删除时返回空社区。

## 评估

```bash
.venv/bin/python -m scripts.evaluate_communities Email Ours --edge-strategy paper --describe
.venv/bin/python -m scripts.evaluate_communities_batch --methods Ours --edge-strategy paper --dry-run
```

上面两条命令只查看计划。移除对应的预览选项即可评估。批量评估中该参数只影响 Ours。历史 33 项对比任务也可用 `scripts.run_batch2` 的 `--edge-strategy` 参数选择方案。恢复和补测沿用原方案，旧记录按 `legacy` 解释。两套 T-PPR 缓存分开存储。

## Python 接口

```python
from methods.edge_generation import generate_edges

result = generate_edges(
    candidates, predicted_coreness, k, q=q, strategy="paper",
    scores_for_node=current_scores.__getitem__,
)
```

`current_scores[v]` 是按目标顶点汇总的当前 Top-s T-PPR 原始分数。原方案还需要传入 `influences_for_node`、`query_time` 和 `historical_scores`。评估时使用 `result.nodes` 与 `result.edges`。调整后的核值只对本次查询有效，不回写模型预测缓存。
