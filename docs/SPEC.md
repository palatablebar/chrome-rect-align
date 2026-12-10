# 规格说明（chrome_rect_align）

## 1. 输入数据契约

### 1.1 挂具采样记录（`JigCurrentSample`）

| 字段 | 类型 | 说明 |
| --- | --- | --- |
| `tank_id` | `str` | 整流槽编号（如 `TANK-CR01`） |
| `shard_id` | `str` | 整流采集分片编号（如 `SHARD-A`） |
| `jig_id` | `str` | 阳极挂具编号（如 `JIG-001`） |
| `sample_seq` | `int` | 分片内递增序号 |
| `sample_ts_ms` | `int` | 采样时间戳（毫秒） |
| `current_density_ma` | `float \| None` | 电流密度（mA/dm²），支持高基线偏置；`None`/`NaN`/`Inf`/`-999.0` 视为无效哨兵 |
| `bath_temp_c` | `float \| None` | 铬酐槽液温度（℃） |
| `cathode_area_dm2` | `float` | 阴极受镀面积（dm²），须 `> 0`，空位可为 `0.0` |
| `is_dummy_cathode` | `bool` | 是否为陪镀件/空挂具；为 `True` 时零贡献隔离 |
| `active_mask` | `bool` | 有效位掩码；为 `False` 时零贡献隔离 |

### 1.2 因果时间水位规则

- 每次批接入携带 `watermark_ms`（若未指定则取当前批次中显式配置上限）。
- 严格满足 `sample_ts_ms <= watermark_ms` 的样本才允许进入当前计算窗；超出水位的样本归入 `future_quarantined` 列表，不得影响槽位均值、方差、梯度或烧焦权重。

## 2. 数值对齐与边界不变式

1. **五态数值等价不变式**：同一组有效采样在逐条流式、微批切分、整批聚合、随机乱序、多槽位分片五种模式下，归约得到的 `mean_cd`、`std_cd`、逻辑步更新后 `clipped_grad` 与烧焦归一权重最大绝对误差须 `< 1e-12`。
2. **掩码零贡献不变式**：向任意有效批次中插入任意数量的空挂具（`is_dummy_cathode=True`）、掩码关闭（`active_mask=False`）或缺失哨兵记录，槽位 `active_count`、`mean_cd`、`std_cd`、梯度和有效挂具烧焦权重必须与未插入前完全一致。
3. **高基线与零方差不变式**：当输入具有 `10^8` 级基准偏置与 `10^-2` 级微幅波动时，计算方差不得因大数相消坍塌为零或负数；当所有有效样本完全相同时，`std_cd == 0.0` 且归一化分数恒为 `0.0`。
4. **极值防溢不变式**：当边角烧焦原始分值同时包含 `+1200.0` 与 `-1200.0` 时，归一权重必须全部有限、非负且求和等于 `1.0`（误差 `< 1e-12`）。

## 3. 持久化与并发协议

- 数据库路径可配置为本地文件路径或 `:memory:`，文件模式下默认启用 WAL 模式。
- 写事务统一使用 `BEGIN IMMEDIATE`，防止多写者读改写竞态。
- **整批原子入账**：一次挂具上报中所有槽位在同一个写事务内全部成功或全部回滚（all-or-nothing）。任一槽位触发乐观锁或摘要冲突时，整批回滚，`jig_commits`、`jig_batch_ledger` 与 `tank_checkpoints` 均不产生半批残留；整流梯度步仅在事务成功落库后推进，事务回滚时步计数与累积缓冲保持入账前状态，被拒批次由现场按原 `commit_key` 补报。
- **有界锁等待期限**：写锁等待受 `lock_wait_timeout_ms`（默认 5000ms）约束，超时后整批拒绝并返回 `BatchLockTimeoutError`（HTTP 409 `batch_lock_timeout`，携带 `resubmission_required`），不无限期阻塞上报线程；等待时长通过响应字段 `lock_wait_ms` 回传。
- `commit_key` 幂等：
  - 首次批次提交写入 `jig_batch_ledger` 与每槽 `jig_commits`，并推进各 `tank_checkpoints.state_version`。
  - 相同 `commit_key` 且 `payload_digest` 一致时返回幂等结果，`state_version`、统计量与整流步计数不变（预览缓冲被丢弃，不重复推进整流步）。
  - 相同 `commit_key` 但 `payload_digest` 不一致时拒绝整批并抛出冲突错误。
- 乐观锁：调用方按槽传入 `expected_state_versions` 且任一槽与库内当前版本不符时，整批事务回滚并抛出乐观锁错误。
- 版本回滚：切换到历史 `rule_version` 后，下游归一化、梯度累积与烧焦仲裁立即采用目标版本参数，槽位读取目标版本对应的隔离检查点，不受废弃版本数据干扰。
- **乱序与中断续跑等价**：分片归约满足交换律与结合律，高基线下乱序分片到达或中断后分批续跑，收敛后的槽况（均值、方差、烧焦权重）与整流输出与整批一次入账一致（误差 `< 1e-12`）。
- **有界内存**：仅保留单批槽级摘要与固定窗口审计记录（含 `jig_batch_ledger` 批次账本），峰值内存随单批规模线性 `O(N)` 增长，不保留全量历史样本矩阵。

## 4. CLI 与 HTTP 契约

### 4.1 CLI 子命令

- `python3 -m chrome_rect_align.cli demo`（别名 `run`）：输出包含 `active_rule_version`、`parity_max_delta`、`tanks`、`quarantined_future`、`burn_quarantined`、`checkpoint_digest` 的 JSON。
- `python3 -m chrome_rect_align.cli bench --items N --batches B`：输出 `items`、`batches`、`throughput_items_per_sec`、`p95_latency_ms`、`peak_memory_kb`、`bytes_per_item` 的 JSON。
- `python3 -m chrome_rect_align.cli fault-replay`（别名 `fuzz`）：执行 7 项核心故障与等价校验并输出逐项结果 JSON，全部通过返回退出码 `0`。
- `python3 -m chrome_rect_align.cli serve --host 0.0.0.0 --port 8000`：启动多线程标准库 HTTP 服务。

### 4.2 HTTP 端点

- `GET /healthz` -> `200 {"status": "ok", "active_rule_version": ...}`
- `GET /routes` -> `200 {"routes": [...]}`
- `POST /api/v1/plating/jigs` -> `200`（成功/幂等重放，响应含 `batch_commit_key`、`lock_wait_ms` 与每槽 `tanks`） / `400`（参数错误） / `409`（乐观锁或摘要冲突 `conflict`；锁等待超时 `batch_lock_timeout` 并提示现场补报）
- `GET /api/v1/plating/state` -> `200 {"active_rule": ..., "checkpoints": [...]}`
- `GET /api/v1/plating/audit` -> `200 {"commits": [...], "batch_commits": [...], "summary": {...}}`
- `POST /api/v1/plating/rollback` -> `200 {"previous_version": ..., "active_version": ...}` / `404`（目标版本不存在）
- `POST /api/v1/plating/retract` -> `200 {"retracted": true, "checkpoint": ...}` / `404`（记录不存在）
- 未知路径 -> `404 {"error": "not_found", "path": ...}`

## 5. 二期演进接口兼容约定

- `JigCurrentSample` 新增字段需提供向后兼容默认值，避免破坏已有 JSON 载荷。
- `bath_rule_versions` 新增扩展状态（如影子验证）不得改变现有 `ACTIVE` 单版本约束。
- 增量对账快照须独立建表并通过 `rule_version` 关联，不改动 `tank_checkpoints` 主键结构。
