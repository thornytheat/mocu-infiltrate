# 系统架构与模块设计文档 (DESIGN)

## 1. 模块分层与有向无环依赖 (DAG)

`mocu_infiltrate` 遵循严格单向依赖与公开门面隔离原则：任何子包跨模块调用仅允许引用目标子包的 `__init__`、`contracts` 或 `service`，严禁穿透访问内部算法内核文件。

```text
furnace_state (SQLite WAL 版本/台账/乐观锁存储)    billet_loader (微批切分/填充掩码/时间窗)
        |                                                |
        +-----------------------+------------------------+
                                v
                  porosity_align (孔隙率温压归一化/哨兵与填充隔离)
                                |
                                v
                  melt_aggregator (规范键排序与有理数确定性分片归约)
                                |
                    +-----------+-----------+
                    v                       v
         sinter_stepper              (共享契约与状态)
       (微批无损累积/裁剪/调度)             |
                    |                       |
                    +-----------+-----------+
                                v
                  conduct_filter (跨批电导门限/欠渗隔离/撤回/回滚守卫)
                                |
                                v
                  substrate_check (批前后对账/五态对拍/线性性能基准)
                                |
                    +-----------+-----------+
                    v                       v
                  cli.py                http_api.py
```

## 2. 各子包详细设计

### 2.1 `furnace_state`
- `contracts.py`：定义 `FurnaceRuleVersion`、`BatchLedgerEntry`、`CheckpointRecord`、`QuarantineRecord` 以及 `IdempotencyConflictError`、`OptimisticLockError`、`VersionMismatchError`、`UnknownVersionError`。
- `wal_repo.py`：封装 `sqlite3` WAL 模式连接管理、建表迁移、原子事务及条件更新语句（`WHERE checkpoint_key = ? AND revision = ?`）。支持 `:memory:` 与本地文件路径。
- `service.py`：提供规则版本注册/查询/激活/回滚、批次幂等登记、批次撤回状态迁移、检查点乐观锁保存与隔离记录写入。

### 2.2 `billet_loader`
- `contracts.py`：定义 `BilletReading`、`FurnaceWindow`、`TrayMicroBatch`、`ShardPartition`。
- `tray_sharding.py`：实现左闭右开时间窗过滤、按 `(billet_sn, tray_slot, sample_ts)` 的规范键提取、定长补零填充与 `valid_mask` 生成、以及多料盘均衡分片函数。
- `service.py`：暴露面向流式与批式调用的加载器服务，支持构造确定性乱序与多片带填充测试载体。

### 2.3 `porosity_align`
- `contracts.py`：定义 `AlignedBillet`、`AlignedMicroBatch`、`SentinelReport`。
- `skeleton_norm.py`：执行传感器有效性校验（拦截非有限值、断偶低温、负真空、越界孔隙率、越界铜含量及越界电导率）、基于规则版本的平移缩放、对数压强平滑以及安全下限保护。
- `service.py`：绑定当前规则版本执行微批对齐，保证失效与填充位产生严格零贡献。

### 2.4 `melt_aggregator`
- `contracts.py`：定义 `ExactStatsAccumulator`、`ShardAggregate`、`UniformityEstimate`。
- `exact_reduce.py`：将有效生坯的权重、电导率、电导率平方（以固定有理锚点平移后精确计算以消除高精度展开冗余）及四维归一化特征转为精确有理数累加，提供可交换、可结合的 `merge_aggregates` 操作与稳定 SHA-256 摘要计算。
- `service.py`：封装单批归约、多分片树形/串行合并与均一性估计输出。

### 2.5 `sinter_stepper`
- `contracts.py`：定义 `ControlParams`、`MicrobatchGradAccum`、`StepUpdateReport`。
- `curve_stepper.py`：计算每微批针对四维熔渗控制参数的精确有理数梯度分子与有效权重分母；支持多个微批梯度累积器的精确合并；仅在统一收口时执行均值化、L2 范数裁剪和炉龄衰减学习率更新。
- `service.py`：维护绑定 `version_id` 的炉次微批累积器，在 `accumulate` 与 `finalize_step` 时强制校验 `furnace_state` 激活版本一致，并通过乐观锁持久化检查点。

### 2.6 `conduct_filter`
- `contracts.py`：定义 `DriftDecision`、`TrayAuditResult`、`RetractionReceipt`、`RollbackReport`。
- `eddy_arbiter.py`：实现跨批电导率偏移裁决、按料盘粒度的欠渗检测与降权过滤逻辑，以及从已提交台账精确扣除撤回批次统计量的复算内核。
- `service.py`：协同 `sinter_stepper` 与 `furnace_state` 执行欠渗料盘隔离登记、迟到涡流复检批次撤回、规则版本回滚以及陈旧版本微批拦截。

### 2.7 `substrate_check`
- `contracts.py`：定义 `ReconcileReport`、`FiveModeReplayReport`、`BenchmarkReport`。
- `service.py`：串联全链路 6 个子包，执行批前后对账校验、五态批不变对拍、版本回滚隔离演练以及带 `tracemalloc` 峰值统计的吞吐/P95 延迟基线测试。

## 3. CLI 与 HTTP API 接口层

- `cli.py`：基于 `argparse` 提供 `demo`、`bench`、`fault-replay`、`serve` 四个子命令，均输出机器可读的结构化 JSON。
- `http_api.py`：基于 `http.server.ThreadingHTTPServer` 与无副作用路由分发器实现 `GET /healthz`、`GET /routes`、`POST /api/billets/batches`、`GET /api/billets/checkpoints`、`POST /api/billets/versions/rollback`、`POST /api/billets/reconcile`。

## 4. 二期演进预留边界

1. **多炉联合参数同步**：`FurnaceRuleVersion` 与 `CheckpointRecord` 已携带版本标签与确定性摘要，二期可直接基于只读快照接入多机台参数对比而不改动现有表结构。
2. **自定义传感校验策略插件**：`porosity_align` 通过独立规则契约接收参数，后续可按材料牌号（如 Mo70Cu30 / Mo85Cu15）扩展独立上下限配置。
3. **异步回放审计任务**：`substrate_check` 的对账与五态复核均为无全局锁的纯状态驱动调用，未来可直接挂接后台工作线程队列。
