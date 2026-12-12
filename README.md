> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 钼铜散热基板真空熔渗电导匀度微批分片聚合与批不变系统 (`mocu_infiltrate`)

面向功率半导体封装用钼铜（Mo-Cu）散热基板真空熔渗工艺的批不变数值聚合服务。系统将同一熔渗炉次内多料盘生坯的孔隙率、真空度、保温温度、铜液质量占比与涡流电导率（%IACS）数据，按时间窗切分、掩码对齐、高精度分片归约与微批参数步进，确保单条、微批、合批、乱序与多料盘带填充五种执行形态下的电导匀度均值、方差、参数更新量与校验摘要严格一致。

## 本地纯 Python 快速运行与测试

本工程仅依赖 Python 3.11 标准库，无需安装任何第三方依赖，可直接在本地运行测试与命令行工具：

```bash
# 运行全量单元测试（unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 也可使用 pytest 运行（若本地已安装 pytest）
pytest -q

# 运行端到端炉次示范流程，输出结构化 JSON 诊断
PYTHONPATH=src python3 -m mocu_infiltrate.cli demo

# 运行五态批不变对拍与版本回滚脏批隔离演练
PYTHONPATH=src python3 -m mocu_infiltrate.cli fault-replay

# 运行吞吐、P95 延迟与内存峰值基准测试
PYTHONPATH=src python3 -m mocu_infiltrate.cli bench --items 1000 --batch-size 32

# 启动本地 HTTP API 服务
PYTHONPATH=src python3 -m mocu_infiltrate.cli serve --host 127.0.0.1 --port 18604
```

## 核心架构与模块职责

源码位于 `src/mocu_infiltrate/`，按有向无环依赖划分为 7 个独立子包：

1. `furnace_state`：基于 SQLite WAL 的熔渗参数版本、批次幂等台账、乐观锁检查点与欠渗隔离日志存储。
2. `billet_loader`：多料盘生坯微批切分、左闭右开炉次时间窗过滤、空位填充掩码构造与多片分区。
3. `porosity_align`：钼骨架孔隙率与温压特征平移缩放、热电偶/探头失效哨兵识别隔离、填充零贡献保护。
4. `melt_aggregator`：规范生坯键排序与有理数高精度充分统计量归约，保障跨分片均值、方差与均匀度严格等价。
5. `sinter_stepper`：微批梯度无损累积、聚合后统一 L2 范数裁剪、炉龄衰减步长调度与版本受控检查点提交。
6. `conduct_filter`：跨批电导率偏差门限裁决、欠渗料盘降权隔离、迟到涡流复检批次撤回与版本回滚隔离。
7. `substrate_check`：批前后数值对账摘要、五态等价对拍验证以及线性扩展性时延/内存基线评测。

## HTTP API 端点说明

启动 `serve` 子命令后提供以下 REST JSON 接口：

- `GET /healthz`：健康检查与当前激活工艺版本状态。
- `GET /routes`：列出服务公开路由清单。
- `POST /api/billets/batches`：提交生坯微批数据，返回归一化质量报告、电导匀度归约结果与欠渗裁决。
- `GET /api/billets/checkpoints`：查询指定炉次的最新检查点修订号、参数向量与校验摘要。
- `POST /api/billets/versions/rollback`：将熔渗工艺参数版本回滚至指定版本并隔离旧版本累积状态。
- `POST /api/billets/reconcile`：执行炉次批前后对账或五态批不变等价校验并返回对账报告。

## 可选容器化运行方式

若希望在隔离容器环境中运行 HTTP 服务，可使用仓库自带配置一键拉起：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18604/healthz
docker compose down --remove-orphans
```
