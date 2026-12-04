# 共享权重检查点验证 Demo

Flask + NumPy 的小型演示：词嵌入 `embed` 与输出层 `head` 共享同一份权重
（`head == embed.T`），另有一块初值数值相同、但完全独立的权重 `bias`。

## 运行

```bash
docker compose up --build
# 打开 http://localhost:5000
```

本地（不依赖 Docker，Python ≥ 3.10）：

```bash
python -m pip install -r requirements.txt
DATA_DIR=/tmp/shared-weight-demo FLASK_SECRET_KEY=dev \
  gunicorn --bind 0.0.0.0:5000 --workers 1 --threads 4 app.wsgi:app
```

测试：

```bash
python -m pytest -q tests/
```

新增的交错/失败注入测试在 `tests/test_export_race.py`，会用线程、事件门控和
monkeypatch 模拟慢导出与写盘失败。

## 模型与梯度

- 前向：`h = x @ embed + x @ bias`，`logits = h @ head`（`head = embed.T`）。
- 6 条固定 one-hot 样本、固定目标 `(id+1) % V`、全批量交叉熵、SGD lr=0.5。
- 共享权重只更新一次：`embed ← embed − lr·(g_embed + g_headᵀ)`，
  随后 `head ← embed.T`（不再单独更新 `head`）。
- 独立权重照常：`bias ← bias − lr·g_bias`。
- 已用中心差分核对：合并梯度与 bias 梯度相对全批量均值损失的最大误差约 5e-9。

## 检查点

| 格式 | 内容 | 大小（第 0 步 / 第 2 步） |
|---|---|---|
| 全量 NPZ | `embed`、`head`、`bias` 三个数组，旧脚本可逐数组读取 | 1224 B / 1224 B |
| 共享权重 NPZ | `tied_weights`（唯一共享数组）、`__binding__`（JSON）、`bias` | 828 B / 1062 B |

- 共享版用 `np.savez_compressed` 写出，避免 ZIP 条目开销抵消省下的数组；
  理论上省去一份 `embed.npy`（288 B）加上压缩收益。
- 加载共享版：以 `tied_weights` 为唯一事实来源派生 `embed` 与 `head`，
  两者不可能互相矛盾；缺 `bias` 时保留当前模型的独立权重。
- 加载全量版：数组中缺少、形状不符，或 `embed.T` 与 `head` 不相等
  （容差 1e-7）时**拒绝加载并保留当前模型**，页面给出最大绝对差与原因。

## 页面功能

- 训练 1 步、重置、导出两种格式、下载 NPZ、上传 NPZ。
- 展示检查点大小与每个数组的字节数。
- “导出 → 加载 → 续训对比”：从同一文件加载后训练 2 步，与不中断连续训练
  2 步（同一组样例梯度）比较，逐数组显示最大绝对差、共享绑定复检、
  独立权重与共享权重的偏离、梯度范数。
- 导出后若又训练过，对比会显示“检查点与当前模型不同步”及漂移量。

## 导出的并发、版本与原子性（修复点）

旧实现的导出在请求线程里直接 `path.write_bytes(...)` 覆盖固定路径，并且
把请求开始时读到的整份会话状态在导出后整体写回。在 1 worker / 4 线程下
存在两类问题：

1. **迟到的旧导出把模型退回旧步数**：导出请求先读到第 1 步状态，后台/并发
   窗口里第 2 步训练已提交；导出完成时把手里的旧状态整份写回，训练更新被
   覆盖（丢失更新）。
2. **写一半失败损坏上一份检查点**：直接覆写 `<sid>-<fmt>.npz`，写入中途
   失败会留下截断文件，而元数据仍指向旧记录。

现在的实现（`app/exporting.py` + `app/app.py`）：

- **提交即快照**：`POST /export` 只做一件事——在 `StateStore` 锁内原子地
  分配序号并快照当时的 `step/embed/bias`，随后交给守护线程生成 NPZ。
  工作线程只写“导出产物 + 导出元数据”，**从不回写模型字段**；训练、重置、
  上传加载都通过 `StateStore.update` 在同一把锁内做读-改-写，因此并发训练
  不会被导出覆盖。
- **记录与文件严格对应**：元数据里的 `step` 就是快照步数；`bytes` 与
  `arrays` 大小取自落盘后的真实文件；发布前再把文件读回，用
  `load_npz` + 逐数组 `max_abs_diff == 0` 校验权重确实等于快照，否则按失败
  处理、不提交记录。元数据还带 `version(=序号)`、`sha256`、归档文件名。
- **原子发布 + 不可变版本**：先写同目录临时文件（`mkstemp`），`flush` +
  `fsync`，校验 ZIP，再 `os.replace` 到唯一归档名
  `exports/<sid>/<fmt>-seqNNNN-<jobid8>.npz`。失败时删除临时文件；旧版本
  产物永不被新导出覆盖或删除。
- **下载传完旧版**：`/download?fmt=...` 解析当前已提交记录对应的唯一文件；
  也支持 `/download?job=<job_id>` 精确下载某一版。`send_file` 在视图内
  打开该文件句柄；即使之后新版已提交，已开始的下载仍从不可变旧 inode
  完整传完。已有上一份记录时下载**不等待**任何进行中的新导出；仅在“第一次
  导出且记录尚未提交”的经典顺序下短暂等待该任务完成，以保持旧测试/旧用法
  同步语义。
- **失败可见且保留上次成功**：任务状态机 `queued/running/succeeded/failed/
  cancelled`，失败原因写入任务对象与 `state.last_export_error`（带中文
  原因），页面任务卡与红色横幅展示；`state.exported[fmt]` 与旧产物原样保留，
  下载仍是上一份完好文件。新增 `GET /export/jobs` 与
  `GET /export/job/<id>` JSON 状态接口，页面底部有极小原生 JS 轮询，任务
  终态后自动刷新出记录/失败横幅（无 JS 时手动刷新即可）。
- **重置作废旧导出**：重置先 `manager.cancel_session(sid)` 标记所有未完成
  任务，再在锁内把 `export_epoch` 加一、删除整个会话产物目录并写回初始
  状态。工作线程在生成前后与提交时三次核对 epoch；epoch 不匹配的提交返回
  `void`，已写出的产物被删除，任务置为 `cancelled`。重置后新导出使用新
  epoch，正常提交。
- **单调记录**：同一 `(sid, fmt)` 只有序号更大的成功任务能成为当前记录；
  迟到的旧任务即使成功也标记 `superseded`，其产物仍可经 job id 下载。
- 两种 NPZ 格式、`/verify` 续训对比、上传加载与拒绝逻辑全部保留；
  `/verify` 在没有记录时会内联同步导出一次，保持“点一下就对比”的旧行为。

## 实测

- `pytest -q tests/`：**24 passed**（原 14 个测试全部未改即通过；新增
  `tests/test_export_race.py` 10 个交错/失败/重置测试，连续 5 次全绿）。
- 新增自测覆盖：异步导出记录步数与实际文件大小/权重一致；门控慢导出
  （导出停在生成阶段）期间完成 2 次训练，导出提交的仍是第 1 步快照、
  当前模型保持第 3 步；持有下载响应体不读，期间提交新版，旧响应逐字节等于
  v1；生成函数抛错 / `os.replace` 失败 / `os.fsync` 失败三种写入失败下，
  上次记录与文件 sha256 不变、临时文件清理、页面显示原因、重试成功且旧版
  仍可按 job 下载；重置门控中的导出后任务为 `cancelled`、状态回到第 0 步、
  epoch 递增、无 NPZ 残留、重置后新导出成功；任务接口跨会话 404；
  3 训练线程 ×2 步 + 8 下载线程与门控导出交错，36 步计数精确、60 次下载
  全部为合法 NPZ。
- 用与 Dockerfile 相同的入口与参数（`gunicorn --workers 1 --threads 4
  app.wsgi:app`，`DATA_DIR=/tmp/demo-final`、compose 同款
  `FLASK_SECRET_KEY`）实跑并通过真实 HTTP 冒烟：重置→训练 2 步→两种格式
  异步导出→轮询任务→页面记录“第 2 步”、全量 1224 B、共享版 1062 B；
  下载的两种 NPZ 均可被 NumPy 读取，记录权重与对应步数逐数组差为 0；
  `/verify` 两种格式两步后差异均为 0。
- 另跑了一个真实 socket 交错脚本（线程化 Werkzeug 服务 + 注入门控）：
  25/25 项检查通过，包含“v2 生成期间的下载拿到 v1”“v2 提交后被挂起的
  旧下载仍完整收到 v1（1224 B）”“v2 文件权重恰为第 1 步”“重置使 v3
  作废且磁盘无残留”。
- 上传 `head` 与 `embed.T` 相差 9 的 NPZ：加载被拒绝，提示“已保留当前模型”，
  通过前后会话状态比对确认 `embed`/`bias` 未变化（原测试仍通过）。

## 未完成 / 限制

- **本沙箱没有 Docker CLI、守护进程或 `/var/run/docker.sock`**（当前本身是
  容器内的 uid 1001 进程，无 root），因此无法实际执行 `docker compose up`；
  `docker-compose.yml` 已通过 YAML 解析与静态核对，Dockerfile 未改，其固定
  依赖（Flask 3.1.0 / NumPy 2.3.5 / gunicorn 23.0.0）已在本机 Python 3.11
  按 `requirements.txt` 安装验证。服务改用与镜像 `CMD` 完全相同的 gunicorn
  命令、1 worker/4 线程与相同环境变量实测（见上）。在有 Docker 的机器上
  `docker compose up --build` 即可在 http://localhost:5000 复现同一页面。
- 任务注册表为进程内结构（与“单容器、gunicorn 1 worker”的既有约束一致）；
  进程重启后任务卡片清空，但已提交的导出元数据与版本化文件在 `DATA_DIR`
  （compose 命名卷 `/data`）中持久，下载与续训对比不受影响。不做多副本共享。
- 状态存为单容器本地 JSON（`/data`），无鉴权、无 CSRF token，仅适合本地使用。
