# path_planning_result_medium_filter

> 使用**中值滤波**对**焊接路径规划结果**做平滑（welding path planning result smoothing）：
> 只对位置序列去噪平顺，**姿态与焊接工艺参数保持原值不变**。
> 待平滑的规划结果由外部模块给出（JSON / CSV / 纯数组），本项目负责解析、滤波、
> 量化评估并输出平滑前后对比图。

* 核心算法、数据读写与绘图降级方案 **零第三方依赖**（只用 Python 标准库）
* 安装 `matplotlib` 后自动输出 PNG 高清对比图（含 3D 轨迹）；未安装时自动降级为
  纯标准库 SVG 矢量对比图，任何环境都能出图
* 92 个单元 / 集成测试全部通过：`python -m unittest discover -s tests -t .`

---

## 1. 需求拆解与实现对照

| 需求 | 实现方式 | 代码位置 |
| --- | --- | --- |
| 使用中值滤波 | 自实现基于排序的中值滤波（窗口内取中值），非线性、保边、抗脉冲噪声 | `median_filter.py` |
| 平滑焊接路径位置 | 对 `positions` 逐轴（x/y/z）中值滤波，输出点数与点序不变 | `smoother.py` |
| 姿态 / 工艺参数不变 | 姿态（rx/ry/rz…）与工艺参数（电流/电压/速度/摆动…）原样透传，并在报告中给出"变化量 = 0"的数值证据 | `smoother.py` + `metrics.py` |
| 规划结果为外部参数 | 兼容 JSON / CSV / 纯数组 / 多种字段别名（`positions`/`points`/`path`/`poses`…） | `data_io.py` |
| 平滑前后对比 | XY 俯视、X/Y/Z 轴曲线、逐点偏差、姿态曲线、抖动、累计弧长共 7~9 个子图 | `visualize.py` |
| 结果可复用 | 平滑结果回写 JSON / CSV，`meta.smoothing` 记录本次滤波参数 | `data_io.py` + `main.py` |

## 2. 目录结构

```
path_planning_result_medium_filter/
├── median_filter.py       # 中值滤波核心算法（1D / 多轴 / 均值滤波对比）
├── smoother.py            # 平滑封装：SmoothConfig + WeldingPathSmoother
├── data_io.py             # 外部规划结果的解析/校验/读写（JSON、CSV、数组）
├── metrics.py             # 评估指标：偏差、RMSE、抖动能量、路径长度、姿态/工艺变化
├── visualize.py           # 对比图：matplotlib(PNG) 与纯标准库(SVG) 双后端
├── main.py                # 命令行入口（单次平滑）
├── run_demo.py            # 一键示例：造数据 → 平滑 → 出图 → 指标表
├── requirements.txt       # 可选依赖（matplotlib / pytest / numpy）
├── data/                  # 示例输入：外部给出的规划结果
│   ├── sample_welding_path.json
│   └── sample_welding_path.csv
├── results/               # 运行产物：平滑结果、指标、对比图
└── tests/                 # 单元测试 + 集成测试（92 个用例）
    ├── test_median_filter.py
    ├── test_smoother.py
    ├── test_data_io.py
    ├── test_metrics.py
    ├── test_visualize.py
    └── test_pipeline.py
```

## 3. 快速开始（零依赖）

```bash
# 方式一：一键示例（推荐先跑这个，自动生成示例数据、结果、对比图与指标表）
python run_demo.py                     # 有 matplotlib 出 PNG，否则自动出 SVG
python run_demo.py --backend svg       # 强制纯标准库 SVG
python run_demo.py --no-plot           # 只算指标、不出图

# 方式二：命令行平滑自己的规划结果
python main.py --input data/sample_welding_path.json --output results
python main.py -i data/sample_welding_path.csv -o results --window 7 --passes 2 --preserve-endpoints 2 --resample-spacing 1.0

# 方式三：作为库调用
python -c "import data_io, smoother; t = data_io.load_trajectory('data/sample_welding_path.json'); s = smoother.WeldingPathSmoother(window=5, preserve_endpoints=2).smooth(t); data_io.save_json(s, 'results/smoothed.json')"

# 运行测试（无需 pytest）
python -m unittest discover -s tests -t .
```

命令行参数（`python main.py -h` 可查看全部）：

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `-i, --input` | 必填 | 规划结果文件：`.json` / `.csv` / `.txt` |
| `-o, --output` | `results` | 输出目录 |
| `--prefix` | `smoothing` | 输出文件名前缀 |
| `-w, --window` | `5` | 中值滤波窗口长度（点数，自动规范化为奇数） |
| `-p, --passes` | `1` | 中值滤波迭代次数 |
| `--boundary` | `nearest` | 边界处理：`nearest` / `reflect` / `constant` / `truncate` |
| `--preserve-endpoints` | `0` | 首尾各保留原始点数（起弧/收弧点保护） |
| `--resample-spacing` | 无 | 弧长重采样间距，使窗口对应"固定弧长"而非"固定点数" |
| `--backend` | `auto` | 绘图后端：`auto` / `matplotlib` / `svg` |
| `--no-plot` / `-q` | 关 | 不出图 / 静默模式（只打印文件路径） |

## 4. 输入格式：外部给出的规划结果

`data_io.parse_trajectory()` 会把下列形态统一成一份内存结构 `WeldingTrajectory`，
字段含义：`positions[i]`、`orientations[i]`、`process[*][i]`、`tags[i]` 一一对应同一条
焊缝的第 i 个采样点。

**（1）JSON（推荐）** —— 见 `data/sample_welding_path.json`

```json
{
  "meta": { "task": "v_groove_butt_joint", "frame": "base_link", "unit": "mm" },
  "positions":    [[0.0, 0.0, 2.0], [2.5, 1.2, 2.4], "..."],
  "orientations": { "format": "euler_xyz_deg", "values": [[0.0, 15.0, 0.7], "..."] },
  "process":      { "weld_current": [180.0, "..."], "weld_voltage": [23.5, "..."],
                    "travel_speed": [8.0, "..."], "weave_amplitude": [3.0, "..."] },
  "process_unit": { "weld_current": "A", "travel_speed": "mm/s" },
  "tags":         ["seam_start", "seam_body", "..."]
}
```

**（2）CSV** —— 表头约定：`x,y,z[,rx,ry,rz][,工艺参数列...][,tag]`；
无表头时只取前 3 列作为位置。

```csv
x,y,z,rx,ry,rz,weld_current,travel_speed,tag
0.000000,0.000000,2.000000,0.000000,15.000000,0.000000,180.000000,8.000000,seam_start
```

**（3）纯数组 / numpy 数组** —— `[[x,y,z], ...]`（或任何带 `tolist()` 的对象）直接传入。

字段别名（无需改上游代码）：

| 语义 | 可识别的键名 |
| --- | --- |
| 位置 | `positions` `position` `points` `path` `trajectory` `traj` `xyz` `xyz_points` `seam_points` `weld_points` `pos` `p` |
| 姿态 | `orientations` `orientation` `euler` `euler_angles` `rotations` `rotation` `rpy` `rpys` `abc` `angles` |
| 工艺 | `process` `process_params` `welding_params` `params`、以及顶层 `weld_current`/`current`/`voltage`/`travel_speed`/`speed`/`weave_amplitude`/`layer`/`pass` … |
| 标签 | `tags` `labels` `segments` |

另外还兼容 **`poses`**（`[x,y,z,rx,ry,rz]` 行向量拼接）形式：
`{"poses": [[0,0,0,0,15,0], ...]}` 会被自动拆成位置 + 姿态。
工艺参数若为单值（如 `"weld_current": 180.0`）会自动广播到全部采样点。

## 5. 中值滤波算法与参数选择

### 5.1 算法

对第 i 个采样点，取以其为中心、长度为 `window`（正奇数）的邻域窗口，输出窗口内
样本的**中值**（偶数个样本时取中间两个的算术平均）：

```
y[i] = median( x[i-half], ..., x[i], ..., x[i+half] ] ) ,  half = (window-1)/2
```

`positions` 是 `N x 3`，因此对 x / y / z **逐轴独立滤波**（`median_filter_columns`），
点数 N 与点序保持不变，方便与原姿态/工艺参数按索引一一对应。

边界处理（`--boundary`）：

| 模式 | 说明 | 适用场景 |
| --- | --- | --- |
| `nearest`（默认） | 越界样本用最近端点复制填充 | 通用；配合 `--preserve-endpoints` 使用最稳 |
| `reflect` | 沿端点镜像（不重复端点） | 端点附近希望更平滑 |
| `constant` | 用 `pad_value` 常量填充 | 需要把端点朝某个参考值收敛 |
| `truncate` | 丢弃越界样本，边界窗口自动收缩 | 不想引入任何虚构数据，但边界平滑效果弱 |

### 5.2 为什么用中值滤波而不是均值/高斯滤波

| 特性 | 中值滤波 | 均值/高斯滤波 |
| --- | --- | --- |
| 脉冲野点（外参抖动、单帧缺失、碰撞退避跳变） | **完全剔除**（只要野点不超过窗口一半） | 被"平均"成一片虚假漂移，污染邻域 |
| 焊缝拐角 / 坡口台阶 | 基本保留（保边特性） | 被磨圆、钝化 |
| 计算复杂度 | O(N·window·log window)，纯排序 | O(N·window) |
| 对高斯白噪声 | 抑制能力弱于均值滤波 | 最优（线性最优估计） |

因此**当规划结果的误差以偶发跳变/野点为主时，中值滤波是更合适的工具**；
若误差是连续高斯噪声，可再叠加一次轻量均值滤波（本项目的 demo 与指标模块
保留了均值滤波实现 `mean_filter` 用于对比验证）。

### 5.3 参数选择建议

* `window`：经验值 **3~9**。窗口长度应明显小于焊缝特征尺度（拐角间距），
  否则拐角会被削平；本项目实测 3→9 抖动下降 84.6%→86.9%，但偏差略增。
* `passes`：默认 1。迭代可继续压噪，但拐角钝化更明显（`test_multiple_passes_reduce_roughness` 验证其单调性）。
* `preserve_endpoints`：焊接场景建议 **≥1**，保证**起弧点/收弧点**与规划位置完全一致
  （引弧位置偏移会直接造成未熔合/咬边）。
* `resample_spacing`：当上游不同焊缝的点距不一致时，用弧长重采样把窗口参数从
  "点数"换算为"固定弧长"，使同一套参数可跨任务复用；重采样后再按原始弧长对应的
  分数索引插值回原始采样位置，点数与点序仍然不变。

## 6. 输出与对比图

`python main.py -i <input> -o results` 会生成：

| 文件 | 内容 |
| --- | --- |
| `smoothing_path.json` | 平滑后完整结果（位置已滤波；姿态/工艺/标签与输入完全一致；`meta.smoothing` 记录参数） |
| `smoothing_path.csv` | 同上，CSV 形式，便于导入机器人示教器/离线编程工具 |
| `smoothing_metrics.json` | 全部评估指标 + 本次使用的参数 |
| `smoothing_comparison.png` / `.svg` | 平滑前后对比图 |

对比图包含的子图（matplotlib 后端 9 个、SVG 后端 8 个，仅少一个 3D 视图）：

1. **XY 俯视轨迹对比**：整体形状是否被改变；
2. **3D 轨迹对比**（仅 PNG）：直观查看空间走向；
3. **X / Y / Z 轴坐标曲线**：逐点抖动是否被抑制；
4. **逐点位置偏差 `||Δp||`**：平滑代价（焊缝偏离规划结果的量）；
5. **姿态角对比**：原始曲线与平滑曲线应**完全重合**，证明姿态未被改动；
6. **二阶差分幅值对比**：几何平顺性改善程度；
7. **累计弧长对比**：路径总长变化。

`results/` 中已包含示例产物：`demo_w3/w5/w7/w9_comparison.svg`、`demo_mean_w5_comparison.svg`。

## 7. 评估指标（`metrics.py`）

| 指标 | 定义 | 工程含义 |
| --- | --- | --- |
| `max_point_deviation` | `max_i ||p'_i - p_i||` | 焊缝偏离规划位置的**上界**（是否超出坡口容差） |
| `max_axis_deviation` / `mean_axis_deviation` | 逐轴 `max|Δ|` / `mean|Δ|` | 分轴偏差，便于定位是哪个方向被改动 |
| `rmse` | 逐轴 RMSE | 整体平滑代价 |
| `roughness_before/after` | `Σ_i ||p_{i+1} - 2p_i + p_{i-1}||²` | 抖动/弯曲能量，越小越平顺 |
| `jitter_reduction_ratio` | `1 - E_after / E_before` | **平滑收益**（百分比） |
| `path_length_before/after/delta` | 折线总长 | 野点被剔除后路径会缩短 |
| `orientation_max_change` | 姿态分量最大变化 | **必须为 0**（姿态不变性检查） |
| `process_max_change` | 工艺参数最大变化 | **必须为 0**（工艺不变性检查） |

## 8. 实测示例结果（`python run_demo.py --regenerate`）

输入：模拟 V 形坡口对接焊缝，120 个采样点、点距 ≈3.2 mm，逐轴高斯噪声 σ=0.35 mm，
另叠加 6% 的脉冲野点（±6 mm 量级）；端点保护 2 点。

| 方法 | 窗口 | max&#124;&#124;Δp&#124;&#124; | mean&#124;Δp&#124; | RMSE | 抖动下降 | 路径长度变化 | 耗时 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 中值滤波 | 3 | 6.2103 | 0.2567 | 0.7479 | **84.61%** | -64.7580 | 0.5 ms |
| 中值滤波 | 5 | 6.2353 | 0.2852 | 0.7600 | **86.51%** | -64.4694 | 0.5 ms |
| 中值滤波 | 7 | 6.2353 | 0.2885 | 0.7622 | **86.81%** | -65.0564 | 0.6 ms |
| 中值滤波 | 9 | 6.2353 | 0.2994 | 0.7653 | **86.91%** | -65.2322 | 0.6 ms |
| 均值滤波（对比） | 5 | 6.7098 | 0.4997 | 0.8980 | 97.33% | -69.7408 | 0.3 ms |
| 中值滤波 + 弧长重采样 1.0 mm | 5 | 1.3446 | 0.1174 | 0.2425 | 43.39% | -32.8254 | 1.7 ms |

读表要点：

* **抖动下降 84%~87%**：路径显著平顺；`max||Δp|| ≈ 6.2 mm` 全部来自被剔除的野点本身
  （`|Δp|` 统计的是"平滑后 vs 规划结果"，野点被修正即体现为大偏差），而
  `mean|Δp| ≈ 0.29 mm` 说明**绝大多数正常点几乎没被移动**；
* **均值滤波的 `mean|Δp|` 是中值滤波的 1.75 倍**（0.4997 vs 0.2852）：
  均值滤波把野点"摊"到了邻域点上，这正是焊接路径平滑要避免的；
* **姿态变化 = 0、工艺变化 = 0**：`run_demo.py` 中直接断言校验通过；
* 弧长重采样模式把窗口换算成 5 mm 弧长（比 5 个点 ≈ 16 mm 更窄），因此平滑更保守、
  偏差更小、抖动下降幅度也更低——正好说明"窗口对应弧长"这一参数语义。

## 9. 局限与工程注意事项

1. **中值滤波不是"万能去噪"**：对连续高斯噪声的抑制弱于均值/高斯滤波；若误差以
   随机抖动为主，建议先确认噪声类型，或"中值去野点 + 一次轻量均值"级联。
2. **拐角会被削平**：窗口应明显小于拐角间距；对 L 形/多段焊缝建议分段（按 `tags`
   或焊缝编号）分别平滑，或对拐角点使用 `preserve_endpoints` 同类的"保护点"策略。
3. **只处理末端位置序列**：本项目不做轨迹规划的重新参数化、不减点、不做速度规划，
   输出的点数与点序与输入严格一致，交由下游（速度规划/插补）处理。
4. **弧长重采样会改变采样点的物理含义**：`resample_spacing` 模式输出的点仍在原
   采样位置（按原始弧长分数索引回插），但当原始点距远大于 `spacing` 时，野点会被
   插值成"帐篷形"，其抑制效果取决于窗口弧长，需按现场标定。
5. **单位一致性**：`resample_spacing`、偏差阈值等均与输入位置单位（默认 mm）一致。

## 10. 依赖与测试

```bash
# 核心功能：零依赖（Python >= 3.8，已在 3.14 上验证）
python run_demo.py --no-plot
python main.py -i data/sample_welding_path.json -o results --no-plot

# 可选：PNG 高清对比图 / pytest 运行器 / numpy 输入
pip install -r requirements.txt

# 全部测试（92 个用例：算法、封装、数据解析、指标、绘图、端到端 CLI/示例）
python -m unittest discover -s tests -t .
# 或
python -m pytest tests -q
```

测试覆盖要点：

| 测试文件 | 覆盖内容 |
| --- | --- |
| `test_median_filter.py` | 中值定义、野点剔除、线性信号不变、4 种边界、行列滤波、非法参数 |
| `test_smoother.py` | 参数规范化、点数不变、端点保护、多迭代单调性、弧长重采样、多轴选择、姿态/工艺零改动、入参不被修改 |
| `test_data_io.py` | JSON/CSV 往返、无表头 CSV、字段别名、`poses` 拆分、标量工艺参数广播、异常输入、注释校验 |
| `test_metrics.py` | 偏差/RMSE/长度/抖动/变化量指标与报告格式 |
| `test_visualize.py` | 子图结构、SVG 文件内容与合法性、后端分派、目录自动创建 |
| `test_pipeline.py` | `main.py` 端到端（JSON/CSV 输入、静默模式、错误码）、`run_demo.py` 端到端 |

## 11. 交付自检清单

* [x] 中值滤波自实现（`median_filter.py`，含多轴与边界策略），未使用 SciPy/OpenCV
* [x] 平滑仅作用于位置：姿态与工艺参数逐点校验变化量为 0
* [x] 输入支持外部给出的 JSON / CSV / 数组及多种字段别名
* [x] 输出平滑后结果（JSON/CSV）、指标（JSON）与平滑前后对比图（PNG/SVG）
* [x] 一键示例 `run_demo.py` 可复现全部图表与数据
* [x] 92 个单元/集成测试通过；核心零依赖，任何环境可跑



