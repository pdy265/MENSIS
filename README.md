# MENSIS 月尺度地震预测程序 —— 使用说明书

## 一、环境配置

**配置环境及依赖**：

```powershell
conda create -n mensis python=3.10 -y
conda activate mensis
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install numpy==2.2.6 pandas==2.3.3 scipy==1.15.2 scikit-learn==1.7.2 matplotlib==3.10.9 psutil==7.2.2 pyyaml>=5.1
```
注意NVIDIA 驱动 ≥ 550 左右（无独显的机器可不装 torch，程序自动退化为纯 GBM，功能不受影响）

## 二、参数配置（`config.yaml`）

**所有运行参数都集中在与 main.py 同目录的 `config.yaml`**（YAML 格式、支持 `#` 中文注释、逐项带说明），每次运行前只需按需修改 config.yaml。

使用要点：

- 相对路径（`catalog` / `boundary` / `outdir`）按 config.yaml 所在目录解析，也可直接写绝对路径；
- 布尔值写小写 `true` / `false`，"自动"写 `null`；含反斜杠的路径用**单引号**包裹；
- 写错参数名会立刻报错并列出可用参数（防止拼写错误静默生效）；漏写某项时退回内置默认值；
- 多套配置共存：复制一份 yaml（如 `config_河套.yaml`），运行时指定：`python main.py config_河套.yaml`。

| config.yaml 键 | 默认值 | 含义 |
|---|---|---|
| `catalog` | `'data\内蒙古1970年以来MS3地震目录.EQT'` | 输入 EQT 目录 |
| `boundary` | `'data\sheng_nmg.gmt'` | 研究区边界（GMT `.gmt` 或经纬度折线）；置 `''` 则改用 `rectangle` 矩形 |
| `rectangle` | `[107.14, 113.88, 39.99, 41.34]` | 矩形研究区 [lon0, lon1, lat0, lat1]（仅当 boundary 为空时生效；默认河套带） |
| `mag_min` | `3.0` | 目标震级下限（**单个数值，一次只出一个震级档**） |
| **`forecast_months`** | `['2026-12']` | **要预测的月份列表，元素写成 `'YYYY-MM'`；写多个即按时间滚动预测多个月** |
| `outdir` | `'outputs'` | 输出目录 |
| `grid_step` | `0.25` | 网格边长（度） |
| `decluster_on` | `true` | GK 时空窗去余震 |
| `eval_years` | `5` | 判定 τ* 的回放年数（窗口 = 该目标月之前最近的 `12×eval_years` 个日历月） |
| `use_eta` | `false` | 加入最近邻丛集度 η_med_24m（弱活动区建议 `true`） |
| `use_cnn` | `true` | CNN-RNN 震中场融合；无 torch 时自动退化为纯 GBM |
| `w` | `0.9` | 融合权重（GBM 占比） |
| `min_cluster` | `2` | 成圈的最小簇格数：**孤立单格（四周都不是预测区）不成圈、不写进边界文件** |
| `connectivity` | `8` | 报警格点分簇连通方式：8（含对角）或 4（仅共边） |
| `alarm_style` | `'B'` | 轮廓方式：`'A'` 格点阶梯 / `'B'` 光滑包络（默认） / `'both'` 两种都出并给对比图 |
| `alarm_file` | `'预测报警区边界.dat'` | 预测报警区边界文件名 |
| `sigma_smooth` | `1.0` | 方式 B 的平滑强度（格）：0.6 紧贴格点、1.0 圆润、>1.5 会把邻近簇糊在一起 |
| `n_jobs` | `null` | 滚动回放并行度：`null`=自动（CPU 逻辑核数）；`1`=串行（与原实现逐值一致的回退路径）；整数可限核数 |
| `min_catalog_years` | `10` | 目录跨度短于该值时发出警告 |
| `auto_use_longer_catalog` | `true` | 本目录下的目录过短、而别处有同名更长目录时自动改用长的 |

矩形研究区（河套带）示例：设 `boundary: ''`、`rectangle: [107.14, 113.88, 39.99, 41.34]`、`use_eta: true`。

## 三、运行方式

```powershell
conda activate mensis
cd .\Mensis\ 
按需修改 config.yaml 设定参数（不改则用默认值）
运行 python  .\main.py        # use_cnn 默认开启，自动走 GPU
```

## 四、输出文件说明（`outputs\` 文件夹）

程序运行后在 `outdir`（config.yaml 键，默认 `outputs\`，相对 config.yaml 所在目录解析）产出结果文件。以**单个目标月、默认 `alarm_style: 'B'`** 运行为例，正式产出共 **12 个文件**。
```
forecast_map.png / .svg                 下一月目标地震发震位置概率分布及预测区分布图 
预测报警区边界.dat                      GMT画图用的预测边界（GMT 多段闭合多边形）
forecast_field.xyz / .cpt               概率场数据和对应的色标
forecast_alarm_mask.xyz                 报警掩膜
forecast_alarm_cells.txt                报警格点清单
forecast_boundary.txt                   研究区边界文件
forecast_magnitude.csv                  预测时间段内最大震级的分布区间（包括中位数、50%/80% 档区间）
forecast_backcast_Rtau.png/.svg/.csv    回溯的R-τ曲线（展示 τ\* 是怎么定出来的）
```
多目标月时带 `_YYYY-MM` 后缀互不覆盖。`forecast_field.nc` 程序不生成、也不会覆盖。