# -*- coding: utf-8 -*-
"""月尺度地震活动性预测程序入口（双击即可运行；全部参数在同目录 config.yaml）。

预测目标：config.yaml 的 forecast_months 里显式指定的月份（一个或多个，多个月按时间滚动预测）
  1) 逐月逐格发震位置概率图（蓝虚线 = 前 τ* 报警格点围成的预测区）
  2) 画图数据（xyz / cpt / 报警格点 / 边界 / R-τ 回放）
  3) 该月最大震级：中位数 + 50% 区间 + 80% 区间
  4) 预测报警区边界.dat：GMT 多段（">" 分段）闭合多边形，一个预测区一段

为什么目标月要显式指定：目录里可能有些月份根本没有目标震级以上的地震（月份有缺口），
所以不能靠"目录最后一条记录的时间"推断要预测哪个月。

无数据泄露：每个目标月的 GBM 训练样本、格点特征、τ* 判定窗口、震级区间的训练期与
校准期，都只用该月**之前**的数据；目标月自身及其之后的观测结果一律不参与拟合。

======================= 参数全部在 config.yaml =======================
目录、边界、预测月份、模型、报警区分圈、并行度等所有参数都在与本文件同目录的
config.yaml 里（YAML 格式、支持 # 中文注释、逐项有说明）。改行为只需改 config.yaml，
本文件不用动，每次运行也不需要再调整。
也可以指定别的配置文件（多套研究区配置共存时很方便）：
    python main.py  路径\到\其他配置.yaml

输出文件（outdir 下；单目标月用下列原名，多目标月时前缀自动加 _YYYY-MM）：
  forecast_map.png/.svg                该月发震位置概率图（蓝虚线即 .dat 里的那套轮廓）
  预测报警区边界.dat                   预测报警区边界（GMT 多段闭合多边形，一个预测区一段）
  预测报警区边界_A格点轮廓.dat / _B光滑.dat / forecast_alarm_style_compare.png/.svg
                                       alarm_style='both' 时的额产出
  forecast_field.xyz / forecast_field.cpt / forecast_alarm_cells.txt / forecast_alarm_mask.xyz
  forecast_boundary.txt                研究区边界折线（图中灰线）
  forecast_magnitude.csv               该月最大震级中位数与 50%/80% 区间
  forecast_backcast_Rtau.png/.svg/.csv 该目标月的 R-τ 回放曲线与 τ* 判定数据

下游 GMT 出图（画预测报警区）：
  gmt psxy 预测报警区边界.dat -R%R% -J%J% -F -W1.2p,blue,dash -O -K >> 震中分布图.ps
"""
import os
import re
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE_DIR)

# ---- 消除 joblib/loky 在 Windows 11 24H2+ 上的物理核数探测告警 ----
# 现象：训练 GBM 时屏幕打印
#   UserWarning: Could not find the number of physical cores ... [WinError 2] 系统找不到指定的文件。
# 再加一串 File "..." 调用栈。这不是本程序的错误：sklearn 的 HistGradientBoosting 会问 joblib
# "有几个物理核"，joblib 1.4.2 在 Windows 上是用命令 `wmic CPU Get NumberOfCores /Format:csv` 去查，
# 而 Windows 11 24H2 起系统里已经没有 wmic.exe，于是子进程抛 FileNotFoundError（WinError 2）；
# joblib 捕获后打印 UserWarning，并用 traceback.print_tb 直接把调用栈写到 stderr
# （所以只用 warnings.filterwarnings 压不住那几行 File）。功能与计算结果都不受影响，joblib 退回逻辑核数。
# 提前把物理核数告诉它，loky 就走"尊重用户设置"分支、不再调用外部命令。
# 注意：LOKY_MAX_CPU_COUNT 必须严格小于逻辑核数才生效，所以这里对上限做了 -1 的处理。
if "LOKY_MAX_CPU_COUNT" not in os.environ:
    try:
        import psutil
        _n_physical = int(psutil.cpu_count(logical=False) or 0)
    except Exception:
        _n_physical = 0                                   # 没装 psutil 就退回估算
    if _n_physical < 1:
        _n_physical = max(1, (os.cpu_count() or 2) // 2)
    _n_logical = int(os.cpu_count() or _n_physical)
    os.environ["LOKY_MAX_CPU_COUNT"] = str(min(_n_physical, max(1, _n_logical - 1)))

from scripts import catalog_io, forecast

# ======================= 配置读取（参数全部在 config.yaml） =======================

# 内置默认值：config.yaml 里缺省某项时退回这里；每项的含义详见 config.yaml 内注释。
DEFAULT_CONFIG = {
    "catalog": os.path.join("data", "内蒙古1970年以来MS3地震目录.EQT"),
    "boundary": os.path.join("data", "sheng_nmg.gmt"),
    "rectangle": [107.14, 113.88, 39.99, 41.34],   # [lon0, lon1, lat0, lat1]，河套带
    "mag_min": 3.0,
    "forecast_months": ["2026-12"],
    "outdir": "outputs",
    "grid_step": 0.25,
    "decluster_on": True,
    "eval_years": 5,
    "use_eta": False,
    "use_cnn": True,
    "w": 0.9,
    "min_cluster": 2,
    "connectivity": 8,
    "alarm_style": "B",
    "alarm_file": "预测报警区边界.dat",
    "sigma_smooth": 1.0,
    "n_jobs": None,
    "min_catalog_years": 10,
    "auto_use_longer_catalog": True,
}

_MONTH_RE = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")


def _fail(msg):
    raise SystemExit("[错误] %s" % msg)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _load_config(path=None):
    """读取 config.yaml（path 缺省时用与 main.py 同目录的 config.yaml）。

    缺项退回 DEFAULT_CONFIG；无法识别的参数名或非法取值立刻报错（防止拼写错误
    静默生效）；catalog / boundary / outdir 的相对路径按配置文件所在目录解析。
    """
    if path is None:
        path = os.path.join(BASE_DIR, "config.yaml")
    path = os.path.abspath(path)
    if not os.path.isfile(path):
        _fail("找不到配置文件：%s" % path)
    try:
        import yaml
    except ImportError:
        _fail("读取 config.yaml 需要 PyYAML，请先安装：pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        _fail("%s 顶层应为「键: 值」映射" % path)
    unknown = sorted(str(k) for k in set(raw) - set(DEFAULT_CONFIG))
    if unknown:
        _fail("%s 中有无法识别的参数：%s（请检查拼写；可用参数见该文件内注释）"
              % (path, "、".join(unknown)))
    cfg = dict(DEFAULT_CONFIG)
    cfg.update(raw)

    # ---- 逐项类型与取值校验 ----
    for key in ("decluster_on", "use_eta", "use_cnn", "auto_use_longer_catalog"):
        if not isinstance(cfg[key], bool):
            _fail("%s 应为 true / false（小写）" % key)
    if not _is_num(cfg["mag_min"]) or cfg["mag_min"] <= 0:
        _fail("mag_min 应为正数（目标震级下限）")
    if not isinstance(cfg["forecast_months"], (list, tuple)) or not cfg["forecast_months"]:
        _fail("forecast_months 应为非空列表，元素写成 'YYYY-MM'")
    for m in cfg["forecast_months"]:
        if not (isinstance(m, str) and _MONTH_RE.match(m)):
            _fail("forecast_months 元素应为 'YYYY-MM' 字符串，收到：%r" % (m,))
    cfg["forecast_months"] = [str(m) for m in cfg["forecast_months"]]
    if not _is_num(cfg["grid_step"]) or cfg["grid_step"] <= 0:
        _fail("grid_step 应为正数（网格边长，度）")
    if not _is_int(cfg["eval_years"]) or cfg["eval_years"] < 1:
        _fail("eval_years 应为 ≥1 的整数")
    if not _is_num(cfg["w"]) or not (0.0 <= cfg["w"] <= 1.0):
        _fail("w 应为 0—1 之间的数（GBM 融合权重）")
    if not _is_int(cfg["min_cluster"]) or cfg["min_cluster"] < 1:
        _fail("min_cluster 应为 ≥1 的整数")
    if cfg["connectivity"] not in (4, 8):
        _fail("connectivity 只能为 4（仅共边）或 8（含对角）")
    if cfg["alarm_style"] not in ("A", "B", "both"):
        _fail("alarm_style 只能为 'A' / 'B' / 'both'")
    if not _is_num(cfg["sigma_smooth"]) or cfg["sigma_smooth"] <= 0:
        _fail("sigma_smooth 应为正数（方式 B 平滑强度，格）")
    if cfg["n_jobs"] is not None and (not _is_int(cfg["n_jobs"]) or cfg["n_jobs"] < 1):
        _fail("n_jobs 应为 null（自动）或 ≥1 的整数")
    if not _is_int(cfg["min_catalog_years"]) or cfg["min_catalog_years"] < 1:
        _fail("min_catalog_years 应为 ≥1 的整数")
    rect = cfg["rectangle"]
    if (not isinstance(rect, (list, tuple)) or len(rect) != 4
            or any(not _is_num(x) for x in rect)):
        _fail("rectangle 应为 [lon0, lon1, lat0, lat1] 四个数")
    for key in ("catalog", "boundary", "outdir", "alarm_file"):
        if not isinstance(cfg[key], str):
            _fail("%s 应为字符串" % key)
    if not cfg["alarm_file"].strip():
        _fail("alarm_file 不能为空")

    # ---- 相对路径按配置文件所在目录解析 ----
    cfg_dir = os.path.dirname(path)
    for key in ("catalog", "boundary", "outdir"):
        v = cfg[key]
        if v and not os.path.isabs(v):
            cfg[key] = os.path.normpath(os.path.join(cfg_dir, v))
    print("[配置] 已加载：%s" % path, flush=True)
    return cfg


def _catalog_info(path):
    """目录条数与年份跨度（用于长度检查）。"""
    import pandas as pd
    d = catalog_io.read_eqt(path)
    if not len(d):
        return 0, 0, 0
    t = pd.to_datetime(d.time)
    return len(d), int(t.min().year), int(t.max().year)


def _resolve_catalog(path, min_years, auto_longer):
    """检查目录长度；太短且别处有同名更长目录时提示并改用长的（可用开关关闭）。"""
    candidates = [path]
    for alt in (os.path.join(BASE_DIR, "..", "程序_月尺度地震预测", "data", os.path.basename(path)),
                os.path.join(BASE_DIR, "data", os.path.basename(path))):
        if os.path.isfile(alt) and alt not in candidates:
            candidates.append(alt)
    infos = []
    for c in candidates:
        if os.path.isfile(c):
            try:
                infos.append((c,) + _catalog_info(c))
            except Exception as e:
                print("[警告] 目录 %s 解析失败：%s" % (c, e), flush=True)
    if not infos:
        raise SystemExit("[错误] 找不到可用的地震目录文件：%s" % path)

    def span(x):
        return x[3] - x[2] + 1                       # 目录年份跨度
    best = max(infos, key=span)
    use = infos[0]
    if auto_longer and span(best) > span(use) and span(use) < min_years:
        print("[提示] %s 只有 %d 条、跨度 %d—%d（不足 %d 年），训练与校准会退化；"
              "改用更长的同名目录：%s（%d 条，%d—%d）" % (
                  use[0], use[1], use[2], use[3], min_years,
                  best[0], best[1], best[2], best[3]), flush=True)
        print("      正式使用前建议把长目录复制到本程序 data\\ 下，保持文件夹自洽。", flush=True)
        use = best
    print("使用目录：%s  （%d 条，%d—%d 年）" % (use[0], use[1], use[2], use[3]), flush=True)
    if span(use) < min_years:
        print("[警告] 目录跨度仅 %d 年（<%d 年）：τ* 与震级区间的样本量偏小，结果仅供参考。" % (
            span(use), min_years), flush=True)
    return use[0]


def main(cfg):
    catalog = _resolve_catalog(cfg["catalog"], cfg["min_catalog_years"],
                               cfg["auto_use_longer_catalog"])
    if cfg["boundary"]:
        polys = catalog_io.read_boundary(cfg["boundary"])
        box = catalog_io.boundary_box(polys)
    else:
        lon0, lon1, lat0, lat1 = (float(x) for x in cfg["rectangle"])
        polys = [catalog_io.np.array([[lon0, lat0], [lon1, lat0],
                                      [lon1, lat1], [lon0, lat1], [lon0, lat0]])]
        box = (lon0, lon1, lat0, lat1)
    print("研究区外接矩形：lon %.2f—%.2f, lat %.2f—%.2f；多边形 %d 个" % (
        box[0], box[1], box[2], box[3], len(polys)))
    print("目录：%s；目标震级 M≥%.1f；预测月份 %s；网格 %.2f°；回放 %d 年；去余震 %s；CNN %s；轮廓方式 %s" % (
        catalog, cfg["mag_min"], "、".join(cfg["forecast_months"]), cfg["grid_step"],
        cfg["eval_years"], cfg["decluster_on"], cfg["use_cnn"], cfg["alarm_style"]), flush=True)
    print("输出目录：%s；并行进程数：%s" % (cfg["outdir"], cfg["n_jobs"]), flush=True)
    forecast.run(catalog, polys, box, cfg["mag_min"], cfg["outdir"],
                 forecast_months=cfg["forecast_months"], prefix="forecast",
                 use_cnn=cfg["use_cnn"], w=cfg["w"],
                 use_eta=cfg["use_eta"], decluster_on=cfg["decluster_on"],
                 eval_years=cfg["eval_years"], step=cfg["grid_step"], min_cluster=cfg["min_cluster"],
                 alarm_style=cfg["alarm_style"], connectivity=cfg["connectivity"],
                 sigma_smooth=cfg["sigma_smooth"], alarm_file=cfg["alarm_file"],
                 n_jobs=cfg["n_jobs"])


if __name__ == "__main__":
    _cfg_path = sys.argv[1] if len(sys.argv) > 1 else None
    main(_load_config(_cfg_path))