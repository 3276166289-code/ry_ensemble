"""Make ten per-task PNGs and one HTML report from trying results."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "trying" / "results"
FIGS = OUT / "figs"

PROTOS = [
    ("ID_random_holdout", "ID 随机"),
    ("OOD_low_to_high", "低→高"),
    ("OOD_high_to_low", "高→低"),
    ("OOD_low_to_high_10pct", "低→高 10%"),
    ("OOD_high_to_low_10pct", "高→低 10%"),
    ("LOCO_cluster", "LOCO 簇"),
]
TASKS = {
    "matbench_dielectric_ofm": ("介电折射率 n", "dielectric", "n"),
    "matbench_expt_gap_comp": ("实验带隙", "expt_gap", "eV"),
    "matbench_jdft2d_ofm": ("二维剥离能", "jdft2d", "meV/atom"),
    "matbench_log_gvrh_ofm": ("剪切模量对数", "log_gvrh", "log10 GPa"),
    "matbench_log_kvrh_ofm": ("体积模量对数", "log_kvrh", "log10 GPa"),
    "matbench_mp_e_form_ofm": ("DFT 形成能", "mp_e_form", "eV/atom"),
    "matbench_mp_gap_ofm": ("PBE 带隙", "mp_gap", "eV"),
    "matbench_perovskites_ofm": ("钙钛矿形成能", "perovskites", "eV/atom"),
    "matbench_phonons_ofm": ("声子峰位", "phonons", "cm-1"),
    "matbench_steel_ys": ("钢屈服强度", "steels", "MPa"),
}


def fmt_delta(v: float) -> str:
    if abs(v) < 0.05:
        return "0.0%"
    return f"{'降' if v < 0 else '升'} {abs(v):.1f}%"


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="trying/results")
    args = ap.parse_args()
    global OUT, FIGS
    OUT = ROOT / args.dir
    FIGS = OUT / "figs"
    FIGS.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT / "upgrade_cells.csv")
    n_seeds = int(df.seed.nunique())
    df["task_short"] = df.task_id.map(lambda t: TASKS[t][1])
    agg = (df.groupby(["task_id", "split"])
           .agg(mae_base=("mae_base", "mean"), mae_iso=("mae_iso", "mean"),
                mae_ours=("mae_ours", "mean"), lam=("lam", "mean"),
                auc=("domain_auc", "mean"), n_test=("n_test", "mean"))
           .reset_index())
    agg["delta_ours"] = 100 * (agg.mae_ours - agg.mae_base) / agg.mae_base
    agg["delta_iso"] = 100 * (agg.mae_iso - agg.mae_base) / agg.mae_base
    agg["task_short"] = agg.task_id.map(lambda t: TASKS[t][1])
    agg["split_order"] = agg.split.map({s: i for i, (s, _) in enumerate(PROTOS)})
    agg = agg.sort_values(["task_id", "split_order"])
    agg.to_csv(OUT / "summary_by_split.csv", index=False)

    # ---------- 每任务一张图 ----------
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 300,
    })
    GREEN, RED, BLUE = "#009E73", "#D55E00", "#0072B2"
    for task_id, (cn, short, unit) in TASKS.items():
        g = agg[agg.task_id == task_id].set_index("split").loc[[s for s, _ in PROTOS]]
        labels = [lbl for _, lbl in PROTOS]
        y = np.arange(len(PROTOS))[::-1]
        vals = g.delta_ours.to_numpy()
        iso = g.delta_iso.to_numpy()
        mae = g.mae_base.to_numpy()
        max_ours = np.abs(vals).max()
        lim = max(max_ours * 1.42 + 0.5, 5.0)
        iso_plot = np.clip(iso, -lim * 0.92, lim * 0.92)

        fig, ax = plt.subplots(figsize=(8.0, 3.5))
        colors = [GREEN if v < 0 else RED if v > 0 else "#888888" for v in vals]
        ax.barh(y, vals, height=0.56, color=colors, edgecolor="none", zorder=3)
        ax.scatter(iso_plot, y, marker="D", s=26, facecolor="white", edgecolor=BLUE,
                   linewidth=1.1, zorder=5)
        ax.axvline(0, color="#333333", lw=0.8, zorder=4)
        for yi, v in zip(y, vals):
            ha = "right" if v < 0 else "left"
            dx = -lim * 0.018 if v < 0 else lim * 0.018
            ax.text(v + dx, yi, fmt_delta(v), va="center", ha=ha, fontsize=8.3,
                    color="#1f1f1f")
        ax.set_yticks(y, labels, fontsize=8.8)
        ax.tick_params(axis="x", labelsize=7.8)
        ax.set_xlim(-lim, lim)
        ax.set_xlabel("相对基模型 RF 的 ΔMAE%　　左=降低　右=升高", fontsize=8.2, labelpad=4)
        ax.set_title(f"{cn}　{short}　基模型 RF 100 棵 · {n_seeds} 个 seed 平均",
                     loc="left", fontsize=10.5, fontweight="bold", pad=22)
        ax.text(0, 1.035,
                "彩色条 = 升级算法 v2　空心菱形 = 原版 λ=1 校准　超出刻度按边界截断",
                transform=ax.transAxes, fontsize=7.6, color="#555555")

        # 右列：每个协议的基模型 MAE
        trans = ax.get_yaxis_transform()
        ax.text(1.035, 1.02, f"基模型 MAE\n{unit}", transform=trans, fontsize=7.4,
                color="#555555", va="bottom", ha="left", linespacing=1.25)
        for yi, m in zip(y, mae):
            ax.text(1.035, yi, f"{m:.4g}", transform=trans, va="center", ha="left",
                    fontsize=8.6, color="#1f1f1f")

        handles = [Patch(facecolor=GREEN, label="MAE 下降"), Patch(facecolor=RED, label="MAE 上升"),
                   Line2D([0], [0], marker="D", ls="", mfc="white", mec=BLUE, ms=5.5,
                          label="原版 λ=1 校准")]
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.45, -0.17),
                  ncol=3, fontsize=7.6, frameon=False, handletextpad=0.4, columnspacing=1.4)
        fig.savefig(FIGS / f"{short}_upgrade.png", bbox_inches="tight", facecolor="white")
        plt.close(fig)

    # ---------- HTML ----------
    cells_total = len(df)
    meta = dict(
        n_cells=cells_total,
        n_tasks=len(TASKS),
        mean_delta_ours=float(df.delta_ours_pct.mean()),
        mean_delta_iso=float(df.delta_iso_pct.mean()),
        win_ours=int((df.mae_ours < df.mae_base).sum()),
        tie_ours=int((df.mae_ours == df.mae_base).sum()),
        lose_ours=int((df.mae_ours > df.mae_base).sum()),
        win_iso=int((df.mae_iso < df.mae_base).sum()),
        mean_lam=float(df.lam.mean()),
        mean_auc=float(df.domain_auc.mean()),
    )
    tasks_payload = []
    for task_id, (cn, short, unit) in TASKS.items():
        g = agg[agg.task_id == task_id].sort_values("split_order")
        dd = df[df.task_id == task_id]
        tasks_payload.append(dict(
            id=short, name=cn, unit=unit,
            mean_delta=float(g.delta_ours.mean()),
            mean_delta_iso=float(g.delta_iso.mean()),
            wins=int((dd.mae_ours < dd.mae_base).sum()), n=len(dd),
            splits=[dict(
                label=lbl, split=s, n_test=float(r.n_test), mae_base=float(r.mae_base),
                mae_ours=float(r.mae_ours), mae_iso=float(r.mae_iso),
                d_ours=float(r.delta_ours), d_iso=float(r.delta_iso),
                lam=float(r.lam), auc=float(r.auc),
            ) for (s, lbl) in PROTOS for r in [g[g.split == s].iloc[0]]],
        ))
    payload = dict(meta=meta, tasks=tasks_payload)
    html = HTML_TEMPLATE.replace("__DATA__", json.dumps(payload, ensure_ascii=False)).replace("3 个 seed", f"{n_seeds} 个 seed")
    (OUT / "upgrade_report.html").write_text(html, encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    print("figs:", len(list(FIGS.glob("*_upgrade.png"))), "html:", OUT / "upgrade_report.html")


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>升级校准 · 十任务结果</title>
<style>
  :root{
    --bg:#f5f6f8; --card:#ffffff; --line:#e4e7ec; --ink:#1c2430; --muted:#667085;
    --green:#009E73; --red:#D55E00; --blue:#0072B2; --soft:#f2f4f7;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--ink);
    font-family:"Microsoft YaHei","Noto Sans SC",system-ui,-apple-system,"Segoe UI",sans-serif;}
  .wrap{max-width:1180px;margin:0 auto;padding:28px 20px 60px}
  header.top{margin-bottom:18px}
  .eyebrow{font-size:12px;letter-spacing:.14em;color:var(--blue);font-weight:700}
  h1{margin:6px 0 8px;font-size:27px;letter-spacing:-.01em}
  .sub{color:var(--muted);font-size:13.5px;line-height:1.65}
  .formula{display:inline-block;margin-top:10px;background:#eef4fb;border:1px solid #d6e4f3;
    color:#0f4c81;border-radius:9px;padding:6px 12px;font-size:13px}
  .stats{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:18px 0}
  .stat{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 16px}
  .stat .k{font-size:12px;color:var(--muted)}
  .stat .v{font-size:23px;font-weight:750;margin-top:4px;font-variant-numeric:tabular-nums}
  .stat .s{font-size:11.5px;color:var(--muted);margin-top:2px}
  .toolbar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;justify-content:space-between;
    margin:6px 0 16px}
  .seg{display:inline-flex;background:#e9edf2;border-radius:10px;padding:3px}
  .seg button{border:0;background:transparent;padding:7px 15px;border-radius:8px;font-size:13px;
    color:#475467;cursor:pointer;font-family:inherit}
  .seg button.active{background:#fff;color:var(--ink);font-weight:700;box-shadow:0 1px 3px rgba(16,24,40,.12)}
  .legend{font-size:12px;color:var(--muted);display:flex;gap:14px;align-items:center}
  .dot{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px}
  .dia{display:inline-block;width:9px;height:9px;border:1.5px solid var(--blue);
    transform:rotate(45deg);margin-right:5px;background:#fff}
  .grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:14px}
  @media (max-width:900px){.grid{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}}
  .card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:15px 16px 12px;
    box-shadow:0 1px 2px rgba(16,24,40,.04)}
  .card-h{display:flex;align-items:baseline;justify-content:space-between;gap:10px;margin-bottom:10px}
  .card-h .name{font-size:15px;font-weight:750}
  .card-h .id{font-family:ui-monospace,Consolas,monospace;font-size:11px;color:var(--muted);
    margin-left:7px;font-weight:400}
  .card-h .big{font-size:17px;font-weight:750;font-variant-numeric:tabular-nums;white-space:nowrap}
  .row{display:grid;grid-template-columns:86px minmax(120px,1fr) 74px 82px;align-items:center;
    gap:8px;padding:3px 0;font-size:12px}
  .row .lab{color:#344054}
  .row .val{text-align:right;font-variant-numeric:tabular-nums;font-weight:650}
  .row .mbase{text-align:right;color:var(--muted);font-variant-numeric:tabular-nums;font-size:11.5px}
  .track{position:relative;height:16px;background:var(--soft);border-radius:5px;overflow:visible}
  .track::before{content:"";position:absolute;left:50%;top:-2px;bottom:-2px;width:1px;background:#98a2b3;opacity:.7}
  .bar{position:absolute;top:2px;height:12px;border-radius:4px;min-width:2px}
  .bar.neg{right:50%;background:var(--green)}
  .bar.pos{left:50%;background:var(--red)}
  .bar.iso{background:#b8c2cf}
  .row .head{font-size:10.5px;color:var(--muted);font-weight:400}
  .foot{margin-top:16px;font-size:12px;color:var(--muted);line-height:1.7}
  details{margin-top:18px;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 14px}
  summary{cursor:pointer;font-size:13px;font-weight:650;color:#344054}
  table{border-collapse:collapse;width:100%;margin-top:10px;font-size:12px}
  th,td{padding:6px 8px;border-bottom:1px solid #eef0f3;text-align:right;font-variant-numeric:tabular-nums}
  th{color:var(--muted);font-weight:600;background:#fafbfc;position:sticky;top:0}
  td:first-child,th:first-child,td:nth-child(2),th:nth-child(2){text-align:left}
  .up{color:var(--green)} .down{color:var(--red)}
  .tools{font-size:11.5px;color:var(--muted);margin-top:8px}
</style>
</head>
<body>
<div class="wrap">
  <header class="top">
    <div class="eyebrow">升级校准 · 十任务结果</div>
    <h1>测试分布加权 + 分位中位数保序校准 v2</h1>
    <div class="sub">基模型固定 Random Forest 100 棵 · min_samples_leaf 2 · 10 个任务 × 6 协议 × 3 个 seed ·
      零值任务低尾按非零行排序 · 无门控 · 全部数字为本地实测</div>
    <div class="formula">原版　μ + b̂<sub>L2</sub>(r)　→　升级 v2　μ + λ · b̂<sub>med,w</sub>(r)　｜　w 来自无标签测试 X 的密度比，裁剪到 90% 分位 · r 分 10 箱取加权中位数残差再做单调保序 · λ 由内层 5 折 CV 选</div>
  </header>

  <section class="stats" id="stats"></section>

  <div class="toolbar">
    <div class="seg" id="seg">
      <button data-view="ours" class="active">升级算法</button>
      <button data-view="iso">原版校准</button>
      <button data-view="compare">对比</button>
    </div>
    <div class="legend">
      <span><i class="dot" style="background:#009E73"></i>MAE 下降</span>
      <span><i class="dot" style="background:#D55E00"></i>MAE 上升</span>
      <span><i class="dot" style="background:#b8c2cf"></i>原版校准</span>
      <span>悬停看每行明细</span>
    </div>
  </div>

  <main class="grid" id="grid"></main>

  <details>
    <summary>展开全部 60 行明细　每行 3 个 seed 平均</summary>
    <div style="overflow:auto;max-height:520px"><table id="tbl"></table></div>
  </details>

  <div class="foot">注：ΔMAE% 负值为变好。基模型 MAE 是每个协议的 RF 原始预测。
    升级算法不改变基模型，只在测试时做校准。每张卡片的右上角是 6 协议的平均 ΔMAE%。v1 的 L2 保序回归估计条件均值残差，v2 改为分箱加权中位数残差，直接对准 MAE 的条件中位数。
    悬停任意一行可看基模型 MAE、升级后 MAE、原版 MAE、λ 与域分类 AUC。</div>
</div>

<script>
const DATA = __DATA__;
const state = {view: "ours"};
const fmtPct = v => (Math.abs(v) < 0.05 ? "0.0%" : (v < 0 ? "降 " : "升 ") + Math.abs(v).toFixed(1) + "%");
const fmtNum = v => { if (v === 0) return "0"; const a = Math.abs(v);
  if (a >= 100) return v.toFixed(0); if (a >= 10) return v.toFixed(1);
  if (a >= 1) return v.toFixed(3); return v.toFixed(4); };

function renderStats(){
  const m = DATA.meta;
  const cards = [
    {k:"升级 平均 ΔMAE%", v:(m.mean_delta_ours<0?"":"+")+m.mean_delta_ours.toFixed(2)+"%", s:"10 任务 × 6 协议 × 3 seed", cls:"up"},
    {k:"原版 平均 ΔMAE%", v:(m.mean_delta_iso<0?"":"+")+m.mean_delta_iso.toFixed(2)+"%", s:"同一批 μ 的旧校准", cls:m.mean_delta_iso<0?"up":"down"},
    {k:"升级 改善格数", v:m.win_ours+" / "+m.n_cells, s:"降 "+m.win_ours+" · 平 "+m.tie_ours+" · 升 "+m.lose_ours, cls:""},
    {k:"原版 改善格数", v:m.win_iso+" / "+m.n_cells, s:"λ=1 不加权 L2 保序", cls:""},
    {k:"平均 λ", v:m.mean_lam.toFixed(2), s:"内层 CV 选的收缩系数", cls:""},
  ];
  document.getElementById("stats").innerHTML = cards.map(c =>
    `<div class="stat"><div class="k">${c.k}</div><div class="v ${c.cls}">${c.v}</div><div class="s">${c.s}</div></div>`).join("");
}

function rowHTML(sp, maxAbs, view){
  const bits = [];
  const posCss = cls => cls === "neg" ? "right" : "left";
  if (view === "ours" || view === "compare"){
    const cls = sp.d_ours < 0 ? "neg" : "pos";
    const w = Math.min(46, Math.abs(sp.d_ours)/maxAbs*46);
    const style = view === "compare"
      ? `${posCss(cls)}:50%;width:${w}%;top:2px;height:5px`
      : `${posCss(cls)}:50%;width:${w}%`;
    bits.push(`<div class="bar ${cls}" style="${style}"></div>`);
  }
  if (view === "iso" || view === "compare"){
    const cls = sp.d_iso < 0 ? "neg" : "pos";
    const w = Math.min(46, Math.abs(sp.d_iso)/maxAbs*46);
    const style = view === "compare"
      ? `${posCss(cls)}:50%;width:${w}%;top:9px;height:5px`
      : `${posCss(cls)}:50%;width:${w}%`;
    bits.push(`<div class="bar ${view==="compare"?"iso":cls}" style="${style}"></div>`);
  }
  const val = view === "iso" ? sp.d_iso : sp.d_ours;
  const vcls = val < 0 ? "up" : val > 0 ? "down" : "";
  const tip = `基模型 MAE ${sp.mae_base}　升级 ${sp.mae_ours}　原版 ${sp.mae_iso}　λ ${sp.lam.toFixed(2)}　AUC ${sp.auc.toFixed(2)}　测试 ${sp.n_test} 行`;
  return `<div class="row" title="${tip}">
    <div class="lab">${sp.label}</div>
    <div class="track">${bits.join("")}</div>
    <div class="val ${vcls}">${fmtPct(val)}</div>
    <div class="mbase">基 ${fmtNum(sp.mae_base)}</div>
  </div>`;
}

function renderGrid(){
  const view = state.view;
  document.getElementById("grid").innerHTML = DATA.tasks.map(t => {
    const maxOurs = Math.max(1, ...t.splits.map(s => Math.abs(s.d_ours)));
    const maxAbs = Math.max(5, maxOurs * 1.3);
    const headVal = view === "iso" ? t.mean_delta_iso : t.mean_delta;
    const hv = fmtPct(headVal);
    const hcls = headVal < 0 ? "up" : headVal > 0 ? "down" : "";
    const rows = t.splits.map(sp => rowHTML(sp, maxAbs, view)).join("");
    return `<div class="card">
      <div class="card-h"><div><span class="name">${t.name}</span><span class="id">${t.id} · ${t.unit}</span></div>
        <div class="big ${hcls}">${hv}</div></div>
      <div class="row head"><div>协议</div><div></div><div class="val">ΔMAE%</div><div class="mbase">RF 基模型</div></div>
      ${rows}
    </div>`;
  }).join("");
}

function renderTable(){
  const rows = [];
  for (const t of DATA.tasks) for (const s of t.splits) rows.push({t, s});
  rows.sort((a,b) => a.t.id.localeCompare(b.t.id));
  const head = `<tr><th>任务</th><th>协议</th><th>基 MAE</th><th>升级 MAE</th><th>原版 MAE</th>
    <th>升级 Δ%</th><th>原版 Δ%</th><th>λ</th><th>AUC</th><th>测试行</th></tr>`;
  const body = rows.map(({t,s}) => `<tr>
    <td>${t.name} <span style="color:#98a2b3;font-family:monospace">${t.id}</span></td><td>${s.label}</td>
    <td>${fmtNum(s.mae_base)}</td><td>${fmtNum(s.mae_ours)}</td><td>${fmtNum(s.mae_iso)}</td>
    <td class="${s.d_ours<0?"up":"down"}">${s.d_ours.toFixed(2)}</td>
    <td class="${s.d_iso<0?"up":"down"}">${s.d_iso.toFixed(2)}</td>
    <td>${s.lam.toFixed(2)}</td><td>${s.auc.toFixed(2)}</td><td>${s.n_test}</td></tr>`).join("");
  document.getElementById("tbl").innerHTML = head + body;
}

document.getElementById("seg").addEventListener("click", e => {
  const b = e.target.closest("button"); if (!b) return;
  state.view = b.dataset.view;
  document.querySelectorAll("#seg button").forEach(x => x.classList.toggle("active", x === b));
  renderGrid();
});
renderStats(); renderGrid(); renderTable();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
