"""
题目五：组合优化
====================================================
场景：从 N=300 只股票（模拟选股池）中构建组合，
      最大化 alpha 同时满足行业、个股、换手等约束。

方法：
  - 线性规划（LP） ：纯最大化预期收益
  - 二次规划（QP） ：均值-方差优化（加分项）
  - 软约束松弛     ：不可行情形的处理
求解器：CLARABEL（默认）、OSQP、SCS、HIGHS（性能对比）

可行性分析（为何 N=300）
  单股上限 1%，sum(w)=1 要求至少 100 只持仓
  N=300 >> 100，优化空间充裕；N=100 时只剩等权解，无法优化
"""

import numpy as np
import pandas as pd
import cvxpy as cp
import time
import warnings
warnings.filterwarnings("ignore")


# ============================================================
# 第一部分：模拟数据生成
# ============================================================

def generate_data(N=300, K=10, seed=42):
    """
    生成模拟投资组合优化数据

    设计说明
    --------
    - N=300（类似沪深300选股池），K=10（申万一级行业数量取整）
    - 基准权重：对数正态 sigma=0.5，避免单股权重远超 1% 导致不可行
    - 协方差矩阵：Barra 式因子模型 Σ = B F Bᵀ + D
    - 行业分配：分层随机，保证每行业股票数大致均匀

    参数
    ----
    N : 股票数（选股池大小），需 N ≥ 100 才有优化空间
    K : 行业数
    seed : 随机种子

    返回
    ----
    dict，键包括：
      alpha_scores      (N,)   预测得分
      industry_matrix   (N,K)  行业哑变量
      benchmark_weights (N,)   基准权重（市值加权模拟）
      prev_weights      (N,)   上期持仓（初始等权）
      cov_matrix        (N,N)  协方差矩阵
      stock_ids         list[str]
      industry_names    list[str]
    """
    rng = np.random.default_rng(seed)

    # ---- Alpha 得分（标准正态）----
    alpha_scores = rng.standard_normal(N)

    # ---- 行业分配：分层随机，保证各行业股数均匀 ----
    base = N // K
    extra = N % K
    counts = np.array([base + (1 if i < extra else 0) for i in range(K)])
    industry_assignments = np.concatenate([
        np.full(c, k) for k, c in enumerate(counts)
    ])
    rng.shuffle(industry_assignments)

    industry_matrix = np.zeros((N, K))
    for i, ind in enumerate(industry_assignments):
        industry_matrix[i, int(ind)] = 1

    # ---- 基准权重：对数正态 sigma=0.5（单股权重约 0.1%–0.8%，无单只超 1%）----
    market_caps = rng.lognormal(mean=0.0, sigma=0.5, size=N)
    benchmark_weights = market_caps / market_caps.sum()

    # ---- 上期持仓：等权（上期无持仓参考时合理的初始值）----
    prev_weights = np.ones(N) / N

    # ---- 协方差矩阵（Barra 因子模型 Σ = B F Bᵀ + D）----
    B = industry_matrix * rng.uniform(0.5, 1.5, K)   # N×K 行业因子暴露
    F = np.diag(rng.uniform(0.01, 0.04, K))           # K×K 行业因子协方差
    D = np.diag(rng.uniform(0.002, 0.01, N))           # N×N 特质风险
    cov_matrix = B @ F @ B.T + D

    stock_ids      = [f"S{i+1:03d}" for i in range(N)]
    industry_names = [f"Ind{k+1:02d}" for k in range(K)]

    return {
        "alpha_scores":      alpha_scores,
        "industry_matrix":   industry_matrix,
        "benchmark_weights": benchmark_weights,
        "prev_weights":      prev_weights,
        "cov_matrix":        cov_matrix,
        "stock_ids":         stock_ids,
        "industry_names":    industry_names,
        "N": N,
        "K": K,
    }


# ============================================================
# 第二部分：核心约束优化（LP，线性目标）
# ============================================================

def optimize_portfolio(
    alpha_scores,
    industry_matrix,
    benchmark_weights=None,
    prev_weights=None,
    max_stock_weight=0.01,
    industry_deviation=0.01,
    max_turnover=None,
    solver=cp.CLARABEL,
    verbose=False,
):
    """
    带约束的组合优化（最大化预期收益）

    数学模型（LP）
    ---------------
        max   αᵀw
        s.t.  1ᵀw = 1                              满仓
              w ≥ 0                                禁止做空
              w ≤ max_stock_weight                 单股上限（1%）
              |Qᵀw - Qᵀw_bench| ≤ δ               行业偏离（Q 为行业矩阵）
              Σ|w - w_prev| ≤ τ                   换手率（可选）

    换手率绝对值线性化：引入辅助变量 δᵢ ≥ 0
        δᵢ ≥ wᵢ - w_prev,i
        δᵢ ≥ w_prev,i - wᵢ
        Σδᵢ ≤ max_turnover

    参数
    ----
    benchmark_weights : None 时使用等权基准
    max_turnover      : 双边换手率上限；None 时不约束
    solver            : cvxpy 求解器对象

    返回
    ----
    dict：status / weights / objective / solve_time / feasible
    """
    N = len(alpha_scores)
    if benchmark_weights is None:
        benchmark_weights = np.ones(N) / N

    bench_ind = industry_matrix.T @ benchmark_weights     # (K,) 基准行业权重

    w = cp.Variable(N, name="w")
    objective = cp.Maximize(alpha_scores @ w)

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= max_stock_weight,
        industry_matrix.T @ w - bench_ind <=  industry_deviation,
        industry_matrix.T @ w - bench_ind >= -industry_deviation,
    ]

    if prev_weights is not None and max_turnover is not None:
        delta = cp.Variable(N, nonneg=True, name="delta")
        constraints += [
            delta >= w - prev_weights,
            delta >= prev_weights - w,
            cp.sum(delta) <= max_turnover,
        ]

    prob = cp.Problem(objective, constraints)
    t0 = time.perf_counter()
    try:
        prob.solve(solver=solver, verbose=verbose)
        elapsed = time.perf_counter() - t0
    except Exception as exc:
        return {
            "status": "error", "weights": None, "objective": None,
            "solve_time": time.perf_counter() - t0,
            "feasible": False, "message": str(exc),
        }

    if prob.status in ("optimal", "optimal_inaccurate"):
        wv = np.clip(w.value, 0, None)
        wv /= wv.sum()
        return {
            "status":     prob.status,
            "weights":    wv,
            "objective":  float(prob.value),
            "solve_time": elapsed,
            "feasible":   True,
        }
    return {
        "status":     prob.status,
        "weights":    None,
        "objective":  None,
        "solve_time": elapsed,
        "feasible":   False,
        "message":    f"求解器状态：{prob.status}",
    }


# ============================================================
# 第三部分：软约束松弛版本（不可行情形的处理）
# ============================================================

def optimize_portfolio_relaxed(
    alpha_scores,
    industry_matrix,
    benchmark_weights=None,
    prev_weights=None,
    max_stock_weight=0.01,
    industry_deviation=0.01,
    max_turnover=None,
    penalty=1000.0,
    solver=cp.CLARABEL,
):
    """
    软约束松弛版本：行业 / 换手率约束引入惩罚项。

    当硬约束不可行（如市场状态突变、约束过严）时，
    将硬约束改为惩罚项，保证问题始终可解：

        max  αᵀw - P·Σsᵢₙd - P·s_to
        s.t. |Qᵀw - Qᵀw_bench| ≤ δ + sᵢₙd  （sᵢₙd ≥ 0）
             Σ|w - w_prev| ≤ τ + s_to        （s_to ≥ 0）

    penalty 越大 → 约束违约代价越高 → 越接近原硬约束结果。
    """
    N = len(alpha_scores)
    K = industry_matrix.shape[1]
    if benchmark_weights is None:
        benchmark_weights = np.ones(N) / N

    bench_ind = industry_matrix.T @ benchmark_weights
    w     = cp.Variable(N, name="w")
    s_ind = cp.Variable(K, nonneg=True, name="s_ind")

    obj = alpha_scores @ w - penalty * cp.sum(s_ind)
    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= max_stock_weight,
        industry_matrix.T @ w - bench_ind <=  industry_deviation + s_ind,
        industry_matrix.T @ w - bench_ind >= -(industry_deviation + s_ind),
    ]

    if prev_weights is not None and max_turnover is not None:
        s_to  = cp.Variable(nonneg=True, name="s_to")
        delta = cp.Variable(N, nonneg=True)
        constraints += [
            delta >= w - prev_weights,
            delta >= prev_weights - w,
            cp.sum(delta) <= max_turnover + s_to,
        ]
        obj = obj - penalty * s_to

    prob = cp.Problem(cp.Maximize(obj), constraints)
    prob.solve(solver=solver)

    wv = np.clip(w.value, 0, None)
    wv /= wv.sum()
    return {
        "status":         prob.status,
        "weights":        wv,
        "objective":      float(prob.value),
        "industry_slack": s_ind.value,
        "relaxed":        True,
    }


# ============================================================
# 第四部分：均值-方差优化（QP，加分项）
# ============================================================

def optimize_mean_variance(
    alpha_scores,
    cov_matrix,
    industry_matrix,
    benchmark_weights=None,
    prev_weights=None,
    max_stock_weight=0.01,
    industry_deviation=0.01,
    max_turnover=None,
    risk_aversion=1.0,
    solver=cp.CLARABEL,
):
    """
    均值-方差组合优化（二次规划 QP）

    数学模型
    --------
        max   αᵀw - (λ/2) · wᵀΣw
        s.t.  与 optimize_portfolio 相同的线性约束

    λ（risk_aversion）越大 → 越偏向低风险（最小方差）
    λ → 0             → 退化为纯 LP（最大 alpha）

    参数
    ----
    risk_aversion : 风险厌恶系数 λ（默认 1.0）
    cov_matrix    : (N,N) 协方差矩阵（须为半正定）
    其余参数同 optimize_portfolio
    """
    N = len(alpha_scores)
    if benchmark_weights is None:
        benchmark_weights = np.ones(N) / N

    bench_ind = industry_matrix.T @ benchmark_weights
    w         = cp.Variable(N, name="w")
    risk      = cp.quad_form(w, cp.psd_wrap(cov_matrix))  # wᵀΣw
    objective = cp.Maximize(alpha_scores @ w - (risk_aversion / 2) * risk)

    constraints = [
        cp.sum(w) == 1,
        w >= 0,
        w <= max_stock_weight,
        industry_matrix.T @ w - bench_ind <=  industry_deviation,
        industry_matrix.T @ w - bench_ind >= -industry_deviation,
    ]

    if prev_weights is not None and max_turnover is not None:
        delta = cp.Variable(N, nonneg=True)
        constraints += [
            delta >= w - prev_weights,
            delta >= prev_weights - w,
            cp.sum(delta) <= max_turnover,
        ]

    prob = cp.Problem(objective, constraints)
    t0 = time.perf_counter()
    prob.solve(solver=solver)
    elapsed = time.perf_counter() - t0

    if prob.status in ("optimal", "optimal_inaccurate"):
        wv  = np.clip(w.value, 0, None)
        wv /= wv.sum()
        ret = float(alpha_scores @ wv)
        vol = float(np.sqrt(wv @ cov_matrix @ wv))
        return {
            "status":           prob.status,
            "weights":          wv,
            "portfolio_return": ret,
            "portfolio_vol":    vol,
            "sharpe_approx":    ret / vol if vol > 0 else np.nan,
            "solve_time":       elapsed,
            "feasible":         True,
        }
    return {
        "status": prob.status, "weights": None,
        "feasible": False, "solve_time": elapsed,
    }


# ============================================================
# 第五部分：求解器性能对比（加分项）
# ============================================================

def compare_solvers(data, with_turnover=False, n_repeat=5):
    """
    对比 CLARABEL / OSQP / SCS / HIGHS 求解时间与精度
    """
    candidates = ["CLARABEL", "OSQP", "SCS", "HIGHS"]
    available  = set(cp.installed_solvers())
    solvers    = [s for s in candidates if s in available]

    rows = []
    for name in solvers:
        solver_obj = getattr(cp, name)
        times, objs = [], []
        status = "N/A"
        for _ in range(n_repeat):
            res = optimize_portfolio(
                data["alpha_scores"],
                data["industry_matrix"],
                benchmark_weights=data["benchmark_weights"],
                prev_weights=data["prev_weights"] if with_turnover else None,
                max_turnover=0.20 if with_turnover else None,
                solver=solver_obj,
            )
            times.append(res["solve_time"])
            objs.append(res["objective"] if res["feasible"] else np.nan)
            status = res["status"]

        rows.append({
            "求解器":       name,
            "状态":         status,
            "目标值":       f"{np.nanmean(objs):.6f}",
            "均值耗时(ms)": f"{np.mean(times)*1000:.2f}",
            "最优耗时(ms)": f"{np.min(times)*1000:.2f}",
        })

    return pd.DataFrame(rows)


# ============================================================
# 第六部分：结果分析辅助
# ============================================================

def analyze_weights(weights, data):
    """计算组合关键统计量"""
    ind_mat   = data["industry_matrix"]
    bench_w   = data["benchmark_weights"]
    ind_names = data["industry_names"]

    port_ind  = ind_mat.T @ weights
    bench_ind = ind_mat.T @ bench_w
    deviation = port_ind - bench_ind

    hhi = float(np.sum(weights ** 2))
    ind_df = pd.DataFrame({
        "行业":   ind_names,
        "组合%":  port_ind  * 100,
        "基准%":  bench_ind * 100,
        "偏离%":  deviation * 100,
    })
    return {
        "持仓股票数":      int(np.sum(weights > 1e-6)),
        "最大个股权重":    f"{weights.max():.4%}",
        "权重之和":        f"{weights.sum():.8f}",
        "有效持股数(1/HHI)": f"{1/hhi:.1f}",
        "行业分布":        ind_df,
    }


# ============================================================
# 主程序
# ============================================================

if __name__ == "__main__":
    SEP = "=" * 70

    # ------------------------------------------------------------------
    # Step 1  模拟数据
    # ------------------------------------------------------------------
    print(SEP)
    print("题目五：组合优化  完整演示")
    print(SEP)

    print("\n[Step 1] 生成模拟数据  (N=300 只股票，K=10 个行业)")
    data = generate_data(N=300, K=10, seed=42)
    bw   = data["benchmark_weights"]
    print(f"  股票数 N={data['N']}，行业数 K={data['K']}")
    print(f"  Alpha 均值={data['alpha_scores'].mean():.4f}，标准差={data['alpha_scores'].std():.4f}")
    print(f"  单股基准权重  最大={bw.max():.4%}  最小={bw.min():.4%}  均值={bw.mean():.4%}")
    ind_bw = data["industry_matrix"].T @ bw
    print(f"  行业基准权重  最大={ind_bw.max():.2%}  最小={ind_bw.min():.2%}")
    print(f"  N x 单股上限 = {data['N']} x 1% = {data['N']*0.01:.0%}  >> 100%，优化空间充裕 [OK]")

    # ------------------------------------------------------------------
    # Step 2  基础优化（LP，无换手率约束）
    # ------------------------------------------------------------------
    print(f"\n[Step 2] 基础组合优化（LP，行业偏离±1%，单股≤1%，无换手率约束）")
    res_base = optimize_portfolio(
        data["alpha_scores"],
        data["industry_matrix"],
        benchmark_weights=data["benchmark_weights"],
        max_stock_weight=0.01,
        industry_deviation=0.01,
        solver=cp.CLARABEL,
    )

    assert res_base["feasible"], f"基础优化不可行：{res_base.get('message')}"
    print(f"  求解状态   : {res_base['status']}")
    print(f"  目标值（预期α）: {res_base['objective']:.6f}")
    print(f"  求解耗时   : {res_base['solve_time']*1000:.2f} ms")

    stats = analyze_weights(res_base["weights"], data)
    print(f"  持仓股票数 : {stats['持仓股票数']}")
    print(f"  最大个股权重: {stats['最大个股权重']}")
    print(f"  权重之和   : {stats['权重之和']}")
    print(f"  有效持股数 : {stats['有效持股数(1/HHI)']}")

    ind_df = stats["行业分布"]
    max_dev = ind_df["偏离%"].abs().max()
    print(f"\n  行业权重 & 偏离（单位 %）：")
    print(ind_df.round(3).to_string(index=False))
    print(f"\n  最大行业偏离 = {max_dev:.4f}%（约束 ≤ 1.0000%）", end="  ")
    assert max_dev <= 1.0 + 1e-4, "行业偏离约束违反！"
    print("[PASS]")

    print("\n  持仓前 10（按权重降序）：")
    wdf = pd.DataFrame({
        "股票":  data["stock_ids"],
        "行业":  [data["industry_names"][int(np.argmax(data["industry_matrix"][i]))]
                  for i in range(data["N"])],
        "Alpha": data["alpha_scores"].round(4),
        "权重":  [f"{x:.4%}" for x in res_base["weights"]],
    }).sort_values("Alpha", ascending=False).head(10)
    print(wdf.to_string(index=False))

    # ------------------------------------------------------------------
    # Step 3  带换手率约束（双边 ≤ 20%）
    # ------------------------------------------------------------------
    print(f"\n[Step 3] 带换手率约束（双边换手率 ≤ 20%，上期为等权）")
    res_to = optimize_portfolio(
        data["alpha_scores"],
        data["industry_matrix"],
        benchmark_weights=data["benchmark_weights"],
        prev_weights=data["prev_weights"],
        max_stock_weight=0.01,
        industry_deviation=0.01,
        max_turnover=0.20,
        solver=cp.CLARABEL,
    )

    if res_to["feasible"]:
        actual_to = float(np.sum(np.abs(res_to["weights"] - data["prev_weights"])))
        print(f"  求解状态      : {res_to['status']}")
        print(f"  目标值        : {res_to['objective']:.6f}  "
              f"（vs 无换手约束 {res_base['objective']:.6f}，"
              f"代价 {res_base['objective'] - res_to['objective']:.6f}）")
        print(f"  实际双边换手率: {actual_to:.4%}（约束 ≤ 20.0000%）", end="  ")
        assert actual_to <= 0.20 + 1e-6, "换手率约束违反！"
        print("[PASS]")
        print(f"  持仓股票数    : {analyze_weights(res_to['weights'], data)['持仓股票数']}")
    else:
        print(f"  原问题不可行（{res_to.get('message')}）→ 启动软约束松弛…")
        res_rel = optimize_portfolio_relaxed(
            data["alpha_scores"],
            data["industry_matrix"],
            benchmark_weights=data["benchmark_weights"],
            prev_weights=data["prev_weights"],
            max_stock_weight=0.01,
            industry_deviation=0.01,
            max_turnover=0.20,
            penalty=1000.0,
        )
        print(f"  松弛版状态    : {res_rel['status']}")
        print(f"  各行业松弛量  : {np.round(res_rel['industry_slack']*100, 4)} %")

    # ------------------------------------------------------------------
    # Step 4  主动演示：过严约束 → 不可行 → 软约束处理
    # ------------------------------------------------------------------
    print(f"\n[Step 4] 不可行情形演示：换手率限为 0.1%（几乎不允许调仓）")
    res_inf = optimize_portfolio(
        data["alpha_scores"],
        data["industry_matrix"],
        benchmark_weights=data["benchmark_weights"],
        prev_weights=data["prev_weights"],
        max_stock_weight=0.01,
        industry_deviation=0.01,
        max_turnover=0.001,          # 故意设极严约束
        solver=cp.CLARABEL,
    )
    if not res_inf["feasible"]:
        print(f"  硬约束不可行（状态：{res_inf['status']}），启动软约束松弛…")
        res_rel2 = optimize_portfolio_relaxed(
            data["alpha_scores"],
            data["industry_matrix"],
            benchmark_weights=data["benchmark_weights"],
            prev_weights=data["prev_weights"],
            max_stock_weight=0.01,
            industry_deviation=0.01,
            max_turnover=0.001,
            penalty=1000.0,
        )
        actual_to2 = float(np.sum(np.abs(res_rel2["weights"] - data["prev_weights"])))
        print(f"  软约束松弛版状态  : {res_rel2['status']}")
        print(f"  实际换手率        : {actual_to2:.4%}（允许少量违约，由惩罚项控制）")
        print(f"  最大行业松弛量    : {res_rel2['industry_slack'].max()*100:.4f}%")
    else:
        print(f"  意外可行，目标值 = {res_inf['objective']:.6f}")

    # ------------------------------------------------------------------
    # Step 5  均值-方差优化（QP，不同 λ）
    # ------------------------------------------------------------------
    print(f"\n[Step 5] 均值-方差优化（QP），不同风险厌恶系数 λ 的有效前沿")
    hdr = f"  {'λ':>5}  {'预期收益':>8}  {'组合波动率':>10}  {'近似夏普':>8}  {'持仓数':>6}  {'耗时ms':>7}"
    print(hdr)
    print("  " + "-" * (len(hdr)-2))
    for lam in [0.05, 0.5, 1.0, 2.0, 5.0, 20.0]:
        r = optimize_mean_variance(
            data["alpha_scores"],
            data["cov_matrix"],
            data["industry_matrix"],
            benchmark_weights=data["benchmark_weights"],
            risk_aversion=lam,
            solver=cp.CLARABEL,
        )
        if r["feasible"]:
            n_act = int(np.sum(r["weights"] > 1e-6))
            print(f"  {lam:>5.2f}  {r['portfolio_return']:>8.4f}  "
                  f"{r['portfolio_vol']:>10.6f}  "
                  f"{r['sharpe_approx']:>8.4f}  "
                  f"{n_act:>6}  {r['solve_time']*1000:>7.2f}")

    # ------------------------------------------------------------------
    # Step 6  求解器性能对比
    # ------------------------------------------------------------------
    print(f"\n[Step 6] 求解器性能对比（LP，重复5次）")
    df_lp = compare_solvers(data, with_turnover=False)
    print(df_lp.to_string(index=False))

    print(f"\n[Step 6b] 求解器性能对比（LP + 换手率约束，重复5次）")
    df_to = compare_solvers(data, with_turnover=True)
    print(df_to.to_string(index=False))

    print(f"\n{SEP}")
    print("全部优化完成！")
    print(SEP)
