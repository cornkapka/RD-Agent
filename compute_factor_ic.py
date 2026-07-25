"""
计算所有单个因子的 IC、Rank IC、ICIR、Rank ICIR
用法: python compute_factor_ic.py
"""
import pandas as pd
from pathlib import Path
import numpy as np

ws_path = Path("git_ignore_folder/RD-Agent_workspace")

results = []

for ws_dir in sorted(ws_path.iterdir()):
    if not ws_dir.is_dir():
        continue
    
    result_h5 = ws_dir / "result.h5"
    pv_h5 = ws_dir / "daily_pv.h5"
    
    if not result_h5.exists() or not pv_h5.exists():
        continue
    
    try:
        factor_df = pd.read_hdf(result_h5)
        pv_df = pd.read_hdf(pv_h5)
    except Exception as e:
        print(f"  [跳过] {ws_dir.name}: 读取失败 ({e})")
        continue
    
    factor_col = factor_df.columns[0]
    
    # 从因子值中提取 datetime/instrument 索引
    factor_df = factor_df.reset_index()
    pv_df = pv_df.reset_index()
    
    # Merge factor with close price
    merged = factor_df.merge(pv_df[['datetime', 'instrument', '$close']], on=['datetime', 'instrument'], how='inner')
    
    if merged.empty:
        print(f"  [跳过] {ws_dir.name}: factor 和 pv merge 后为空")
        continue
    
    # 计算 20 日未来收益率作为 label
    merged = merged.sort_values(['instrument', 'datetime'])
    merged['label'] = merged.groupby('instrument')['$close'].transform(lambda x: x.shift(-20) / x - 1)
    
    # 去掉 label 为 NaN 的行
    merged = merged.dropna(subset=['label', factor_col])
    
    if merged.empty:
        print(f"  [跳过] {ws_dir.name}: 有效数据为空")
        continue
    
    # 按日期计算 IC (Pearson) 和 Rank IC (Spearman)
    def calc_ic(group):
        if len(group) < 5:
            return pd.Series({'IC': np.nan, 'RankIC': np.nan})
        ic = group[factor_col].corr(group['label'])
        ric = group[factor_col].corr(group['label'], method='spearman')
        return pd.Series({'IC': ic, 'RankIC': ric})
    
    ic_series = merged.groupby('datetime').apply(calc_ic).reset_index()
    
    ic_mean = ic_series['IC'].mean()
    ic_std = ic_series['IC'].std()
    icir = ic_mean / ic_std if ic_std > 0 else np.nan
    
    ric_mean = ic_series['RankIC'].mean()
    ric_std = ic_series['RankIC'].std()
    ricir = ric_mean / ric_std if ric_std > 0 else np.nan
    
    results.append({
        'workspace': ws_dir.name,
        'factor_name': factor_col,
        'samples': len(merged),
        'dates': len(ic_series),
        'IC': ic_mean,
        'ICIR': icir,
        'RankIC': ric_mean,
        'RankICIR': ricir,
    })
    
    print(f"  {ws_dir.name[:8]}... | {factor_col[:40]:40s} | IC={ic_mean:+.4f} | ICIR={icir:+.4f} | RankIC={ric_mean:+.4f} | RankICIR={ricir:+.4f}")

# 汇总输出
print("\n" + "=" * 120)
print(f"{'Workspace':<40s} {'Factor Name':<45s} {'IC':>8s} {'ICIR':>8s} {'RankIC':>8s} {'RankICIR':>8s}")
print("-" * 120)

# 按 RankIC 降序排列
results.sort(key=lambda x: abs(x['RankIC'] or 0), reverse=True)

for r in results:
    print(f"{r['workspace']:<40s} {r['factor_name']:<45s} {r['IC']:>+8.4f} {r['ICIR']:>+8.4f} {r['RankIC']:>+8.4f} {r['RankICIR']:>+8.4f}")

print("-" * 120)
print(f"共 {len(results)} 个因子")
