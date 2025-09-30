# =========================================
# 分解 Stacking（二级 LR）到“原始预测因子”的 SHAP 贡献（完整版本）
# - 在“整数编码”的数值空间做 Permutation SHAP，避免 isfinite 报错
# - 预测时把分类整码解码回字符串；CatBoost 走 Pool(cat_features_idx)
# - per-model 概率单位 SHAP × 二级系数 => 二级 logit 单位贡献（主结果）
# - 另提供概率单位近似（p*(1-p) 一阶导）
# 产物目录： OUTDIR / "shap_stacking_decomposed"
# 依赖：OUTDIR, PERDIR, X_train, y_train, CAT_COLS, RANDOM_STATE, cat_features_idx
# =========================================
import os, json, math
import numpy as np
import pandas as pd
import shap, joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from catboost import Pool, CatBoostClassifier

DECOMP_DIR = OUTDIR / "shap_stacking_decomposed"
DECOMP_DIR.mkdir(parents=True, exist_ok=True)

# ---------- 载入二级模型与 OOF 特征 ----------
meta_pkl = OUTDIR / "meta_lr_cv.pkl"
oof_csv  = OUTDIR / "level1_oof_predictions.csv"
assert meta_pkl.exists(), f"未找到二级模型文件: {meta_pkl}"
assert oof_csv.exists(),  f"未找到一级 OOF 特征: {oof_csv}"
meta = joblib.load(meta_pkl)  # LogisticRegressionCV
meta_feats = pd.read_csv(oof_csv)
y_train_meta = meta_feats["y_train"].astype(int).copy()
X_meta = meta_feats.drop(columns=["y_train"])
coef_map = dict(zip(list(X_meta.columns), meta.coef_.ravel()))
intercept = float(meta.intercept_.ravel()[0])
p_meta = meta.predict_proba(X_meta)[:, 1]
logit_meta = meta.decision_function(X_meta)
sigmoid_deriv = p_meta * (1 - p_meta)  # Δp ≈ p(1-p)*Δlogit

# ---------- 原始变量名 ----------
raw_feat_names = list(X_train.columns)
with open(DECOMP_DIR / "feature_names_raw.json", "w", encoding="utf-8") as f:
    json.dump(raw_feat_names, f, ensure_ascii=False, indent=2)

# ---------- 为分类列建立稳定的 string<->int 码表（基于训练集） ----------
X_train_str = X_train.copy()
for c in CAT_COLS:
    if c in X_train_str.columns:
        X_train_str[c] = X_train_str[c].astype("object").astype(str)

cat_to_int, int_to_cat = {}, {}
for c in CAT_COLS:
    if c in X_train_str.columns:
        cats = pd.Series(X_train_str[c]).astype("category").cat.categories.tolist()
        to_int = {s: i for i, s in enumerate(cats)}
        to_cat = {i: s for s, i in to_int.items()}
        cat_to_int[c] = to_int
        int_to_cat[c] = to_cat

# ---------- 构造“整数编码版”的训练集（masker 与置换都用它） ----------
X_train_enc = X_train_str.copy()
for c in CAT_COLS:
    if c in X_train_enc.columns:
        X_train_enc[c] = X_train_enc[c].map(cat_to_int[c]).astype(int)

# 确保列顺序与原始一致
X_train_enc = X_train_enc.reindex(columns=raw_feat_names)
assert list(X_train_enc.columns) == raw_feat_names, "编码版列顺序必须与原始列一致"

# 背景集（数值空间）
BG_SIZE = 200
CHUNK = 2000
rng = np.random.RandomState(RANDOM_STATE)
bg_idx = rng.choice(len(X_train_enc), size=min(BG_SIZE, len(X_train_enc)), replace=False)
X_bg_enc = X_train_enc.iloc[bg_idx].copy()

# ---------- 遍历可用于分解的一级模型 ----------
available_pkls = {fp.stem.replace("model_",""): fp for fp in sorted(PERDIR.glob("model_*.pkl"))}
models_for_meta = [m for m in X_meta.columns if m in available_pkls]
skipped = [m for m in X_meta.columns if m not in available_pkls]
print("[Info] 二级包含的一级模型：", list(X_meta.columns))
print("[Info] 可用于分解的一级模型（已保存 pkl）：", models_for_meta)
if skipped:
    with open(DECOMP_DIR / "skipped_models.txt","w",encoding="utf-8") as f:
        f.write("未纳入分解（无 pkl 或特殊存储的模型）：\n")
        for m in skipped: f.write(m+"\n")

permodel_phi_prob = {}     # name -> np.ndarray[n, p]
permodel_base_prob = {}    # name -> float（平均 base prob）

for name in models_for_meta:
    print(f"[Decompose] 解释一级模型：{name}")
    pipe = joblib.load(available_pkls[name])
    clf = getattr(pipe, "named_steps", {}).get("clf", None)

    # —— 预测函数：输入整数编码的 ndarray；输出该一级模型的正类概率 —— #
    def f_pred(arr):
        A = arr.values if isinstance(arr, pd.DataFrame) else arr  # (batch, n_features)
        df_dec = pd.DataFrame(A, columns=raw_feat_names)

        # 解码分类整码 -> 原始字符串；数值列保持
        for c in CAT_COLS:
            if c in df_dec.columns:
                codes = pd.Series(df_dec[c]).astype(float).round().astype(int)
                df_dec[c] = codes.map(int_to_cat[c]).astype("object").astype(str)

        # CatBoost 兜底：显式使用 Pool 和 cat_features_idx
        if isinstance(clf, CatBoostClassifier):
            pool = Pool(df_dec, cat_features=cat_features_idx)
            return clf.predict_proba(pool)[:, 1]
        else:
            return pipe.predict_proba(df_dec)[:, 1]

    # —— permutation explainer（数值空间 masker）—— #
    masker = shap.maskers.Independent(X_bg_enc.values)
    explainer = shap.Explainer(f_pred, masker=masker, algorithm="permutation")

    n, p_ = X_train_enc.shape
    phi = np.zeros((n, p_), dtype=float)
    base_vals_all = np.zeros(n, dtype=float)
    blocks = math.ceil(n / CHUNK)

    for bi in range(blocks):
        s, e = bi * CHUNK, min((bi+1)*CHUNK, n)
        sv = explainer(X_train_enc.iloc[s:e].values)
        phi[s:e, :] = sv.values
        base = sv.base_values
        base_vals_all[s:e] = base if np.ndim(base)==1 else np.array(base).ravel()

    permodel_phi_prob[name] = phi
    permodel_base_prob[name] = float(np.mean(base_vals_all))

    # 可选缓存
    np.save(DECOMP_DIR / f"phi_prob_{name}.npy", phi)
    with open(DECOMP_DIR / f"phi_prob_{name}_base.json","w",encoding="utf-8") as f:
        json.dump({"base_prob_mean": permodel_base_prob[name]}, f, ensure_ascii=False, indent=2)

# ---------- 合成为二级贡献：logit 单位（主结果）与概率近似 ----------
contrib_logit = np.zeros_like(next(iter(permodel_phi_prob.values())))
for name, phi in permodel_phi_prob.items():
    w = float(coef_map.get(name, 0.0))
    if w != 0.0:
        contrib_logit += w * phi

contrib_prob = (sigmoid_deriv.reshape(-1,1)) * contrib_logit  # 近似 Δp

# ---------- 保存矩阵 ----------
np.save(DECOMP_DIR / "meta_var_shap_logit.npy", contrib_logit)
np.save(DECOMP_DIR / "meta_var_shap_prob.npy",  contrib_prob)

# ---------- 每样本 Top-10（logit 单位） ----------
rows = []
for i in range(contrib_logit.shape[0]):
    vals = contrib_logit[i]
    idxs = np.argsort(np.abs(vals))[::-1][:10]
    rec = {"row": i, "y": int(y_train_meta.iloc[i]), "meta_logit": float(logit_meta[i]), "meta_prob": float(p_meta[i])}
    for rk, j in enumerate(idxs, 1):
        rec[f"f{rk}_name"] = raw_feat_names[j]
        rec[f"f{rk}_logit"] = float(vals[j])
        rec[f"f{rk}_prob_approx"] = float(contrib_prob[i, j])
    rows.append(rec)
pd.DataFrame(rows).to_csv(DECOMP_DIR / "per_sample_top10_meta_vars.csv", index=False)

# ---------- 可视化（logit 单位，稳健可加） ----------
def _summary_plot(values, features, names, outfile, plot_type="bar", title=None):
    plt.figure()
    shap.summary_plot(values, features=features, feature_names=names, show=False, plot_type=plot_type)
    if title: plt.title(title)
    plt.tight_layout(); plt.savefig(outfile, dpi=300); plt.close()

_summary_plot(contrib_logit, X_train_enc.values, raw_feat_names,
              DECOMP_DIR / "summary_bar_meta_logit.png",
              plot_type="bar", title="Stacking (Level-2) Variable Contributions (logit)")

_summary_plot(contrib_logit, X_train_enc.values, raw_feat_names,
              DECOMP_DIR / "summary_beeswarm_meta_logit.png",
              plot_type="dot", title="Stacking (Level-2) Variable Contributions (logit)")

print("✅ Stacking→原始变量 的分解完成：", DECOMP_DIR.resolve())
if skipped:
    print("⚠️ 注意：以下一级模型未纳入分解（无 pkl / 特殊存储）：", skipped)