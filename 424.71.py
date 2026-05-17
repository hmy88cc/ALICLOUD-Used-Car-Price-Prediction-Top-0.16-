# -*- coding: utf-8 -*-
"""
LightGBM + CatBoost 融合训练（424.71分版本）
基于 440.15 / 444.01 方案的 129 特征工程复用

实现目标：
1) 完全复用原方案的数据加载、log目标变换、预处理、129特征工程流程
2) 4折交叉验证：每折同时训练 LightGBM 与 CatBoost，产出各自OOF与测试集预测
3) 权重融合：根据OOF/CV表现确定权重（OOF网格搜索最优权重）
4) 输出：
   - 融合提交文件（SaleID, price）
   - OOF明细（真实/两模型/融合预测）
   - 每折收敛曲线PNG（LGBM与CatBoost各一张）

运行方式（PowerShell）：
python 424.71.py
"""

from __future__ import annotations

import os
import time
from datetime import datetime
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import matplotlib

# 使用无界面后端，避免在无显示环境下绘图报错（Windows下也兼容）
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.metrics import mean_absolute_error

from lightgbm.sklearn import LGBMRegressor
from lightgbm import early_stopping, log_evaluation

from catboost import CatBoostRegressor, Pool


# =========================
# 0) 全局配置（按需调整）
# =========================
RANDOM_STATE = 2020

TRAIN_PATH = "used_car_train_20200313.csv"
TEST_PATH = "used_car_testB_20200421.csv"

# 输出目录
OUTPUT_DIR = os.path.join("424.71lgbm_catboost_ensemble_outputs")
PLOT_DIR = os.path.join(OUTPUT_DIR, "plots")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

# CatBoost类别特征（按你的方案）
CAT_FEATURES = [
    "brand",
    "model",
    "fuelType",
    "gearbox",
    "bodyType",
    "regDate_season",
    "creatDate_season",
]

# 交叉验证折数（保持与原方案一致）
N_SPLITS = 4

# LightGBM参数（复用原参数）
LGB_PARAMS = dict(
    n_estimators=10000,
    learning_rate=0.07,
    boosting_type="gbdt",
    objective="regression_l1",
    max_depth=-1,
    num_leaves=31,
    min_child_samples=20,
    feature_fraction=0.8,
    bagging_freq=1,
    bagging_fraction=0.8,
    lambda_l2=2,
    random_state=RANDOM_STATE,
    metric="mae",
    verbose=-1,
)

# CatBoost参数（按你的建议，略做小幅兼容性调整：用 od_wait 实现早停）
CAT_PARAMS = dict(
    iterations=10000,
    learning_rate=0.07,
    loss_function="MAE",
    eval_metric="MAE",
    depth=6,
    l2_leaf_reg=3,
    subsample=0.8,
    colsample_bylevel=0.8,
    random_strength=10,
    random_seed=RANDOM_STATE,
    od_type="Iter",
    od_wait=300,
    verbose=300,  # 每300轮打印一次，便于你在控制台实时看到进度
    thread_count=-1,
)

# 融合权重搜索步长（越小越精细，但更耗时；这里只是OOF上计算，成本很低）
WEIGHT_GRID_STEP = 0.01


# =========================
# 1) 工具函数
# =========================
def ensure_dirs() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)


def date_process(x: int) -> datetime:
    """把形如 20100101 的 int 转成 datetime（保持原逻辑）"""
    year = int(str(x)[:4])
    month = int(str(x)[4:6])
    day = int(str(x)[6:8])
    if month < 1:
        month = 1
    return datetime(year, month, day)


def plot_curve(
    curve: List[float],
    out_path: str,
    title: str,
    ylabel: str = "MAE",
) -> None:
    """保存收敛曲线PNG（便于你实时查看训练进展）"""
    if not curve:
        return
    plt.figure(figsize=(9, 5))
    plt.plot(curve, linewidth=1.2)
    plt.title(title)
    plt.xlabel("iteration")
    plt.ylabel(ylabel)
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def extract_lgb_valid_curve(evals_result: Dict) -> List[float]:
    """
    从 LightGBM 的 evals_result_ 中提取验证集曲线。
    不同版本可能是 'l1' 或 'mae'，这里做兼容处理。
    """
    if not evals_result:
        return []
    # 常见key：'valid_0'
    valid = evals_result.get("valid_0") or evals_result.get("validation_0") or {}
    if not isinstance(valid, dict):
        return []
    for key in ("l1", "mae", "MAE"):
        if key in valid and isinstance(valid[key], list):
            return [float(x) for x in valid[key]]
    # 兜底：取第一个metric
    for _, v in valid.items():
        if isinstance(v, list):
            return [float(x) for x in v]
    return []


def extract_cat_valid_curve(evals_result: Dict) -> List[float]:
    """
    从 CatBoost 的 get_evals_result() 中提取验证集曲线（通常是 validation/MAE）。
    """
    if not evals_result:
        return []
    valid = evals_result.get("validation") or evals_result.get("valid") or {}
    if not isinstance(valid, dict):
        return []
    for key in ("MAE", "mae"):
        if key in valid and isinstance(valid[key], list):
            return [float(x) for x in valid[key]]
    for _, v in valid.items():
        if isinstance(v, list):
            return [float(x) for x in v]
    return []


def compute_inverse_mae_weights(lgb_mae: float, cat_mae: float) -> Tuple[float, float]:
    """逆MAE权重：性能越好（MAE越低）权重越大"""
    if lgb_mae <= 0 or cat_mae <= 0:
        return 0.5, 0.5
    lgb_w = (1.0 / lgb_mae) / (1.0 / lgb_mae + 1.0 / cat_mae)
    return float(lgb_w), float(1.0 - lgb_w)


def search_best_weight_on_oof(
    y_true: np.ndarray,
    oof_lgb: np.ndarray,
    oof_cat: np.ndarray,
    step: float = 0.01,
) -> Tuple[float, float, float]:
    """
    在OOF上网格搜索融合权重（w * lgb + (1-w) * cat），返回：
    (best_w_lgb, best_w_cat, best_mae)
    """
    best_w = 0.5
    best_mae = float("inf")

    # 防止 step 传入异常
    step = float(step)
    if step <= 0 or step > 1:
        step = 0.01

    ws = np.arange(0.0, 1.0 + 1e-12, step)
    for w in ws:
        pred = w * oof_lgb + (1.0 - w) * oof_cat
        mae = mean_absolute_error(y_true, pred)
        if mae < best_mae:
            best_mae = mae
            best_w = float(w)

    return best_w, float(1.0 - best_w), float(best_mae)


# =========================
# 2) 主流程
# =========================
def main() -> None:
    ensure_dirs()

    print("=" * 60)
    print("LightGBM + CatBoost 融合训练：开始")
    print("=" * 60)
    print("输出目录:", OUTPUT_DIR)

    # 1) 数据加载
    train_df = pd.read_csv(TRAIN_PATH, sep=" ")
    test_df = pd.read_csv(TEST_PATH, sep=" ")

    # 合并方便后面的操作
    df = pd.concat([train_df, test_df], ignore_index=True)

    # 保存原始训练集（用于统计特征：使用原始 price）
    train_original = train_df.copy()

    # 2) 对price做对数变换（保持原套路）
    df["price"] = np.log1p(df["price"])

    # 3) 预处理（保持原逻辑）
    df["fuelType"] = df["fuelType"].fillna(0)
    df["gearbox"] = df["gearbox"].fillna(0)
    df["bodyType"] = df["bodyType"].fillna(0)
    df["model"] = df["model"].fillna(0)

    df["power"] = df["power"].map(lambda x: 600 if x > 600 else x)
    df["notRepairedDamage"] = (
        df["notRepairedDamage"].astype("str").apply(lambda x: x if x != "-" else None).astype("float32")
    )

    # 分桶特征
    _bin = [i * 10 for i in range(31)]
    df["power_bin"] = pd.cut(df["power"], _bin, labels=False)
    _bin = [i * 10 for i in range(24)]
    df["model_bin"] = pd.cut(df["model"], _bin, labels=False)

    # 4) 特征工程（复用原方案）
    df["regDate"] = df["regDate"].apply(date_process)
    df["creatDate"] = df["creatDate"].apply(date_process)

    df["regDate_year"] = df["regDate"].dt.year
    df["regDate_month"] = df["regDate"].dt.month
    df["regDate_day"] = df["regDate"].dt.day
    df["creatDate_year"] = df["creatDate"].dt.year
    df["creatDate_month"] = df["creatDate"].dt.month
    df["creatDate_day"] = df["creatDate"].dt.day

    df["car_age_day"] = (df["creatDate"] - df["regDate"]).dt.days
    df["car_age_year"] = round(df["car_age_day"] / 365, 1)

    # 季节特征
    df["regDate_season"] = ((df["regDate_month"] - 1) // 3) + 1
    df["creatDate_season"] = ((df["creatDate_month"] - 1) // 3) + 1

    # kilometer-power统计（仅基于训练集原始数据）
    kk = ["kilometer", "power"]
    agg_dict = {
        kk[0] + "_" + kk[1] + "_count": "count",
        kk[0] + "_" + kk[1] + "_max": "max",
        kk[0] + "_" + kk[1] + "_median": "median",
        kk[0] + "_" + kk[1] + "_min": "min",
        kk[0] + "_" + kk[1] + "_sum": "sum",
        kk[0] + "_" + kk[1] + "_std": "std",
        kk[0] + "_" + kk[1] + "_mean": "mean",
    }
    t1 = train_original.groupby(kk[0], as_index=False)[kk[1]].agg(agg_dict)
    df = pd.merge(df, t1, on=kk[0], how="left")

    # brand统计（使用原始price）
    brand_stats = train_original.groupby("brand", as_index=False)["price"].agg(
        {
            "brand_price_mean": "mean",
            "brand_price_median": "median",
            "brand_price_std": "std",
            "brand_price_min": "min",
            "brand_price_max": "max",
            "brand_price_count": "count",
        }
    )
    df = pd.merge(df, brand_stats, on="brand", how="left")

    # model统计（使用原始price）
    model_stats = train_original.groupby("model", as_index=False)["price"].agg(
        {
            "model_price_mean": "mean",
            "model_price_median": "median",
            "model_price_std": "std",
            "model_price_min": "min",
            "model_price_max": "max",
            "model_price_count": "count",
        }
    )
    df = pd.merge(df, model_stats, on="model", how="left")

    # model的power统计
    model_power_stats = train_original.groupby("model", as_index=False)["power"].agg(
        {
            "model_power_mean": "mean",
            "model_power_median": "median",
            "model_power_std": "std",
        }
    )
    df = pd.merge(df, model_power_stats, on="model", how="left")

    # fuelType/gearbox分组的power统计
    fuelType_power_stats = train_original.groupby("fuelType", as_index=False)["power"].agg(
        {
            "fuelType_power_mean": "mean",
            "fuelType_power_median": "median",
            "fuelType_power_std": "std",
        }
    )
    df = pd.merge(df, fuelType_power_stats, on="fuelType", how="left")

    gearbox_power_stats = train_original.groupby("gearbox", as_index=False)["power"].agg(
        {
            "gearbox_power_mean": "mean",
            "gearbox_power_median": "median",
            "gearbox_power_std": "std",
        }
    )
    df = pd.merge(df, gearbox_power_stats, on="gearbox", how="left")

    # v特征交叉
    num_cols = [0, 3, 8, 12]
    for i in num_cols:
        for j in num_cols:
            df["new" + str(i) + "*" + str(j)] = df["v_" + str(i)] * df["v_" + str(j)]
    for i in num_cols:
        for j in num_cols:
            df["new" + str(i) + "+" + str(j)] = df["v_" + str(i)] + df["v_" + str(j)]
    for i in num_cols:
        for j in num_cols:
            df["new" + str(i) + "-" + str(j)] = df["v_" + str(i)] - df["v_" + str(j)]
    for i in num_cols:
        for j in num_cols:
            if i != j:
                df["new" + str(i) + "/" + str(j)] = df["v_" + str(i)] / (df["v_" + str(j)] + 1e-8)

    extended_v_cols = [1, 2, 5, 6]
    for i in num_cols:
        for j in extended_v_cols:
            df["new" + str(i) + "*v" + str(j)] = df["v_" + str(i)] * df["v_" + str(j)]
            df["new" + str(i) + "+v" + str(j)] = df["v_" + str(i)] + df["v_" + str(j)]
            df["new" + str(i) + "-v" + str(j)] = df["v_" + str(i)] - df["v_" + str(j)]
            df["new" + str(i) + "/v" + str(j)] = df["v_" + str(i)] / (df["v_" + str(j)] + 1e-8)
            df["new" + str(j) + "/v" + str(i)] = df["v_" + str(j)] / (df["v_" + str(i)] + 1e-8)

    for i in range(15):
        df["new" + str(i) + "*year"] = df["v_" + str(i)] * df["car_age_year"]

    # 业务特征
    df["power_per_year"] = df["power"] / (df["car_age_year"] + 1)
    df["km_per_day"] = df["kilometer"] / (df["car_age_day"] + 1)

    # 5) CatBoost类别特征处理：保持整数编码，不做One-Hot
    for col in CAT_FEATURES:
        if col not in df.columns:
            raise ValueError(f"缺少CatBoost类别特征列: {col}")
        # 原方案已经做了缺失填充（部分列），这里再保险做一次
        df[col] = df[col].fillna(0).astype(int)

    # 6) 划分训练/测试
    df1 = df.copy()
    test_part = df1[df1["price"].isnull()]

    drop_cols = ["price", "regDate", "creatDate", "SaleID", "regionCode"]
    X_train = df1[df1["price"].notnull()].drop(drop_cols, axis=1)
    y_train_log = df1[df1["price"].notnull()]["price"]
    X_test = df1[df1["price"].isnull()].drop(drop_cols, axis=1)

    # 转回原始价格用于MAE评估（保持与原套路一致：在原价空间算MAE）
    y_train_raw = np.expm1(y_train_log.values)

    # CatBoost类别特征索引（更稳定）
    cat_feature_indices = [int(X_train.columns.get_loc(c)) for c in CAT_FEATURES]

    # 7) 4折交叉验证：双模型并行
    skf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    oof_lgb_raw = np.zeros(X_train.shape[0], dtype=float)
    oof_cat_raw = np.zeros(X_train.shape[0], dtype=float)

    sub_lgb = test_part[["SaleID"]].copy()
    sub_cat = test_part[["SaleID"]].copy()
    sub_lgb["price"] = 0.0
    sub_cat["price"] = 0.0

    for fold, (trn_idx, val_idx) in enumerate(skf.split(X_train, y_train_log), start=1):
        print("\n" + "-" * 60)
        print(f"第{fold}折 / {N_SPLITS}")
        print("-" * 60)

        trn_x = X_train.iloc[trn_idx].reset_index(drop=True)
        trn_y = y_train_log.iloc[trn_idx].reset_index(drop=True)
        val_x = X_train.iloc[val_idx].reset_index(drop=True)
        val_y = y_train_log.iloc[val_idx].reset_index(drop=True)

        # 7.1 LightGBM
        print("训练 LightGBM ...")
        lgb_model = LGBMRegressor(**LGB_PARAMS)
        start_lgb = time.time()
        lgb_model.fit(
            trn_x,
            trn_y,
            eval_set=[(val_x, val_y)],
            eval_metric="mae",
            callbacks=[early_stopping(300, verbose=False), log_evaluation(300)],
        )
        lgb_time = time.time() - start_lgb

        lgb_val_pred_log = lgb_model.predict(val_x)
        lgb_val_pred_raw = np.expm1(lgb_val_pred_log)
        oof_lgb_raw[val_idx] = lgb_val_pred_raw

        lgb_test_pred_raw = np.expm1(lgb_model.predict(X_test))
        sub_lgb["price"] += lgb_test_pred_raw / N_SPLITS

        lgb_fold_mae = mean_absolute_error(np.expm1(val_y.values), lgb_val_pred_raw)
        print(f"LightGBM 第{fold}折 MAE: {lgb_fold_mae:.4f} | 用时: {lgb_time/60:.1f}分钟")

        # 保存LGBM模型
        lgb_model_path = os.path.join(MODEL_DIR, f"lgb_fold{fold}.txt")
        lgb_model.booster_.save_model(lgb_model_path)
        print("LightGBM 模型已保存:", lgb_model_path)

        # 保存LGBM收敛曲线
        lgb_curve = extract_lgb_valid_curve(getattr(lgb_model, "evals_result_", {}))
        lgb_plot_path = os.path.join(PLOT_DIR, f"fold{fold}_lgb_valid_curve.png")
        plot_curve(lgb_curve, lgb_plot_path, title=f"Fold {fold} LightGBM valid MAE curve")
        print("LightGBM 收敛曲线已保存:", lgb_plot_path)

        # 7.2 CatBoost
        print("训练 CatBoost ...")
        # 为每折设置独立train_dir，CatBoost会把日志写到该目录
        cat_train_dir = os.path.join(OUTPUT_DIR, f"catboost_fold{fold}_info")
        os.makedirs(cat_train_dir, exist_ok=True)

        cat_model = CatBoostRegressor(**CAT_PARAMS, train_dir=cat_train_dir)
        train_pool = Pool(trn_x, trn_y, cat_features=cat_feature_indices)
        val_pool = Pool(val_x, val_y, cat_features=cat_feature_indices)

        start_cat = time.time()
        cat_model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        cat_time = time.time() - start_cat

        cat_val_pred_log = cat_model.predict(val_x)
        cat_val_pred_raw = np.expm1(cat_val_pred_log)
        oof_cat_raw[val_idx] = cat_val_pred_raw

        cat_test_pred_raw = np.expm1(cat_model.predict(X_test))
        sub_cat["price"] += cat_test_pred_raw / N_SPLITS

        cat_fold_mae = mean_absolute_error(np.expm1(val_y.values), cat_val_pred_raw)
        print(f"CatBoost 第{fold}折 MAE: {cat_fold_mae:.4f} | 用时: {cat_time/60:.1f}分钟")

        # 保存CatBoost模型
        cat_model_path = os.path.join(MODEL_DIR, f"cat_fold{fold}.cbm")
        cat_model.save_model(cat_model_path)
        print("CatBoost 模型已保存:", cat_model_path)

        # 保存CatBoost收敛曲线
        cat_curve = extract_cat_valid_curve(cat_model.get_evals_result())
        cat_plot_path = os.path.join(PLOT_DIR, f"fold{fold}_cat_valid_curve.png")
        plot_curve(cat_curve, cat_plot_path, title=f"Fold {fold} CatBoost valid MAE curve")
        print("CatBoost 收敛曲线已保存:", cat_plot_path)

    # 8) 计算单模型CV MAE（原价空间）
    lgb_cv_mae = mean_absolute_error(y_train_raw, oof_lgb_raw)
    cat_cv_mae = mean_absolute_error(y_train_raw, oof_cat_raw)
    print("\n" + "=" * 60)
    print("单模型CV结果（原价空间MAE）")
    print("=" * 60)
    print(f"LightGBM CV MAE: {lgb_cv_mae:.4f}")
    print(f"CatBoost CV MAE:  {cat_cv_mae:.4f}")

    # 9) 融合权重
    inv_w_lgb, inv_w_cat = compute_inverse_mae_weights(lgb_cv_mae, cat_cv_mae)
    print("\n逆MAE权重（参考）")
    print(f"LightGBM: {inv_w_lgb:.2f} | CatBoost: {inv_w_cat:.2f}")

    best_w_lgb, best_w_cat, best_mae = search_best_weight_on_oof(
        y_true=y_train_raw,
        oof_lgb=oof_lgb_raw,
        oof_cat=oof_cat_raw,
        step=WEIGHT_GRID_STEP,
    )
    print("\nOOF网格搜索最优权重（推荐使用）")
    print(f"LightGBM: {best_w_lgb:.2f} | CatBoost: {best_w_cat:.2f} | Ensemble CV MAE: {best_mae:.4f}")

    # 10) 融合预测（按最优权重）
    sub = test_part[["SaleID"]].copy()
    sub["price"] = best_w_lgb * sub_lgb["price"].values + best_w_cat * sub_cat["price"].values

    oof_ensemble = best_w_lgb * oof_lgb_raw + best_w_cat * oof_cat_raw
    ensemble_cv_mae = mean_absolute_error(y_train_raw, oof_ensemble)
    print("\n融合模型 CV MAE（复算）:", f"{ensemble_cv_mae:.4f}")

    # 11) 保存结果
    submit_path = os.path.join(OUTPUT_DIR, "lgbm_catboost_ensemble_submit.csv")
    sub.to_csv(submit_path, index=False, encoding="utf-8")
    print("\n融合提交文件已保存:", submit_path)

    oof_path = os.path.join(OUTPUT_DIR, "lgbm_catboost_ensemble_oof.csv")
    oof_df = pd.DataFrame(
        {
            "price_true": y_train_raw,
            "lgb_pred": oof_lgb_raw,
            "cat_pred": oof_cat_raw,
            "ensemble_pred": oof_ensemble,
        }
    )
    oof_df.to_csv(oof_path, index=False, encoding="utf-8")
    print("OOF融合结果已保存:", oof_path)

    # 12) 基本检查
    zero_cnt = int((sub["price"] == 0).sum())
    neg_cnt = int((sub["price"] < 0).sum())
    print("\n基本检查")
    print("-" * 60)
    print("提交行数:", len(sub))
    print("价格为0数量:", zero_cnt)
    print("价格<0数量:", neg_cnt)

    # 保存权重信息
    weight_path = os.path.join(OUTPUT_DIR, "ensemble_weights.txt")
    with open(weight_path, "w", encoding="utf-8") as f:
        f.write(f"lgb_cv_mae={lgb_cv_mae}\n")
        f.write(f"cat_cv_mae={cat_cv_mae}\n")
        f.write(f"inv_weight_lgb={inv_w_lgb}\n")
        f.write(f"inv_weight_cat={inv_w_cat}\n")
        f.write(f"best_weight_lgb={best_w_lgb}\n")
        f.write(f"best_weight_cat={best_w_cat}\n")
        f.write(f"best_ensemble_cv_mae={best_mae}\n")
    print("权重信息已保存:", weight_path)

    print("\n完成！你可以在 plots/ 目录查看每折收敛曲线PNG：", PLOT_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("\n运行失败，错误信息：", e)
        raise

