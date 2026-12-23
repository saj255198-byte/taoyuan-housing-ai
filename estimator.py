"""桃園／中壢房價估價共用邏輯（app.py 與 房價預測.ipynb 共用）。"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np
import pandas as pd

DEFAULT_PARKING_WAN = 190.0   # 生活圈查無車位行情時的預設值（萬/個）
DEFAULT_MAE = 3.59            # 舊版 bundle 未存 mae 時的後備值（萬/坪）
MIN_UNIT_PRICE = 12.0         # 單價下限（萬/坪），避免區間出現不合理低價
HIGH_RISE_MIN_FLOORS = 11     # 11 層含以上 → 住宅大樓

BUILDING_TYPE_HIGH_RISE = "住宅大樓(11層含以上有電梯)"
BUILDING_TYPE_MID_RISE = "華廈(10層含以下有電梯)"

# 開價判斷門檻：(差異百分比上限, 等級, 圖示, 標籤, 結論)，依序比對
VERDICT_RULES = [
    (-5.0, "success", "🔥", "低於行情", "開價明顯低於模型行情，具備價格優勢，建議優先安排看屋。"),
    (5.0, "success", "✅", "貼近行情", "開價落於市場合理區間內，可依屋況與社區條件正常出價。"),
    (15.0, "warning", "⚠️", "略高於行情", "屬於市場常見開價空間，建議從 {est:,.0f} 萬附近切入議價。"),
    (float("inf"), "error", "🚨", "明顯偏高", "開價顯著高於區域實價水準，建議大幅議價或持續觀望。"),
]


@dataclass
class Estimate:
    pred_unit: float
    low_unit: float
    high_unit: float
    park_unit: float
    park_total: float
    est_total: float
    low_total: float
    high_total: float


@dataclass
class Verdict:
    level: str        # success / warning / error
    icon: str
    message: str
    diff_wan: float
    diff_pct: float
    label: str = ""


def infer_building_type(total_floors: int) -> str:
    """依總樓層推論建物型態（與實價登錄定義一致）。"""
    return BUILDING_TYPE_HIGH_RISE if total_floors >= HIGH_RISE_MIN_FLOORS else BUILDING_TYPE_MID_RISE


def resolve_tx_ym(bundle: dict, today: date | None = None) -> int:
    """估價基準年月：取「本月」與「訓練資料最新月」較小者（RF 無法外插未來）。"""
    today = today or date.today()
    current = today.year * 100 + today.month
    max_ym = bundle.get("max_tx_ym")
    return min(current, int(max_ym)) if max_ym else current


def build_sample(
    living_zone: str,
    house_age: float,
    net_house_ping: float,
    floor_num: int,
    total_floors_num: int,
    room: int = 3,
    hall: int = 2,
    bath: int = 2,
    parking_count: int = 1,
    main_area_ratio: float = 0.65,
    tx_ym: int = 202608,
    building_type: str | None = None,
    has_management: str = "有",
    has_elevator: str = "有",
) -> pd.DataFrame:
    """組成模型輸入用的單筆 DataFrame（欄位需與訓練時一致）。"""
    return pd.DataFrame([{
        "living_zone": living_zone,
        "building_type": building_type or infer_building_type(total_floors_num),
        "has_management": has_management,
        "has_elevator": has_elevator,
        "house_age": float(house_age),
        "net_house_ping": float(net_house_ping),
        "main_area_ratio": float(main_area_ratio),
        "floor_num": float(floor_num),
        "total_floors_num": float(total_floors_num),
        "floor_ratio": min(max(floor_num / max(total_floors_num, 1), 0.0), 1.0),
        "room": int(room),
        "hall": int(hall),
        "bath": int(bath),
        "has_parking": int(parking_count > 0),
        "tx_ym": int(tx_ym),
    }])


def predict_unit_range(model, sample: pd.DataFrame, mae: float) -> tuple[float, float, float]:
    """預測純屋單價與合理區間（萬/坪）。

    區間半寬取「盲測 MAE」與「森林內各棵樹預測 P10～P90 的一半」較大者：
    一般物件以 MAE 為基準，資料稀少、樹之間意見分歧的物件則自動放寬。
    """
    pred = float(model.predict(sample)[0])
    half = mae
    try:
        prep, rf = model[:-1], model[-1]
        X = prep.transform(sample)
        tree_preds = np.array([t.predict(X)[0] for t in rf.estimators_])
        p10, p90 = np.percentile(tree_preds, [10, 90])
        half = max(mae, (p90 - p10) / 2)
    except (AttributeError, TypeError, IndexError):
        pass  # 非 Pipeline + 森林模型時退回 MAE
    return pred, max(pred - half, MIN_UNIT_PRICE), pred + half


def estimate(bundle: dict, sample: pd.DataFrame, parking_count: int) -> Estimate:
    """依 bundle（model / parking_map / mae / default_parking_wan）計算估價。"""
    row = sample.iloc[0]
    ping = float(row["net_house_ping"])
    mae = float(bundle.get("mae", DEFAULT_MAE))
    pred, low, high = predict_unit_range(bundle["model"], sample, mae)

    default_park = float(bundle.get("default_parking_wan", DEFAULT_PARKING_WAN))
    park_unit = float(bundle["parking_map"].get(row["living_zone"], default_park))
    park_total = park_unit * parking_count

    return Estimate(
        pred_unit=pred, low_unit=low, high_unit=high,
        park_unit=park_unit, park_total=park_total,
        est_total=pred * ping + park_total,
        low_total=low * ping + park_total,
        high_total=high * ping + park_total,
    )


def judge_asking_price(asking_total_wan: float, est_total: float) -> Verdict:
    """比較開價與模型估價，回傳議價建議。"""
    if not (np.isfinite(asking_total_wan) and np.isfinite(est_total)) or est_total <= 0:
        raise ValueError("估價基準總價必須為正數且為有效數值")
    diff_wan = asking_total_wan - est_total
    diff_pct = diff_wan / est_total * 100
    for upper, level, icon, label, template in VERDICT_RULES:
        if diff_pct <= upper:
            return Verdict(level, icon, template.format(est=est_total), diff_wan, diff_pct, label=label)
    raise AssertionError("unreachable")


def explain_price_factors(model, sample: pd.DataFrame) -> pd.DataFrame:
    """單筆估價敏感度拆解（局部反事實分析）。

    將物件的各項條件逐一替換為「標準參考屋（屋齡15年、30坪、7/14樓、得房率65%、3房2廳2衛含車位）」，
    以單次批次推論計算各項條件相較標準屋的單價加減分（萬/坪），免除額外套件依賴且推論僅需數毫秒。
    """
    base_row = sample.iloc[0].to_dict()
    scenarios = [
        ("屋齡（基準 15 年）", {"house_age": 15.0}),
        ("純屋坪數（基準 30 坪）", {"net_house_ping": 30.0}),
        ("樓層樓高（基準 7/14 樓）", {
            "floor_num": 7.0,
            "total_floors_num": 14.0,
            "floor_ratio": 0.5,
            "building_type": infer_building_type(14),
        }),
        ("得房率（基準 65%）", {"main_area_ratio": 0.65}),
        ("格局車位（基準 3房含車）", {"room": 3, "hall": 2, "bath": 2, "has_parking": 1}),
    ]

    rows = [base_row]
    for _, overrides in scenarios:
        alt = base_row.copy()
        alt.update(overrides)
        rows.append(alt)

    preds = model.predict(pd.DataFrame(rows))
    actual_pred = float(preds[0])

    records = []
    for idx, (label, _) in enumerate(scenarios, start=1):
        delta = round(actual_pred - float(preds[idx]), 2)
        records.append({"條件因子": label, "單價影響 (萬/坪)": delta})

    return pd.DataFrame(records).sort_values("單價影響 (萬/坪)", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def find_similar_comps(
    comps_df: pd.DataFrame,
    living_zone: str,
    house_age: float,
    net_house_ping: float,
    top_k: int = 5,
) -> pd.DataFrame:
    """從近期成屋實價登錄中，找出同生活圈最相似的 Top K 成交案例。"""
    sub = comps_df[comps_df["living_zone"] == living_zone].copy()
    if sub.empty:
        return sub

    # 以屋齡差（每 5 年為 1 單位）與坪數差（每 8 坪為 1 單位）加權排序，同分優先較新交易
    sub["_dist"] = (sub["house_age"] - house_age).abs() / 5.0 + (sub["net_house_ping"] - net_house_ping).abs() / 8.0
    return sub.sort_values(["_dist", "tx_ym"], ascending=[True, False]).head(top_k).drop(columns=["_dist"]).reset_index(drop=True)

