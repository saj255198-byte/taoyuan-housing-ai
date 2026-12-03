from pathlib import Path

import joblib
import streamlit as st

from estimator import build_sample, estimate, infer_building_type, judge_asking_price, resolve_tx_ym

MODEL_PATH = Path(__file__).parent / "taoyuan_rf_model.joblib"
DEFAULT_ZONE = "中壢_內壢生活圈"

st.set_page_config(page_title="桃園／中壢 AI 看房估價", page_icon="🏠", layout="centered")


@st.cache_resource
def load_bundle(path: Path = MODEL_PATH) -> dict:
    return joblib.load(path)


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error(f"找不到模型檔：`{MODEL_PATH.name}`，請先執行 notebook 任務五產生模型。")
    st.stop()

parking_map = bundle["parking_map"]
tx_ym = resolve_tx_ym(bundle)

st.title("🏠 桃園／中壢 AI 看房估價計算機")
st.caption(f"輸入物件條件與賣方開價，即時比對實價登錄模型行情（估價基準：{tx_ym // 100} 年 {tx_ym % 100} 月）")

zones = sorted(parking_map)
default_idx = zones.index(DEFAULT_ZONE) if DEFAULT_ZONE in zones else 0

with st.form("house_form"):
    living_zone = st.selectbox("📍 選擇生活圈", zones, index=default_idx)
    col1, col2 = st.columns(2)
    with col1:
        house_age = st.number_input("屋齡（年）", min_value=0.0, max_value=60.0, value=10.0, step=1.0)
        floor_num = st.number_input("所在樓層", min_value=1, max_value=50, value=8, step=1)
        room = st.number_input("房數", min_value=1, max_value=8, value=3, step=1)
    with col2:
        net_house_ping = st.number_input("純房屋坪數（不含車位）", min_value=18.0, max_value=150.0, value=30.0, step=0.5)
        total_floors_num = st.number_input("總樓層數", min_value=1, max_value=50, value=14, step=1)
        parking_count = st.selectbox("車位數量", [0, 1, 2], index=1)

    with st.expander("進階條件（得房率／廳衛）"):
        main_area_ratio = st.slider("主建物佔比（得房率）", 0.45, 0.85, 0.65, 0.01)
        hall = st.number_input("廳數", 0, 5, 2)
        bath = st.number_input("衛數", 1, 5, 2)
        st.caption("建物型態依總樓層自動判斷：11 層含以上為住宅大樓，10 層含以下為華廈。")

    asking_total_wan = st.number_input(
        "🏷️ 賣方開價總價（萬，選填）", min_value=0, max_value=20000, value=None, step=10,
        placeholder="未填則不做開價比較",
    )
    submitted = st.form_submit_button("🔍 立即 AI 估價", width="stretch")

if submitted:
    if floor_num > total_floors_num:
        st.error(f"所在樓層（{floor_num}）不可大於總樓層數（{total_floors_num}），請重新確認。")
        st.stop()

    building_type = infer_building_type(total_floors_num)
    sample = build_sample(
        living_zone=living_zone, house_age=house_age, net_house_ping=net_house_ping,
        floor_num=floor_num, total_floors_num=total_floors_num,
        room=room, hall=hall, bath=bath, parking_count=parking_count,
        main_area_ratio=main_area_ratio, tx_ym=tx_ym, building_type=building_type,
    )
    est = estimate(bundle, sample, parking_count)

    st.divider()
    st.caption(f"建物型態：{building_type}")
    m1, m2 = st.columns(2)
    m1.metric("合理純屋單價", f"{est.pred_unit:.1f} 萬/坪",
              f"區間 {est.low_unit:.1f}～{est.high_unit:.1f}", delta_color="off", delta_arrow="off")
    m2.metric("合理總價中位數（含車位）", f"{est.est_total:,.0f} 萬",
              f"區間 {est.low_total:,.0f}～{est.high_total:,.0f} 萬", delta_color="off", delta_arrow="off")

    if parking_count > 0:
        st.info(f"🚗 {living_zone} 平均車位行情：約 **{est.park_unit:.0f} 萬/個**（已計入 {est.park_total:.0f} 萬）")

    if asking_total_wan:
        v = judge_asking_price(asking_total_wan, est.est_total)
        show = {"success": st.success, "warning": st.warning, "error": st.error}[v.level]
        show(f"{v.icon} 開價 {asking_total_wan:,} 萬（與模型差 {v.diff_wan:+,.0f} 萬 / {v.diff_pct:+.1f}%）→ **{v.message}**")
