import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="桃園／中壢 AI 看房估價", page_icon="🏠", layout="centered")

@st.cache_resource
def load_bundle():
    return joblib.load("taoyuan_rf_model.joblib")

bundle = load_bundle()
model = bundle["model"]
parking_map = bundle["parking_map"]

st.title("🏠 桃園／中壢 AI 看房估價計算機")
st.caption("輸入物件條件與賣方開價，即時比對近兩年實價登錄模型行情")

zones = sorted(list(parking_map.keys()))
default_idx = zones.index("中壢_內壢生活圈") if "中壢_內壢生活圈" in zones else 0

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

    with st.expander("進階條件（得房率／廳衛／屋型）"):
        main_area_ratio = st.slider("主建物佔比（得房率）", 0.45, 0.85, 0.65, 0.01)
        hall = st.number_input("廳數", 0, 5, 2)
        bath = st.number_input("衛數", 1, 5, 2)
        building_type = st.selectbox("建物型態", ["住宅大樓(11層含以上有電梯)", "華廈(10層含以下有電梯)"])

    asking_total_wan = st.number_input("🏷️ 賣方開價總價（萬，選填）", min_value=0, max_value=20000, value=1200, step=10)
    submitted = st.form_submit_button("🔍 立即 AI 估價", use_container_width=True)

if submitted:
    sample = pd.DataFrame([{
        "living_zone": living_zone,
        "building_type": building_type,
        "has_management": "有",
        "has_elevator": "有",
        "house_age": float(house_age),
        "net_house_ping": float(net_house_ping),
        "main_area_ratio": float(main_area_ratio),
        "floor_num": float(floor_num),
        "total_floors_num": float(total_floors_num),
        "floor_ratio": min(max(floor_num / max(total_floors_num, 1), 0.0), 1.0),
        "room": int(room),
        "hall": int(hall),
        "bath": int(bath),
        "has_parking": 1 if parking_count > 0 else 0,
        "tx_ym": 202612,
    }])

    pred_unit = float(model.predict(sample)[0])
    low_unit, high_unit = max(pred_unit - 2.5, 12.0), pred_unit + 2.5
    park_unit = parking_map.get(living_zone, 190.0)
    park_total = park_unit * parking_count

    est_total = pred_unit * net_house_ping + park_total
    low_total = low_unit * net_house_ping + park_total
    high_total = high_unit * net_house_ping + park_total

    st.divider()
    m1, m2 = st.columns(2)
    m1.metric("合理純屋單價", f"{pred_unit:.1f} 萬/坪", f"區間 {low_unit:.1f}～{high_unit:.1f}")
    m2.metric("合理總價中位數（含車位）", f"{est_total:,.0f} 萬", f"區間 {low_total:,.0f}～{high_total:,.0f} 萬")

    if parking_count > 0:
        st.info(f"🚗 {living_zone} 平均車位行情：約 **{park_unit:.0f} 萬/個**（已計入 {park_total:.0f} 萬）")

    if asking_total_wan > 0:
        diff_wan = asking_total_wan - est_total
        diff_pct = (diff_wan / est_total) * 100
        if diff_pct <= -5:
            st.success(f"🔥 開價 {asking_total_wan:,} 萬（比模型低 {abs(diff_wan):,.0f} 萬 / {diff_pct:+.1f}%）→ **明顯低於行情，建議優先看屋！**")
        elif diff_pct <= 5:
            st.success(f"✅ 開價 {asking_total_wan:,} 萬（與模型差 {diff_wan:+,.0f} 萬 / {diff_pct:+.1f}%）→ **貼近市場合理價，可正常出價。**")
        elif diff_pct <= 15:
            st.warning(f"⚠️ 開價 {asking_total_wan:,} 萬（高出模型 {diff_wan:+,.0f} 萬 / {diff_pct:+.1f}%）→ **常見開價水分，建議從 {est_total:,.0f} 萬附近起談。**")
        else:
            st.error(f"🚨 開價 {asking_total_wan:,} 萬（高出模型 {diff_wan:+,.0f} 萬 / {diff_pct:+.1f}%）→ **開價明顯偏高，建議大幅議價或觀望。**")