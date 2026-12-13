from html import escape
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from estimator import (
    build_sample,
    estimate,
    explain_price_factors,
    find_similar_comps,
    infer_building_type,
    judge_asking_price,
    resolve_tx_ym,
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "taoyuan_rf_model.joblib"
COMPS_PATH = BASE_DIR / "recent_comps.csv"
DEFAULT_ZONE = "中壢_內壢生活圈"

st.set_page_config(
    page_title="桃園・中壢實價估價系統",
    layout="centered",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
  @import url('https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;600;700&display=swap');

  html, body, [class*="css"] {
    font-family: "Noto Sans TC", -apple-system, BlinkMacSystemFont, "PingFang TC", "Microsoft JhengHei", sans-serif;
    color: #1A2421;
  }

  /* 無論使用者瀏覽器為淺色或深色模式，統一鎖定高對比淺色版面 */
  [data-testid="stAppViewContainer"], .stApp {
    background-color: #F5F7F6 !important;
    color: #1A2421 !important;
  }

  /* 隱藏預設多餘的頂部裝飾，保留右上角選單 */
  header[data-testid="stHeader"] {
    background: rgba(245, 247, 246, 0.9) !important;
    backdrop-filter: blur(8px);
  }
  header[data-testid="stHeader"] button, header[data-testid="stHeader"] svg {
    color: #1A2421 !important;
    fill: #1A2421 !important;
  }

  .block-container {
    max-width: 860px;
    padding-top: 2.2rem;
    padding-bottom: 3.5rem;
  }

  /* 品牌頁首 */
  .brand-header {
    background: #FFFFFF;
    border: 1px solid #E2E8E5;
    border-top: 4px solid #006B4E;
    border-radius: 12px;
    padding: 24px 28px 22px;
    margin-bottom: 20px;
    box-shadow: 0 2px 10px rgba(16, 38, 30, 0.04);
  }
  .brand-eyebrow {
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.12em;
    color: #006B4E !important;
    text-transform: uppercase;
    margin-bottom: 6px;
  }
  .brand-header h1.brand-title {
    font-size: 26px;
    font-weight: 700;
    color: #12201B !important;
    line-height: 1.3;
    margin: 0 0 8px 0;
    padding: 0;
  }
  .brand-header p.brand-sub {
    font-size: 14px;
    color: #5A6B65 !important;
    line-height: 1.6;
    margin: 0 0 14px 0;
  }
  .meta-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }
  .meta-pill {
    display: inline-flex;
    align-items: center;
    font-size: 12px;
    font-weight: 500;
    color: #364942;
    background: #F2F6F4;
    border: 1px solid #DCE5E1;
    border-radius: 6px;
    padding: 4px 10px;
  }

  /* 表單卡片質感化與高對比輸入元件 */
  div[data-testid="stForm"] {
    background: #FFFFFF !important;
    border: 1px solid #E2E8E5;
    border-radius: 12px;
    padding: 24px 28px 22px;
    box-shadow: 0 2px 10px rgba(16, 38, 30, 0.04);
  }
  div[data-testid="stForm"] label,
  div[data-testid="stForm"] label p,
  div[data-testid="stForm"] summary,
  div[data-testid="stForm"] summary p,
  div[data-testid="stForm"] [data-testid="stExpander"] p {
    color: #1A2421 !important;
  }
  div[data-testid="stForm"] [data-testid="stCaptionContainer"] p {
    color: #5A6B65 !important;
  }
  div[data-testid="stForm"] [data-baseweb="input"],
  div[data-testid="stForm"] [data-baseweb="base-input"],
  div[data-testid="stForm"] [data-testid="stNumberInputContainer"],
  div[data-testid="stForm"] [data-baseweb="select"] > div,
  div[data-testid="stForm"] input {
    background-color: #F8FAF9 !important;
    border-color: #D2DCD7 !important;
    color: #1A2421 !important;
  }
  div[data-baseweb="popover"],
  div[data-baseweb="popover"] ul,
  div[data-baseweb="popover"] li {
    background-color: #FFFFFF !important;
    color: #1A2421 !important;
  }
  div[data-testid="stForm"] input,
  div[data-testid="stForm"] [data-baseweb="select"] span,
  div[data-testid="stForm"] [data-baseweb="select"] div {
    color: #1A2421 !important;
    -webkit-text-fill-color: #1A2421 !important;
  }
  div[data-testid="stForm"] input::placeholder {
    color: #7D8C86 !important;
    -webkit-text-fill-color: #7D8C86 !important;
  }
  div[data-testid="stForm"] button[aria-label="Step down"],
  div[data-testid="stForm"] button[aria-label="Step up"],
  div[data-testid="stForm"] [data-testid="stNumberInputStepDown"],
  div[data-testid="stForm"] [data-testid="stNumberInputStepUp"] {
    background-color: #EFF3F1 !important;
    color: #1A2421 !important;
  }
  div[data-testid="stForm"] [data-testid="stExpander"] {
    background-color: #FAFBFB !important;
    border: 1px solid #E2E8E5 !important;
    border-radius: 8px;
  }
  .form-section-title {
    font-size: 14px;
    font-weight: 700;
    color: #12201B;
    letter-spacing: 0.02em;
    padding-bottom: 8px;
    margin: 2px 0 12px 0;
    border-bottom: 1px solid #EDF1EF;
  }

  /* 表單送出按鈕：信義綠實心按鈕 */
  div[data-testid="stFormSubmitButton"] button {
    background-color: #006B4E;
    color: #FFFFFF;
    border: none;
    border-radius: 8px;
    height: 46px;
    font-size: 15px;
    font-weight: 600;
    letter-spacing: 0.04em;
    transition: background-color 0.15s ease, box-shadow 0.15s ease;
  }
  div[data-testid="stFormSubmitButton"] button:hover {
    background-color: #00543D;
    color: #FFFFFF;
    box-shadow: 0 4px 12px rgba(0, 107, 78, 0.22);
  }

  /* 結果區塊卡片 */
  .result-card {
    background: #FFFFFF;
    border: 1px solid #E2E8E5;
    border-radius: 12px;
    padding: 24px 28px;
    margin-top: 20px;
    box-shadow: 0 2px 10px rgba(16, 38, 30, 0.04);
  }
  .result-header {
    display: flex;
    justify-content: space-between;
    align-items: baseline;
    flex-wrap: wrap;
    gap: 8px;
    padding-bottom: 14px;
    margin-bottom: 18px;
    border-bottom: 1px solid #EDF1EF;
  }
  .result-title {
    font-size: 17px;
    font-weight: 700;
    color: #12201B;
  }
  .result-spec {
    font-size: 13px;
    color: #5A6B65;
  }

  /* KPI 雙欄估價卡 */
  .kpi-row {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 16px;
  }
  @media (max-width: 640px) {
    .kpi-row { grid-template-columns: 1fr; }
  }
  .kpi-box {
    background: #F8FAF9;
    border: 1px solid #E2E8E5;
    border-radius: 10px;
    padding: 18px 20px;
  }
  .kpi-box.primary {
    background: #F2F8F5;
    border-color: #BFE0D2;
  }
  .kpi-label {
    font-size: 13px;
    font-weight: 600;
    color: #4A5D56;
    margin-bottom: 6px;
  }
  .kpi-value {
    font-size: 32px;
    font-weight: 700;
    color: #12201B;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
  }
  .kpi-box.primary .kpi-value {
    color: #006B4E;
  }
  .kpi-unit {
    font-size: 15px;
    font-weight: 500;
    color: #4A5D56;
    margin-left: 4px;
  }
  .kpi-sub {
    margin-top: 8px;
    font-size: 12.5px;
    color: #5A6B65;
    line-height: 1.5;
  }

  /* 開價比對橫幅與價格落點條 */
  .verdict-box {
    margin-top: 18px;
    border-radius: 10px;
    padding: 16px 20px;
    border: 1px solid #E2E8E5;
    border-left-width: 4px;
    background: #FAFBFB;
  }
  .verdict-box.success { border-left-color: #006B4E; background: #F4FAF7; border-color: #CDE6DB; }
  .verdict-box.warning { border-left-color: #C87A19; background: #FDF9F2; border-color: #F0DFC1; }
  .verdict-box.error   { border-left-color: #C43E2F; background: #FDF5F4; border-color: #F1CFCB; }

  .verdict-top {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 6px;
  }
  .verdict-tag {
    display: inline-block;
    font-size: 12px;
    font-weight: 700;
    padding: 3px 10px;
    border-radius: 999px;
    color: #FFFFFF;
  }
  .verdict-box.success .verdict-tag { background: #006B4E; }
  .verdict-box.warning .verdict-tag { background: #C87A19; }
  .verdict-box.error   .verdict-tag { background: #C43E2F; }

  .verdict-headline {
    font-size: 15px;
    font-weight: 700;
    color: #12201B;
    font-variant-numeric: tabular-nums;
  }
  .verdict-msg {
    font-size: 13.5px;
    color: #3E4F49;
    line-height: 1.55;
  }

  /* 價格區間位置條 */
  .gauge-wrap {
    margin-top: 14px;
    padding-top: 12px;
    border-top: 1px solid rgba(18, 32, 27, 0.08);
  }
  .gauge-track {
    position: relative;
    height: 8px;
    background: #E2E8E5;
    border-radius: 999px;
    margin: 18px 0 8px;
  }
  .gauge-band {
    position: absolute;
    top: 0;
    height: 8px;
    background: #8CC8B3;
    border-radius: 999px;
  }
  .gauge-mid {
    position: absolute;
    top: -4px;
    width: 2px;
    height: 16px;
    background: #006B4E;
  }
  .gauge-pin {
    position: absolute;
    top: -6px;
    width: 14px;
    height: 14px;
    margin-left: -7px;
    border-radius: 50%;
    background: #12201B;
    border: 2.5px solid #FFFFFF;
    box-shadow: 0 1px 4px rgba(0,0,0,0.3);
  }
  .gauge-labels {
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: #5A6B65;
    font-variant-numeric: tabular-nums;
  }

  /* 定價因子拆解條（客製化水平雙向條） */
  .factor-list {
    display: flex;
    flex-direction: column;
    gap: 12px;
    margin-top: 10px;
  }
  .factor-item {
    display: grid;
    grid-template-columns: 185px 1fr 88px;
    align-items: center;
    gap: 12px;
    font-size: 13.5px;
  }
  @media (max-width: 640px) {
    .factor-item { grid-template-columns: 1fr 82px; }
    .factor-bar-bg { display: none; }
  }
  .factor-name {
    color: #2D3D37;
    font-weight: 500;
    white-space: nowrap;
  }
  .factor-bar-bg {
    position: relative;
    height: 10px;
    background: #EFF3F1;
    border-radius: 999px;
    overflow: hidden;
  }
  .factor-center {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    width: 1px;
    background: #C5D1CC;
  }
  .factor-fill-pos {
    position: absolute;
    left: 50%;
    top: 0;
    bottom: 0;
    background: #006B4E;
    border-radius: 0 999px 999px 0;
  }
  .factor-fill-neg {
    position: absolute;
    right: 50%;
    top: 0;
    bottom: 0;
    background: #C87A19;
    border-radius: 999px 0 0 999px;
  }
  .factor-val {
    text-align: right;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
  }
  .factor-val.pos { color: #006B4E; }
  .factor-val.neg { color: #B4630E; }
  .factor-val.zero { color: #7C8B85; font-weight: 500; }

  /* 相似成交表格（融入卡片內） */
  .comps-table-wrap {
    overflow-x: auto;
    margin-top: 4px;
  }
  .comps-table {
    width: 100%;
    border-collapse: collapse;
    font-size: 13px;
    font-variant-numeric: tabular-nums;
  }
  .comps-table th {
    text-align: left;
    font-size: 12px;
    font-weight: 600;
    color: #5A6B65;
    background: #F5F7F6;
    padding: 9px 10px;
    border-bottom: 1.5px solid #DCE5E1;
    white-space: nowrap;
  }
  .comps-table td {
    padding: 10px 10px;
    border-bottom: 1px solid #EDF1EF;
    color: #1A2421;
    vertical-align: middle;
  }
  .comps-table td.nowrap {
    white-space: nowrap;
  }
  /* 使用說明區塊樣式 */
  .guide-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 12px 20px;
    padding: 4px 2px 6px;
  }
  @media (max-width: 640px) {
    .guide-grid { grid-template-columns: 1fr; }
  }
  .guide-item-title {
    font-size: 13px;
    font-weight: 700;
    color: #006B4E;
    margin-bottom: 3px;
  }
  .guide-item-desc {
    font-size: 12.5px;
    color: #4A5D56;
    line-height: 1.55;
  }
  div[data-testid="stExpander"] {
    background-color: #FFFFFF !important;
    border: 1px solid #E2E8E5 !important;
    border-radius: 10px;
    margin-bottom: 16px;
  }
  div[data-testid="stExpander"] summary,
  div[data-testid="stExpander"] summary p {
    color: #1A2421 !important;
    font-weight: 600;
  }
  .comps-table tr:last-child td {
    border-bottom: none;
  }
  .comps-table tr:hover td {
    background: #F8FAF9;
  }
  .comps-price {
    font-weight: 700;
    color: #006B4E;
    white-space: nowrap;
  }

  /* 頁尾免責說明 */
  .disclaimer {
    margin-top: 24px;
    padding: 14px 18px;
    font-size: 12px;
    color: #6B7C76;
    line-height: 1.65;
    border-top: 1px solid #E2E8E5;
  }
</style>
"""

def render_html(html: str) -> None:
    """移除每行前置縮排再交給 st.markdown，避免 4 空白縮排被 Markdown 誤判為程式碼區塊。"""
    cleaned = "\n".join(line.lstrip() for line in html.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


render_html(CUSTOM_CSS)


@st.cache_resource
def load_bundle(path: Path = MODEL_PATH) -> dict:
    return joblib.load(path)


@st.cache_data
def load_comps(path: Path = COMPS_PATH) -> pd.DataFrame | None:
    if not path.exists():
        return None
    return pd.read_csv(path)


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error(f"找不到模型檔 `{MODEL_PATH.name}`，請先執行 notebook 任務五產生模型。")
    st.stop()

comps_df = load_comps()
parking_map = bundle["parking_map"]
tx_ym = resolve_tx_ym(bundle)
mae = float(bundle.get("mae", 3.59))

# 品牌頁首
render_html(
    f"""
    <div class="brand-header">
      <div class="brand-eyebrow">Taoyuan Real Estate Valuation</div>
      <h1 class="brand-title">桃園・中壢實價估價系統</h1>
      <p class="brand-sub">依內政部不動產實價登錄成屋紀錄建置，拆算車位後還原純房屋單價，提供區域合理行情帶、定價因子拆解與相似成交比對。</p>
      <div class="meta-row">
        <span class="meta-pill">行情基準：{tx_ym // 100} 年 {tx_ym % 100} 月</span>
        <span class="meta-pill">適用類型：成屋住宅大樓・華廈（18 坪以上）</span>
        <span class="meta-pill">時序盲測誤差：±{mae:.2f} 萬/坪</span>
      </div>
    </div>
    """
)

# 使用說明（可收合，不干擾主表單視覺）
with st.expander("使用說明（如何填寫與判讀估價報告）"):
    render_html(
        """
        <div class="guide-grid">
          <div>
            <div class="guide-item-title">1. 純房屋坪數怎麼填？</div>
            <div class="guide-item-desc">請輸入「扣除車位後的建物坪數」（主建物＋附屬建物＋公設）。若仲介只給含車位總坪數，一般平面車位約先扣 8～10 坪。</div>
          </div>
          <div>
            <div class="guide-item-title">2. 合理區間與車位如何計算？</div>
            <div class="guide-item-desc">模型先估出「純房屋單價」，再依該生活圈實價登錄平均車位價加回總價；區間則結合盲測誤差與模型不確定性動態調整。</div>
          </div>
          <div>
            <div class="guide-item-title">3. 定價因子拆解怎麼看？</div>
            <div class="guide-item-desc">以同生活圈的標準屋（15 年、30 坪、7/14 樓、得房率 65%、3 房含車位）為基準，綠色代表加分、琥珀色代表扣分。</div>
          </div>
          <div>
            <div class="guide-item-title">4. 賣方開價比對（選填）</div>
            <div class="guide-item-desc">填入仲介或屋主開價（含車位總價），系統會計算與模型中位數的差距百分比並標示落點，作為看房出價參考。</div>
          </div>
        </div>
        """
    )

zones = sorted(parking_map)
default_idx = zones.index(DEFAULT_ZONE) if DEFAULT_ZONE in zones else 0

with st.form("house_form"):
    st.markdown('<div class="form-section-title">物件基本條件</div>', unsafe_allow_html=True)
    living_zone = st.selectbox("生活圈", zones, index=default_idx)

    col1, col2 = st.columns(2)
    with col1:
        house_age = st.number_input("屋齡（年）", min_value=0.0, max_value=60.0, value=10.0, step=1.0)
        floor_num = st.number_input("所在樓層", min_value=1, max_value=50, value=8, step=1)
        room = st.number_input("房數", min_value=1, max_value=8, value=3, step=1)
    with col2:
        net_house_ping = st.number_input("純房屋坪數（不含車位）", min_value=18.0, max_value=150.0, value=30.0, step=0.5)
        total_floors_num = st.number_input("總樓層數", min_value=1, max_value=50, value=14, step=1)
        parking_count = st.selectbox("車位數量", [0, 1, 2], index=1)

    with st.expander("進階格局條件（得房率・廳衛數）"):
        main_area_ratio = st.slider("主建物佔比（得房率）", 0.45, 0.85, 0.65, 0.01)
        c_hall, c_bath = st.columns(2)
        with c_hall:
            hall = st.number_input("廳數", 0, 5, 2)
        with c_bath:
            bath = st.number_input("衛數", 1, 5, 2)
        st.caption("建物型態依實價登錄定義自動判定：11 層含以上為住宅大樓，10 層含以下為華廈。")

    st.markdown('<div class="form-section-title" style="margin-top:14px;">開價比對（選填）</div>', unsafe_allow_html=True)
    asking_total_wan = st.number_input(
        "賣方開價總價（萬元）",
        min_value=0,
        max_value=20000,
        value=None,
        step=10,
        placeholder="輸入總價即可計算與合理行情的差距；留空則僅顯示估價結果",
    )

    submitted = st.form_submit_button("計算合理行情", width="stretch")

results_slot = st.empty()

if submitted:
    if floor_num > total_floors_num:
        results_slot.error(f"所在樓層（{floor_num} 樓）不可大於總樓層數（{total_floors_num} 樓），請重新確認。")
    else:
        with results_slot.container():
            building_type = infer_building_type(total_floors_num)
            sample = build_sample(
                living_zone=living_zone,
                house_age=house_age,
                net_house_ping=net_house_ping,
                floor_num=floor_num,
                total_floors_num=total_floors_num,
                room=room,
                hall=hall,
                bath=bath,
                parking_count=parking_count,
                main_area_ratio=main_area_ratio,
                tx_ym=tx_ym,
                building_type=building_type,
            )
            est = estimate(bundle, sample, parking_count)
            house_only_total = est.pred_unit * net_house_ping

            # 1. 估價總覽卡片
            total_label = "預估合理總價（含車位）" if parking_count > 0 else "預估合理總價（不含車位）"
            park_line = (
                f"純屋 {house_only_total:,.0f} 萬 ＋ 車位 {est.park_total:,.0f} 萬（該區均價約 {est.park_unit:.0f} 萬/個）"
                if parking_count > 0
                else "未計入車位價格"
            )

            verdict_html = ""
            if asking_total_wan:
                v = judge_asking_price(asking_total_wan, est.est_total)
                span_min = min(est.low_total, asking_total_wan) * 0.94
                span_max = max(est.high_total, asking_total_wan) * 1.06
                span = max(span_max - span_min, 1.0)
                low_pct = (est.low_total - span_min) / span * 100
                high_pct = (est.high_total - span_min) / span * 100
                mid_pct = (est.est_total - span_min) / span * 100
                ask_pct = min(max((asking_total_wan - span_min) / span * 100, 2), 98)

                verdict_html = f"""
                <div class="verdict-box {v.level}">
                  <div class="verdict-top">
                    <span class="verdict-tag">{escape(v.label)}</span>
                    <span class="verdict-headline">
                      開價 {asking_total_wan:,.0f} 萬｜與模型中位數差 {v.diff_wan:+,.0f} 萬（{v.diff_pct:+.1f}%）
                    </span>
                  </div>
                  <div class="verdict-msg">{escape(v.message)}</div>
                  <div class="gauge-wrap">
                    <div class="gauge-labels">
                      <span>合理低標 {est.low_total:,.0f} 萬</span>
                      <span>模型中位數 {est.est_total:,.0f} 萬</span>
                      <span>合理高標 {est.high_total:,.0f} 萬</span>
                    </div>
                    <div class="gauge-track">
                      <div class="gauge-band" style="left:{low_pct:.1f}%; width:{max(high_pct - low_pct, 2):.1f}%;"></div>
                      <div class="gauge-mid" style="left:{mid_pct:.1f}%;"></div>
                      <div class="gauge-pin" style="left:{ask_pct:.1f}%;" title="賣方開價 {asking_total_wan:,.0f} 萬"></div>
                    </div>
                    <div class="gauge-labels">
                      <span>低於行情</span>
                      <span>黑點為賣方開價落點（{asking_total_wan:,.0f} 萬）</span>
                      <span>高於行情</span>
                    </div>
                  </div>
                </div>
                """

            short_type = "住宅大樓" if total_floors_num >= 11 else "華廈"
            render_html(
                f"""
                <div class="result-card">
                  <div class="result-header">
                    <div class="result-title">估價結果報告</div>
                    <div class="result-spec">
                      {escape(living_zone)}｜{short_type}｜屋齡 {house_age:g} 年・{floor_num}/{total_floors_num} 樓・{net_house_ping:g} 坪・{room}房{hall}廳{bath}衛
                    </div>
                  </div>
                  <div class="kpi-row">
                    <div class="kpi-box primary">
                      <div class="kpi-label">預估純屋單價</div>
                      <div class="kpi-value">{est.pred_unit:.1f}<span class="kpi-unit">萬 / 坪</span></div>
                      <div class="kpi-sub">合理行情區間：{est.low_unit:.1f} ～ {est.high_unit:.1f} 萬/坪</div>
                    </div>
                    <div class="kpi-box">
                      <div class="kpi-label">{total_label}</div>
                      <div class="kpi-value">{est.est_total:,.0f}<span class="kpi-unit">萬</span></div>
                      <div class="kpi-sub">合理成交區間：{est.low_total:,.0f} ～ {est.high_total:,.0f} 萬<br>{park_line}</div>
                    </div>
                  </div>
                  {verdict_html}
                </div>
                """
            )

            # 2. 定價因子拆解（客製化水平雙向條）
            factors_df = explain_price_factors(bundle["model"], sample)
            max_abs = max(float(factors_df["單價影響 (萬/坪)"].abs().max()), 0.5)
            factor_rows_html = []
            for _, row in factors_df.iterrows():
                name = escape(str(row["條件因子"]))
                val = float(row["單價影響 (萬/坪)"])
                width_pct = min(abs(val) / max_abs * 48.0, 48.0)
                if val > 0.05:
                    bar_html = f'<div class="factor-fill-pos" style="width:{width_pct:.1f}%;"></div>'
                    val_cls, val_str = "pos", f"+{val:.2f} 萬/坪"
                elif val < -0.05:
                    bar_html = f'<div class="factor-fill-neg" style="width:{width_pct:.1f}%;"></div>'
                    val_cls, val_str = "neg", f"{val:.2f} 萬/坪"
                else:
                    bar_html = ""
                    val_cls, val_str = "zero", "0.00 萬/坪"
                factor_rows_html.append(
                    f'<div class="factor-item">'
                    f'<div class="factor-name">{name}</div>'
                    f'<div class="factor-bar-bg"><div class="factor-center"></div>{bar_html}</div>'
                    f'<div class="factor-val {val_cls}">{val_str}</div>'
                    f'</div>'
                )

            render_html(
                f"""
                <div class="result-card">
                  <div class="result-header">
                    <div class="result-title">定價因子拆解</div>
                    <div class="result-spec">同生活圈內，對比標準屋（15年・30坪・7/14樓・得房率65%）之單價加減分</div>
                  </div>
                  <div class="factor-list">
                    {''.join(factor_rows_html)}
                  </div>
                </div>
                """
            )

            # 3. 同生活圈近期相似成交參考（Top 5，融入卡片內）
            if comps_df is not None:
                similar = find_similar_comps(comps_df, living_zone, house_age, net_house_ping, top_k=5)
                if not similar.empty:
                    comp_rows_html = []
                    for _, r in similar.iterrows():
                        ym_str = str(int(r["tx_ym"]))
                        ym_fmt = f"{ym_str[:4]}/{ym_str[4:6]}"
                        layout_fmt = f"{int(r['room'])}房{int(r['hall'])}廳{int(r['bath'])}衛"
                        comp_rows_html.append(
                            f"<tr>"
                            f"<td class='nowrap'>{ym_fmt}</td>"
                            f"<td>{escape(str(r['address']))}</td>"
                            f"<td class='nowrap'>{r['house_age']:.1f} 年</td>"
                            f"<td class='nowrap'>{escape(str(r['tx_floor']))}</td>"
                            f"<td class='nowrap'>{r['net_house_ping']:.1f} 坪</td>"
                            f"<td class='nowrap'>{layout_fmt}</td>"
                            f"<td class='comps-price'>{r['unit_price_wan_ping']:.1f} 萬/坪</td>"
                            f"</tr>"
                        )
                    render_html(
                        f"""
                        <div class="result-card">
                          <div class="result-header" style="margin-bottom:12px;">
                            <div class="result-title">{escape(living_zone)}・近期相似實價成交參考</div>
                            <div class="result-spec">依屋齡與純屋坪數相近度排序（Top 5）</div>
                          </div>
                          <div class="comps-table-wrap">
                            <table class="comps-table">
                              <thead>
                                <tr><th>交易年月</th><th>門牌路段</th><th>屋齡</th><th>樓層</th><th>純屋坪數</th><th>格局</th><th>實際單價</th></tr>
                              </thead>
                              <tbody>{''.join(comp_rows_html)}</tbody>
                            </table>
                          </div>
                        </div>
                        """
                    )

            render_html(
                """
                <div class="disclaimer">
                  說明：本估價結果係依據內政部實價登錄公開資料與隨機森林模型推算，已排除親友、毛胚、頂加等特殊案件並拆算車位單價；惟實際成交價仍受室內屋況裝潢、社區管理品質、建商品牌、面景棟距與買賣雙方條件影響，本系統數據僅供看房行情參考。
                </div>
                """
            )
