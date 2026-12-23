# 🏠 桃園／中壢 AI 看房估價系統（Taoyuan Housing AI）

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://nriujz8dvjgpvy7uahkjad.streamlit.app/)

端到端（End-to-End）不動產實價登錄資料管線、機器學習估價模型與雲端互動估價計算機。輸入物件條件與賣方開價，即時比對近兩年桃園區與中壢區實價登錄行情，提供**合理純屋單價、動態行情區間、區域車位行情、定價因子拆解、近期相似成交 Top 5 與分級議價建議**。

- **線上 Demo**：https://nriujz8dvjgpvy7uahkjad.streamlit.app/

---

## 系統架構（End-to-End Pipeline）

```mermaid
flowchart LR
    A[內政部實價登錄多季 ZIP] --> B[SQLite ETL 主鍵去重<br/>32,061 筆]
    B --> C[資料清洗與領域特徵工程<br/>拆算車位 / 14 生活圈 / 中文樓層<br/>16,970 筆]
    C --> D[成屋大樓與華廈建模集<br/>11,838 筆]
    D --> E[時序切分驗證<br/>2024-2025 訓練 / 2026 盲測]
    E --> F[Random Forest 模型封存<br/>taoyuan_rf_model.joblib]
    F --> G[共用推論模組 estimator.py]
    G --> H[Streamlit Cloud 線上應用<br/>估價 + 因子拆解 + 相似成交]
```

---

## 資料規模與模型表現

- **資料來源**：內政部不動產交易實價登錄（桃園區、中壢區，2024/01–2026/08）
- **資料清洗**：排除親友、員工、毛胚、頂加、夾層、瑕疵、凶宅等特殊交易；精準扣除車位價格與面積，還原**純房屋單價（萬/坪）**
- **驗證策略**：採**時序切分**（`tx_ym < 202601` 訓練，`202601–202608` 盲測），避免隨機切分造成未來資訊洩漏（Data Leakage）

| 模型 | 盲測 MAE（萬/坪） | 盲測 MAPE（%） | 解釋力 $R^2$ | 採用狀態 |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest（隨機森林）** | **3.59** | **10.18%** | 0.8096 | **✅ 上線模型** |
| Gradient Boosting（GBDT） | 3.61 | 10.18% | **0.8171** | 對照基準 |

### 為什麼選擇 Random Forest？
1. 在中小規模表格資料（11,838 筆）上表現穩定、對異常值穩健，盲測 MAE 最低（3.59 萬/坪）。
2. 150 棵獨立決策樹天然可輸出預測分佈（P10–P90），能結合盲測 MAE 計算**依物件不確定性動態調整的合理估價區間**。
3. 壓縮後模型僅 5.8 MB，無須深度學習框架即可於免費雲端環境秒速啟動。

---

## 核心功能亮點

- **動態估價區間**：結合盲測 MAE 與隨機森林樹間 P10–P90 分佈，資料較稀少條件自動放寬區間。
- **防外插基準鎖定**：自動取「本月」與「訓練資料最新月份」較早者，並於介面明確標示估價基準年月。
- **定價因子拆解**：透過局部反事實敏感度分析，即時呈現屋齡、坪數、樓層、得房率與格局對單價的加減分。
- **同生活圈相似成交 Top 5**：估價同時列出同生活圈屋齡與坪數最相近的實際成交案例作為佐證。
- **共用模組架構**：Notebook 與 Streamlit App 共用 `estimator.py`，確保實驗與線上推論邏輯 100% 一致。

---

## 專案文件（Engineering Docs）

| 文件 | 內容說明 |
| :--- | :--- |
| [需求規格書 (REQUIREMENTS_SPEC.md)](./docs/REQUIREMENTS_SPEC.md) | 專案痛點、FR/NFR 功能規格與可執行驗收標準（AC-01～AC-06） |
| [技術規格書 (TECH_SPEC.md)](./docs/TECH_SPEC.md) | ETL 資料漏斗、15 維特徵定義、`estimator.py` 介面與資安設計 |
| [系統架構圖 (ARCHITECTURE.md)](./docs/ARCHITECTURE.md) | 離線訓練與線上推論架構圖、請求序列圖（Sequence Diagram）與資料漏斗 |
| [模型卡與評估報告 (MODEL_CARD_AND_EVALUATION.md)](./docs/MODEL_CARD_AND_EVALUATION.md) | 時序盲測結果、14 個生活圈實測樣本分佈、已知限制與季度維運 SOP |
| [QA 驗收報告 (QA_CHECKLIST_AND_REPORT.md)](./docs/QA_CHECKLIST_AND_REPORT.md) | 單元測試、無頭 AppTest 與實機瀏覽器 QA 驗收矩陣 |

---

## 專案結構

```text
.
├── app.py                        # Streamlit 互動估價介面
├── estimator.py                  # 核心推論、動態區間、因子拆解與相似案例檢索模組
├── taoyuan_rf_model.joblib       # 封存之 Random Forest Pipeline 與行情設定（5.8 MB）
├── recent_comps.csv              # 2025/01 起去識別化近期成屋摘要（供 Top 5 參考）
├── requirements.txt              # 鎖定版本之相依套件
├── .streamlit/
│   └── config.toml               # 淺色高對比主題與隱藏錯誤堆疊設定
├── docs/                         # 需求規格、技術規格、架構圖、模型卡與 QA 報告
├── tests/
│   └── test_estimator.py         # 單元測試（unittest / pytest 相容）
└── 房價預測.ipynb                 # 完整 ETL、資料清洗、特徵工程與模型訓練實驗紀錄
```

---

## 本機執行與測試

```bash
# 1. 安裝相依套件
pip install -r requirements.txt

# 2. 啟動 Streamlit 應用
streamlit run app.py

# 3. 執行單元測試
python3 -m unittest discover -s tests -v
```
