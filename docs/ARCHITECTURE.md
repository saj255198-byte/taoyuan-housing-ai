# 系統架構圖與資料流說明（Architecture）

本文件以可視化架構圖呈現「離線資料管線與模型訓練」及「線上雲端推論服務」的完整邊界與互動流程（GitHub 可直接預覽以下 Mermaid 圖表）。

---

## 1. End-to-End 系統與部署架構

```mermaid
flowchart TB
    subgraph Offline["離線 ETL 與模型訓練管線（本機執行 / 房價預測.ipynb）"]
        ZIP["內政部實價登錄多季 ZIP<br/>(./data)"] --> ETL["任務二：SQLite ETL 管線<br/>編號主鍵去重入庫"]
        ETL --> DB[("taoyuan_housing.db<br/>raw_transactions: 32,061 筆")]
        DB --> CLEAN["任務三：清洗與特徵工程<br/>剔除特殊交易 / 拆算車位 / 14 生活圈<br/>clean_housing: 16,970 筆"]
        CLEAN --> TRAIN["任務四～五：時序切分驗證與重訓<br/>成屋大樓與華廈 11,838 筆<br/>RandomForestRegressor (150 trees)"]
        CLEAN --> EXPORT["匯出近期成交摘要<br/>門牌去識別化至路/街/巷/弄"]
    end

    TRAIN -->|"compress=3 (5.8 MB)"| ART1["taoyuan_rf_model.joblib"]
    EXPORT -->|"2025/01 起 (901 KB)"| ART2["recent_comps.csv"]

    subgraph Online["線上雲端推論服務（Streamlit Community Cloud）"]
        ART1 --> APP["app.py<br/>信義風高對比互動介面"]
        ART2 --> APP
        EST["estimator.py<br/>共用推論 / P10-P90 / 因子拆解 / 相似檢索"] <--> APP
        CFG[".streamlit/config.toml<br/>淺色主題 + showErrorDetails=none"] --> APP
        USER["使用者瀏覽器"] <-->|"HTTPS"| APP
    end
```

---

## 2. 線上推論請求序列圖（Sequence Diagram）

```mermaid
sequenceDiagram
    actor User as 使用者
    participant UI as app.py (Streamlit)
    participant Core as estimator.py
    participant Model as taoyuan_rf_model.joblib
    participant Comps as recent_comps.csv

    User->>UI: 填寫物件條件與開價，點擊「計算合理行情」
    alt 所在樓層 > 總樓層數
        UI->>UI: results_slot.error() 清除舊結果並顯示錯誤提示
    else 輸入驗證通過
        UI->>Core: build_sample(...)（自動判定建物型態與鎖定基準年月）
        Core->>Model: estimate(bundle, sample, parking_count)
        Model-->>Core: 150 棵樹預測值（單價中位數 + P10/P90 區間）
        Core-->>UI: 回傳 Estimate（單價 / 總價 / 車位拆算）
        opt 有填寫賣方開價
            UI->>Core: judge_asking_price(asking, est_total)
            Core-->>UI: 回傳 Verdict（4 級建議與差距百分比）
        end
        UI->>Core: explain_price_factors(model, sample)
        Core->>Model: 單次 6 筆批次反事實推論
        Model-->>Core: 各條件加減分（萬/坪）
        UI->>Core: find_similar_comps(comps_df, living_zone, ...)
        Core->>Comps: 篩選同生活圈並依屋齡/坪數差距排序
        Comps-->>UI: Top 5 相似成交紀錄
        UI-->>User: html.escape() 安全渲染結果卡片與免責說明
    end
```

---

## 3. 資料清洗漏斗（Data Funnel）

```mermaid
flowchart LR
    R["原始實價登錄<br/>32,061 筆"] -->|"篩選 113 年起住宅<br/>剔除親友/毛胚/頂加/凶宅<br/>拆算車位與過濾極端單價"| C["clean_housing<br/>16,970 筆"]
    C -->|"限定成屋買賣<br/>住宅大樓與華廈<br/>純屋坪數 >= 18 坪"| M["建模訓練集<br/>11,838 筆<br/>(2024/01 - 2026/08)"]
    M -->|"2025/01 起交易<br/>門牌去識別化"| S["recent_comps.csv<br/>8,001 筆<br/>(線上相似案例庫)"]
```
