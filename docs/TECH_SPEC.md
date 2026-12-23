# 技術規格書（Technical Specification）

**專案名稱**：桃園／中壢 AI 看房估價系統（Taoyuan Housing AI）  
**技術負責人**：saj255198-byte  
**對應程式碼**：[app.py](../app.py)、[estimator.py](../estimator.py)、[房價預測.ipynb](../房價預測.ipynb)

---

## 1. 執行環境與技術棧規格

| 層級 | 技術選型 | 版本（鎖定於 `requirements.txt`） | 選型理由 |
| :--- | :--- | :--- | :--- |
| **執行環境** | Python | `3.14`（本機以 `.venv` 隔離） | 與線上環境一致，透過 `.gitignore` 隔離本機虛擬環境 |
| **Web 應用框架** | Streamlit | `1.67.0` | 快速建置互動式表單與雲端免費託管，搭配客製 CSS 達到商業級排版 |
| **機器學習框架** | Scikit-learn | `1.9.1` | `Pipeline` + `ColumnTransformer` 封裝前處理與模型，保證訓練推論一致 |
| **資料處理** | Pandas / NumPy | `3.1.1` / `2.5.4` | 向量化清洗、時間解析與批次特徵敏感度運算 |
| **模型序列化** | Joblib | `1.6.0` | 支援 `compress=3` 壓縮模型與元數據打包（5.8 MB） |
| **本地資料庫** | SQLite 3 | Python 內建 | 零伺服器維運成本，主鍵去重支援多季實價登錄增量匯入 |

---

## 2. 資料管線與資料表規格

### 2.1 離線資料漏斗（ETL Pipeline）
1. **原始匯入層（`taoyuan_housing.db` → `raw_transactions`：32,061 筆）**
   - 來源：內政部不動產交易實價登錄多季 ZIP（成屋買賣 + 預售屋買賣），篩選桃園區與中壢區。
   - 去重機制：以內政部「編號（`serial_no`）」為主鍵，使用 `INSERT OR IGNORE` 確保可重複執行。
2. **清洗與特徵層（`clean_housing`：16,970 筆）**
   - 交易時間篩選：民國 113 年起（`tx_date_num >= 1130101`）含建物之住家用／國民住宅／集合住宅交易。
   - 雜訊剔除：以正規表達式排除 `親友|員工|關係人|毛胚|頂樓加蓋|頂加|夾層|急買急賣|債權|瑕疵|凶宅`。
   - **純房屋單價拆算**：有明確車位面積與價格者，扣除 `parking_price` 與 `parking_area_m2`；針對「有車位面積但車位總價填 0」之案件，改採內政部 `unit_price_m2` 換算單價，避免低估。
   - 極端值過濾：保留純屋單價 `12～95` 萬/坪、純屋坪數 `8～150` 坪。
3. **建模與線上資料集**
   - **建模集（11,838 筆）**：限定 `成屋買賣` + `住宅大樓 / 華廈` + `net_house_ping >= 18`，涵蓋 14 個細分生活圈，時間區間 `202401`–`202608`。
   - **相似案例參考集（[recent_comps.csv](../recent_comps.csv)：8,001 筆，901 KB）**：篩選 `tx_ym >= 202501`，並將門牌去識別化至路／街／巷／弄層級。

---

## 3. 特徵工程與模型規格

### 3.1 模型輸入特徵（15 維）
- **類別特徵（4 維，經 `OneHotEncoder(handle_unknown="ignore")` 編碼）**：
  `living_zone`（14 生活圈）、`building_type`、`has_management`、`has_elevator`
- **數值特徵（11 維，`passthrough`）**：
  `house_age`、`net_house_ping`、`main_area_ratio`（主建物佔比／得房率）、`floor_num`、`total_floors_num`、`floor_ratio`（`clip(0, 1)`）、`room`、`hall`、`bath`、`has_parking`、`tx_ym`

### 3.2 模型架構與超參數
- **驗證方式**：時序切分（`tx_ym < 202601` 訓練，`202601–202608` 盲測），防止未來資訊洩漏。
- **採用模型**：`RandomForestRegressor(n_estimators=150, max_depth=14, min_samples_leaf=5, n_jobs=-1, random_state=42)`
- **最終封存**：使用全量 11,838 筆重訓後以 `compress=3` 存為 `taoyuan_rf_model.joblib`。

### 3.3 `taoyuan_rf_model.joblib` Bundle Schema
```python
{
    "model": Pipeline,              # ("prep", ColumnTransformer) -> ("model", RandomForestRegressor)
    "parking_map": dict[str, float],# 14 個生活圈各自之平均車位價格（萬）
    "mae": float,                   # 時序盲測 MAE（3.59 萬/坪）
    "max_tx_ym": int,               # 訓練資料最新年月（202608）
    "default_parking_wan": float,   # 生活圈查無車位行情時之後備值（190.0）
}
```

---

## 4. 共用推論模組介面規格（`estimator.py`）

為消除 Notebook 與 Web App 邏輯重複，所有計算邏輯集中於 [estimator.py](../estimator.py)：

| 函式／資料結構 | 職責說明 | 關鍵演算法／規則 |
| :--- | :--- | :--- |
| `infer_building_type(total_floors)` | 依總樓層判定建物型態 | `>= 11` → 住宅大樓；`< 11` → 華廈 |
| `resolve_tx_ym(bundle, today)` | 決定推論基準年月 | `min(當月 YYYYMM, bundle["max_tx_ym"])` |
| `build_sample(...)` | 組成單筆 15 維推論 `DataFrame` | 自動計算與裁切 `floor_ratio ∈ [0.0, 1.0]` |
| `predict_unit_range(model, sample, mae)` | 預測純屋單價與動態區間 | `half = max(mae, (P90 - P10) / 2)`（取 150 棵樹分佈），下限 `12.0` |
| `estimate(bundle, sample, parking_count)` | 彙算單價、車位與總價區間 | 回傳 `Estimate` dataclass |
| `judge_asking_price(asking, est_total)` | 分級開價建議 | 依 `-5% / +5% / +15%` 門檻回傳 `Verdict` dataclass；防分母 `<= 0` |
| `explain_price_factors(model, sample)` | 單筆條件敏感度拆解 | 單次 6 筆批次推論，對比基準屋（15年/30坪/7-14樓/65%/3房含車） |
| `find_similar_comps(comps_df, ...)` | 檢索同生活圈相似成交 | 依 `|age_diff|/5 + |ping_diff|/8` 升冪、`tx_ym` 降冪取 Top 5 |

---

## 5. 前端互動與資安實作規格

- **主題與對比度**：[.streamlit/config.toml](../.streamlit/config.toml) 設定 `base = "light"`，並於 `app.py` 注入高優先權 CSS 鎖定 `#F5F7F6` 底色、`#F8FAF9` 輸入框與 `#1A2421` 文字。
- **渲染防錯**：所有 HTML 區塊經 `render_html()` 清除前置空白，避免 Markdown 誤判為程式碼區塊；動態字串皆經 `html.escape()` 跳脫。
- **錯誤隔離與狀態清除**：`results_slot = st.empty()` 統一承載結果；輸入不合法時呼叫 `results_slot.error(...)` 完全清除舊狀態；`showErrorDetails = "none"` 隱藏系統堆疊。
