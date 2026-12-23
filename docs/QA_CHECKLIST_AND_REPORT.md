# QA 驗收報告與可執行測試指南（QA Checklist & Report）

本文件彙整對應 [需求規格書（REQUIREMENTS_SPEC.md）](./REQUIREMENTS_SPEC.md) 的自動化測試、端到端介面測試與資安檢查結果。

---

## 1. 一鍵執行驗證指令

```bash
# 1. 啟動虛擬環境
source .venv/bin/activate

# 2. 執行核心單元測試與整合測試（對應 AC-01 ~ AC-04）
python3 -m unittest discover -s tests -v

# 3. 執行 Streamlit 無頭端到端渲染測試（對應 AC-05）
python3 -c "
from streamlit.testing.v1 import AppTest
at = AppTest.from_file('app.py').run()
assert not at.exception
at.number_input[-1].set_value(1250)
at.button[0].click().run()
assert not at.exception
print('AppTest PASSED!')
"
```

---

## 2. 驗收測試結果矩陣

| 驗收編號 | 測試項目 | 預期結果 | 實測結果 | 狀態 |
| :--- | :--- | :--- | :--- | :---: |
| **AC-01** | 建物型態自動推論與防外插鎖定 | 11 層以上→大樓、10 層以下→華廈；基準年月鎖定 `<= 202608` | `test_infer_building_type`、`test_resolve_tx_ym_caps_at_training_max` 通過 | ✅ PASS |
| **AC-02** | 估價計算與動態區間 | `low_unit < pred_unit < high_unit`，總價含車位加總精確 | `test_estimate_and_explain` 通過（5 項因子拆解齊全） | ✅ PASS |
| **AC-03** | 開價 4 級分級與邊界防呆 | 依 `-5% / 5% / 15%` 回傳對應建議；基準總價 `<= 0` 拋 `ValueError` | `test_judge_asking_price_tiers` 通過 | ✅ PASS |
| **AC-04** | 相似成交檢索與去識別化 | 回傳 5 筆同生活圈案件；門牌號／地號殘留為 0 | `test_real_comps_lookup` 通過；8,001 筆去識別化驗證 0 筆含「號」 | ✅ PASS |
| **AC-05** | 實機瀏覽器 UI 與錯誤清除 | 淺色高對比無跑版、因子標籤單行不折行、樓層錯誤完全清除舊卡片 | 瀏覽器實機測試（`localhost:8502`）全部通過 | ✅ PASS |
| **AC-06** | 資安與隱私掃描 | 無密鑰／路徑外洩、HTML 經 `escape()`、`showErrorDetails="none"` | 全專案掃描 0 高／中風險 | ✅ PASS |

---

## 3. 實機瀏覽器驗收紀錄摘要

1. **有開價情境（中壢_青埔特區、屋齡 5 年、32 坪、10/15 樓、1 車位、開價 1,850 萬）**：
   - 純屋單價 `41.7 萬/坪`（區間 `38.1～45.3`）、合理總價 `1,560 萬`（區間 `1,445～1,675 萬`）、開價落點條標示「明顯偏高（`+18.6%`）」。
   - 5 項定價因子標籤全數單行呈現，Top 5 實價表格融入卡片內對齊。
2. **無車位／無開價／華廈情境（桃園_中路特區、屋齡 12 年、25 坪、5/9 樓、0 車位）**：
   - 自動切換為 `華廈(10層含以下有電梯)`、總價標題動態顯示 `預估合理總價（不含車位）`（`857 萬`）、無開價比對區塊。
3. **錯誤輸入防呆（所在樓層 20 > 總樓層 15）**：
   - 透過 `results_slot.error(...)` 顯示中文提示並完全清除先前的估價報告、因子拆解與相似成交表格。
