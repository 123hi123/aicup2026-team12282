# 複現第一階段（2026-12-09）

`make_final.py`：從隊友預測檔依序重做 v63 → v63f → v63g → v63h → v98 → v99（原本六支腳本不改，輸出導到 `work\submissions`），最後逐框比對原本的 v99。

執行（約 2 分鐘，RTX 3070）：

    D:\aicup_pv_baseline\.venv\Scripts\python.exe make_final.py

## 結果
- 圖數 1,392、物件 64,122 都相同；**64,122 個物件中 1 個不同**（test_003.jpg 第 3 個框：重做 solar_panel、原本 hotspot）。熱斑數 重做 1,063、原本 1,064。
- 差異來源：步驟 2（exp49）每次重新訓練灰階重建器（seed 0，但 GPU 運算不完全可重現），閘門在 v63f 差 6 個框，步驟 3 恢復「兩邊都同意」後剩 1 個，之後原樣傳到 v99。
- 要完全一致，需要保存當時訓練好的重建器權重或分數；目前沒有。報告裡照實寫「重訓有 ±1 個框的隨機差」。

## 固定輸入（尚未重做，報告要揭露）
v46.json、v59_lit_r45_refl.json、v64_noR2.json、v80_v70_plus_v79.json、v83_track_demote_clean.json、v84_track_fill_clean.json、v96_uniform143_on_v63h.json、隊友原檔 sub_v2_crack12_tmhot.json；
另外腳本內固定讀 `changes\*.json`（Public 證實熱斑清單）和 `outputs\exp20_color.npz` 等快取。

## 第二階段還缺
1. 從原始圖重做 v46、v59（我們的框和規則）與上面其他固定輸入。
2. 隊友原檔要用他的權重在乾淨環境重跑（權重還沒拿到）。
3. 整理成主辦方要的格式（預處理、訓練、推論的說明、環境、權重）和 Colab 版。
