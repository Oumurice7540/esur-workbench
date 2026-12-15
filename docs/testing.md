# 回歸測試指南

[返回開發入口](../AGENTS.md) · [完整驗收規格](ESUR_Workbench_SDD_通用型機器學習工作台.pdf)

在儲存庫根目錄執行。先依 [README](../README.md) 建立 Python 環境。選擇與修改路徑相關的測試，記錄通過、失敗、略過及未執行的項目。

## Electron

依 [Electron 測試指令](../desktop-electron/README.md) 先建置，再驗證全新設定檔、人工預測及 SHAP。修改共用後端時同時執行下方 GPUI 測試。

## GPUI Worker 與人工單筆

```powershell
.\.venv\Scripts\python.exe tests\smoke.py
.\.venv\Scripts\python.exe tests\smoke.py --demo
```

第一條檢查 ready、健康狀態、後端 info 與正常關閉。第二條另測三個人工案例。不要使用 Python 最佳化參數停用斷言。

| 案例 | 參考分數 | 門檻 | 分類 |
|---|---:|---:|---|
| 1 | 0.9526630907933296 | 0.55 | 正 |
| 2 | 0.9989934337154612 | 0.55 | 正 |
| 3 | 0.014748806950285576 | 0.55 | 負 |

分數絕對誤差須小於 1e-7，僅適用於此測試。若缺少公開參照，先檢查 resources/reference/icd10cm 及本機快取，不略過雜湊驗證。

## Rust 與跨程序驗證

```powershell
$env:ESUR_WORKBENCH_ROOT = (Get-Location).Path
$env:ESUR_WORKBENCH_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
cargo check --manifest-path desktop-gpui/Cargo.toml --workspace --tests --locked
cargo test --manifest-path desktop-gpui/Cargo.toml --locked -p esur-core -p esur-data -p esur-model -p esur-runtime -p esur-training
cargo test --manifest-path desktop-gpui/Cargo.toml --locked -p esur-runtime --test e2e_backend_contracts -- --ignored --exact e2e_codex_2001_batch_regression_and_csv_export
```

最後一條明確選取預設略過的批次案例，應確認實際執行 1 項。核對預覽 2,000 列及完整匯出 2,001 列。若修改列號對應，再用同一命令將測試名稱替換成 e2e_edit_row_predict_and_permuted_stable_row_id_batch_reconciles。

## 手動檢查

- 視窗變更需檢查一般與最大化模式、選單點擊和深淺色。cargo check 無法驗證視窗外觀。
- 模型切換時延遲第一個請求，再完成第二個。檢查畫面、解釋與匯出均屬目前版本。
- 檢查效能時記錄樣本數、裝置、冷暖狀態、單筆 p50/p95、完整吞吐量和記憶體峰值。
