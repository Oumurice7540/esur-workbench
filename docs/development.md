# 開發環境與多人協作

[返回開發入口](../AGENTS.md) · [安裝指令](../README.md) · [測試指南](testing.md)

## 先確認授權

私人庫網址只用來定位專案。線上 Agent 需要有權讀取此庫的 GitHub 連接器，或使用已授權的本機工作副本。若顯示 404，確認登入帳號、協作者邀請及 GitHub App 的儲存庫範圍。不要將權杖放進網址或提示詞。

本機可用下列唯讀指令確認 Git 能否看見 main。連接器的權限與本機 Git 分開判斷。

```powershell
git ls-remote https://github.com/Oumurice7540/esur-workbench.git refs/heads/main
```

## 分支與隔離

先依 README 安裝開發環境。以下指令適用於已授權開發且工作目錄乾淨的情況。每個 Agent 使用獨立 clone 或工作目錄。將分支名稱換成本次任務名稱。

```powershell
git status -sb
git fetch origin
git switch -c codex/batch-row-check origin/main
$env:ESUR_WORKBENCH_ROOT = (Get-Location).Path
$env:ESUR_WORKBENCH_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:ESUR_GPUI_WORKSPACE = Join-Path $env:TEMP ("esur-" + [guid]::NewGuid())
.\Start-ESUR-GPUI.cmd
```

每次開新終端機需重新設定變數。若只需閱讀程式，不必建置或啟動。使用新工作區仍可能讀取共用的公開參照檔，完整初次啟動驗證另用隔離的 LOCALAPPDATA。

## 提交前

以 git diff 檢查本次修改，明確指定要加入的檔名，再執行 git diff --cached --stat。請勿提交本機匯出檔或測試工作區。取得推送授權後，將工作分支送交審查，附上測試指令與差異。不要替其他成員重寫提交歷史。
