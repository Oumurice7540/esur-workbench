"""Background-safe bridge to the same preparation engine as the CLI."""
from dataclasses import dataclass
from pathlib import Path

from surgery_risk.prepare_real_data import prepare_csv
from surgery_risk.private_audit import AuditError
from surgery_risk.private_source import file_digest

ERROR_MESSAGES = {
    "INVALID_SOURCE_OPTIONS": "請選擇支援的編碼與表頭列。",
    "HEADER_NOT_FOUND": "找不到表頭，請確認表頭列設定。",
    "DUPLICATE_HEADERS": "CSV 有重複欄名，請確認來源檔。",
    "REQUIRED_PREPARATION_FEATURES_MISSING": "缺少此資料集必要欄位，請確認 CSV 與表頭列。此版本使用固定急診資料欄位規格。",
    "PRIVATE_OUTPUT_ALREADY_EXISTS": "輸出資料夾已存在，請改用新的資料夾名稱。",
    "UNSAFE_PRIVATE_OUTPUT": "輸出位置不能包含原始 CSV，請選另一個新資料夾。",
    "PRIVATE_OUTPUT_IN_SYNC_DIRECTORY": "請改用非 OneDrive 的本機輸出資料夾。",
    "PRIVATE_OUTPUT_IN_PROJECT_WORKSPACE": "逐筆資料請輸出到專案工作區以外的本機資料夾。",
    "SOURCE_CHANGED_DURING_PREPARATION": "處理期間來源檔已變更，請重新試跑。",
    "SOURCE_CHANGED_SINCE_PREVIEW": "來源檔已在試跑後變更，請重新試跑。",
    "CSV_DECODE_ERROR": "檔案編碼不符，請調整編碼後重新試跑。",
    "CSV_PARSE_ERROR": "CSV 格式無法解析，請檢查引號或分隔格式。",
    "PREPARATION_IO_ERROR": "無法讀取來源或寫入目的位置，請確認檔案權限與路徑。",
    "INVALID_RANDOM_SEED": "分組亂數設定不正確。",
}
GENERIC_ERROR = "清洗未完成，請確認來源與輸出位置後重試。原始 CSV 不會被修改。"


@dataclass(frozen=True)
class CleaningRequest:
    source: str
    encoding: str
    header_record: int
    destination: str | None = None
    expected_digest: bytes | None = None


@dataclass(frozen=True)
class CleaningOutcome:
    report: dict | None = None
    source_digest: bytes | None = None
    error_code: str | None = None

    @property
    def message(self):
        return ERROR_MESSAGES.get(self.error_code, GENERIC_ERROR)


def run_cleaning(request: CleaningRequest) -> CleaningOutcome:
    try:
        if request.destination is not None and request.expected_digest is None:
            return CleaningOutcome(error_code="SOURCE_CHANGED_SINCE_PREVIEW")
        digest = request.expected_digest
        if digest is None:
            digest = file_digest(Path(request.source))
        report = prepare_csv(
            request.source, encoding=request.encoding, header_record=request.header_record,
            private_output_dir=request.destination, expected_source_digest=digest,
        )
        return CleaningOutcome(report=report, source_digest=digest)
    except AuditError as error:
        code = str(error)
        return CleaningOutcome(error_code=code if code in ERROR_MESSAGES else "PREPARATION_FAILED")
    except OSError:
        return CleaningOutcome(error_code="PREPARATION_IO_ERROR")
    except Exception:
        return CleaningOutcome(error_code="PREPARATION_FAILED")
