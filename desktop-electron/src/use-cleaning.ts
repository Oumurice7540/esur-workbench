import { useEffect, useState } from "react";
import type {
  CleaningEncoding,
  CleaningExportResult,
  CleaningHeaderRecord,
  CleaningReport,
  TrainingSource,
} from "../shared/api";

type Perform = <T>(message: string, task: () => Promise<T>) => Promise<T | undefined>;

export function useCleaning(
  active: boolean,
  perform: Perform,
  onError: (message: string) => void,
  onLoadDevelopment: (file: TrainingSource) => void,
) {
  const [sourceName, setSourceName] = useState("");
  const [destination, setDestination] = useState("");
  const [folderName, setFolderName] = useState("");
  const [encoding, setEncoding] = useState<CleaningEncoding>("utf-8-sig");
  const [headerRecord, setHeaderRecord] = useState<CleaningHeaderRecord>(2);
  const [previewValid, setPreviewValid] = useState(false);
  const [report, setReport] = useState<CleaningReport | null>(null);
  const [exported, setExported] = useState<CleaningExportResult | null>(null);
  const [statusMessage, setStatusMessage] = useState("選擇 CSV 後按「1. 試跑檢查」。資料清洗不需要載入模型。");

  useEffect(() => {
    if (!active || destination) return;
    void window.esur.cleaningDefault().then(defaults => {
      setDestination(defaults.destination);
      setFolderName(defaults.folderName);
    }).catch(err => onError(err instanceof Error ? err.message : "無法載入清洗預設路徑。"));
  }, [active, destination, onError]);

  function invalidatePreview(message = "設定已變更，請重新按「1. 試跑檢查」後再匯出。") {
    setPreviewValid(false);
    setReport(null);
    setStatusMessage(message);
  }

  const chooseSource = () => perform("正在選擇原始 CSV", async () => {
    const picked = await window.esur.cleaningChooseSource();
    if (!picked) return;
    setSourceName(picked.name);
    setDestination(picked.destination);
    setFolderName(picked.folderName);
    setPreviewValid(false);
    setReport(null);
    setExported(null);
    setStatusMessage("已選擇原始 CSV，請設定編碼與欄名列後按「1. 試跑檢查」。");
  });

  const chooseDestination = () => perform("正在選擇本機輸出位置", async () => {
    const picked = await window.esur.cleaningChooseDestination();
    if (!picked) return;
    setDestination(picked.destination);
    setFolderName(picked.folderName);
  });

  const preview = () => perform("正在試跑資料清洗檢查", async () => {
    setPreviewValid(false);
    setReport(null);
    const nextReport = await window.esur.cleaningPreview(encoding, headerRecord);
    setReport(nextReport);
    setPreviewValid(true);
    setStatusMessage("試跑完成。核對保留與隔離統計後，可按「2. 匯出清洗結果」。");
  });

  const exportFiles = () => perform("正在匯出清洗結果", async () => {
    const result = await window.esur.cleaningExport(encoding, headerRecord, folderName);
    setReport(result.report);
    setExported(result);
    setPreviewValid(false);
    setDestination(result.nextDestination);
    setFolderName(result.nextFolderName);
    setStatusMessage("匯出完成。可直接按「將清洗結果帶入開發資料」，或重新試跑後匯出到新的資料夾。");
  });

  const loadIntoDevelopment = () => perform("正在將清洗結果帶入開發資料", async () => {
    onLoadDevelopment(await window.esur.cleaningLoadIntoTraining());
  });

  return {
    sourceName,
    destination,
    folderName,
    encoding,
    headerRecord,
    previewValid,
    report,
    exported,
    statusMessage,
    setFolderName,
    changeEncoding: (next: CleaningEncoding) => { setEncoding(next); invalidatePreview(); },
    changeHeaderRecord: (next: CleaningHeaderRecord) => { setHeaderRecord(next); invalidatePreview(); },
    chooseSource,
    chooseDestination,
    preview,
    exportFiles,
    loadIntoDevelopment,
  };
}
