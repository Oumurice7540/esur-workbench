import { BrowserWindow, dialog } from "electron";
import { randomUUID } from "node:crypto";
import { mkdir, rename, unlink, writeFile } from "node:fs/promises";
import path from "node:path";

const printStyles = `
  @page { size: A4; margin: 17mm; }
  html { color-scheme: light; }
  body { margin: 0; color: #192129; font: 11pt/1.6 "Microsoft JhengHei", "Segoe UI", sans-serif; overflow-wrap: anywhere; }
  h1, h2, h3, h4, h5, h6 { line-height: 1.35; break-after: avoid; }
  p, ul, ol, blockquote, pre, table { margin: .65em 0; }
  thead { display: table-header-group; }
  table { width: 100%; table-layout: fixed; border-collapse: collapse; font-size: 10pt; }
  th, td { border: 1px solid #bec9d2; padding: 4pt 6pt; text-align: start; vertical-align: top; }
  th { background: #edf2f7; }
  tr { break-inside: avoid; }
  code, pre { font-family: Consolas, "Microsoft JhengHei", monospace; }
  pre { padding: 7pt; background: #f3f5f7; white-space: pre-wrap; }
  blockquote { border-inline-start: 2px solid #899aab; padding-inline-start: 8pt; }
`;

export async function renderHtmlToPdfFile(html: string, filePath: string): Promise<void> {
  await mkdir(path.dirname(filePath), { recursive: true });
  const page = new BrowserWindow({
    show: false,
    webPreferences: { sandbox: true, contextIsolation: true, javascript: false, nodeIntegration: false },
  });
  page.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  page.webContents.on("will-navigate", event => event.preventDefault());
  const temporary = path.join(path.dirname(filePath), `.esur-${randomUUID()}.tmp`);
  try {
    const secured = html.includes("Content-Security-Policy")
      ? html
      : html.replace(
        /<head>/i,
        `<head><meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">`,
      );
    await page.loadURL(`data:text/html;charset=utf-8;base64,${Buffer.from(secured, "utf8").toString("base64")}`);
    const pdf = await page.webContents.printToPDF({ preferCSSPageSize: true, printBackground: true, pageSize: "A4" });
    await writeFile(temporary, pdf, { flag: "wx" });
    await rename(temporary, filePath);
  } finally {
    page.destroy();
    await unlink(temporary).catch(() => undefined);
  }
}

export async function exportReplyPdf(parent: BrowserWindow, markup: string, folder: string): Promise<string | null> {
  const { canceled, filePath } = await dialog.showSaveDialog(parent, {
    title: "匯出助理回覆", defaultPath: path.join(folder, "ESUR-助理回覆.pdf"),
    filters: [{ name: "PDF", extensions: ["pdf"] }],
  });
  if (canceled || !filePath) return null;
  if (path.extname(filePath).toLowerCase() !== ".pdf") throw new Error("請以 .pdf 副檔名儲存。");
  const html = `<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
    <title>ESUR 助理回覆</title><style>${printStyles}</style></head><body>${markup}</body></html>`;
  try {
    await renderHtmlToPdfFile(html, filePath);
    return path.basename(filePath);
  } catch {
    throw new Error("PDF 匯出失敗，請確認儲存位置可寫入，且同名檔案未被占用。");
  }
}
