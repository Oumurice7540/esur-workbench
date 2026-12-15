export const previewExtensions = ["xlsx", "csv", "pdf", "txt", "docx", "doc"];

export function localFileInput(message: string): string | null {
  const target = message.trim().replace(/^(?:請\s*)?(?:開啟|打開|匯入|預覽)\s*[:：]?\s*/, "");
  const quoted = target.match(/^(?:"([^"\r\n]+)"|'([^'\r\n]+)'|「([^」\r\n]+)」)$/);
  const path = quoted ? (quoted[1] ?? quoted[2] ?? quoted[3]) : target;
  if (!/^(?:[a-z]:[\\/]|file:\/{3})/i.test(path) || /[\r\n"<>|]/.test(path)) return null;
  return path;
}
