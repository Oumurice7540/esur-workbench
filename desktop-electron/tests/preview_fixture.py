"""Create small, non-patient documents for the Electron file preview test."""

from pathlib import Path
import shutil
import subprocess
import sys
from zipfile import ZipFile

from openpyxl import Workbook
from PIL import Image, ImageDraw


def main(root):
    (root / "人工 文字.txt").write_text("人工測試文字\n第二行保持純文字", encoding="utf-16")
    images = [Image.new("RGB", (420, 594), "white") for _ in range(2)]
    for index, image in enumerate(images, 1):
        ImageDraw.Draw(image).text((35, 45), f"Artificial PDF - page {index}", fill="black")
    images[0].save(root / "artificial.png")
    images[0].save(root / "artificial.pdf", save_all=True, append_images=images[1:])

    book = Workbook()
    book.active.title = "原始工作表"
    book.active.append(["code", "amount"])
    for index in range(1, 86):
        book.active.append([f"人工資料-{index}", index])
    book.create_sheet("第二工作表").append(["second", "value"])
    book.worksheets[1].append(["跨表測試", 0])
    book.save(root / "preview.xlsx")
    book.close()
    (root / "plain.csv").write_text('code,value\n001,"hello, world"\n', encoding="utf-8")

    with ZipFile(root / "artificial.docx", "w") as document:
        document.writestr("[Content_Types].xml", """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
</Types>""")
        document.writestr("_rels/.rels", """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>""")
        document.writestr("word/document.xml", """<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">
<w:body><w:p><w:r><w:t>Artificial Word preview</w:t></w:r></w:p><w:sectPr/></w:body></w:document>""")
    if office := shutil.which("soffice"):
        subprocess.run([office, f"-env:UserInstallation={(root / 'office').as_uri()}", "--headless",
                        "--convert-to", "doc:MS Word 97", "--outdir", str(root), str(root / "artificial.docx")],
                       check=True, timeout=35, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
