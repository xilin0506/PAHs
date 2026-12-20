import pdfplumber
pdf_path = r"D:\doc\PAHs\全球PAHs排放与甲状腺癌机器学习研究_大框架.pdf"
out_path = r"D:\doc\PAHs\scripts\_pdf_text.txt"
with pdfplumber.open(pdf_path) as pdf:
    parts = []
    for i, page in enumerate(pdf.pages, 1):
        t = page.extract_text() or ""
        parts.append(f"\n===== PAGE {i} =====\n{t}")
    text = "\n".join(parts)
open(out_path, "w", encoding="utf-8").write(text)
print("chars:", len(text), "pages:", len(pdf.pages))
