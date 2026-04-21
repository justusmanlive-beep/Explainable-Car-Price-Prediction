import fitz
doc = fitz.open('MSC_26_PROPOSAL_FINAL.pdf')
text = ''
for page in doc:
    text += page.get_text()
with open('pdf_text.txt', 'w', encoding='utf-8') as f:
    f.write(text)
