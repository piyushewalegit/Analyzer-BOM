import sys, json, os, pymupdf as fitz

pdf, page_no = sys.argv[1], int(sys.argv[2])
out_dir = sys.argv[3] if len(sys.argv) > 3 else "output"
stem = os.path.basename(pdf)[:-4]

doc = fitz.open(pdf)
png = f"page_{stem}_{page_no}.png"
doc[page_no - 1].get_pixmap(dpi=130).save(png)

data = json.load(open(os.path.join(out_dir, stem + ".json"), encoding="utf-8"))
page = data["pages"][page_no - 1]

print("image saved:", png)
if not page["boms"]:
    print("No BOM extracted on this page")
for b in page["boms"]:
    print("assembly:", b.get("assembly"))
    for r in b["rows"]:
        print(r["item"], "|", r["part_number"], "|", r["description"], "|",
              r["material"], "|", r["quantity"], "|", r["extra"])