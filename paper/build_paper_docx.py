"""Build the IEEE conference manuscript from the Markdown source.

The Markdown subset is deliberately small: one ``#`` title, ``##`` first-level
and ``###`` second-level headings, pipe tables with a ``TABLE <roman>`` label
and an italic caption line above them, one image directive, and paragraphs with
``**bold**``, ``*italic*``, ``$math$``, ``_{sub}`` and ``^{sup}`` spans.

Usage:
    python paper/build_paper_docx.py
    python paper/build_paper_docx.py --anonymous
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "PAPER_IEEE_CAI.md"
OUTPUT = ROOT / "IEEE_CAI_2027.docx"
OUTPUT_ANONYMOUS = ROOT / "IEEE_CAI_2027_anonymous.docx"

AUTHORS = [
    {
        "name": "Aravind R",
        "department": "Department of Electronics and Telecommunication Engineering",
        "email": "aravindr.et25@rvce.edu.in",
    },
    {
        "name": "Rishab H R",
        "department": "Department of Electronics and Communication Engineering",
        "email": "rishabhr.ec25@rvce.edu.in",
    },
    {
        "name": "Ujwal S Nair",
        "department": "Department of Electronics and Communication Engineering",
        "email": "ujwalsnair.ec25@rvce.edu.in",
    },
]

BODY_FONT = "Times New Roman"
BODY_SIZE = Pt(10)
TABLE_SIZE = Pt(8)

INLINE = re.compile(
    r"(\$[^$]+\$|\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]+\}|\^\{[^}]+\})"
)


def set_run_font(run, size: Pt, *, bold=False, italic=False, subscript=False,
                 superscript=False, small_caps=False) -> None:
    run.font.name = BODY_FONT
    run.font.size = size
    run.font.bold = bold
    run.font.italic = italic
    run.font.subscript = subscript
    run.font.superscript = superscript
    run.font.small_caps = small_caps
    rpr = run._element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attr), BODY_FONT)


def add_inline(paragraph, text: str, size: Pt, *, bold=False, italic=False) -> None:
    """Emit runs for one paragraph, honouring the small inline subset."""
    for token in INLINE.split(text):
        if not token:
            continue
        if token.startswith("$") and token.endswith("$"):
            add_inline(paragraph, token[1:-1], size, bold=bold, italic=True)
        elif token.startswith("**") and token.endswith("**"):
            add_inline(paragraph, token[2:-2], size, bold=True, italic=italic)
        elif token.startswith("*") and token.endswith("*"):
            add_inline(paragraph, token[1:-1], size, bold=bold, italic=True)
        elif token.startswith("_{") and token.endswith("}"):
            run = paragraph.add_run(token[2:-1])
            set_run_font(run, size, bold=bold, italic=italic, subscript=True)
        elif token.startswith("^{") and token.endswith("}"):
            run = paragraph.add_run(token[2:-1])
            set_run_font(run, size, bold=bold, italic=italic, superscript=True)
        else:
            run = paragraph.add_run(token)
            set_run_font(run, size, bold=bold, italic=italic)


def body_paragraph(doc, text: str, *, indent: bool = True, size: Pt = BODY_SIZE,
                   align=WD_ALIGN_PARAGRAPH.JUSTIFY, space_before=0,
                   space_after=0, line=11.8) -> None:
    paragraph = doc.add_paragraph()
    fmt = paragraph.paragraph_format
    fmt.alignment = align
    fmt.first_line_indent = Inches(0.2) if indent else Inches(0)
    fmt.space_before = Pt(space_before)
    fmt.space_after = Pt(space_after)
    fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    fmt.line_spacing = Pt(line)
    add_inline(paragraph, text, size)


def heading(doc, text: str, level: int) -> None:
    paragraph = doc.add_paragraph()
    fmt = paragraph.paragraph_format
    fmt.keep_with_next = True
    fmt.first_line_indent = Inches(0)
    if level == 1:
        fmt.alignment = WD_ALIGN_PARAGRAPH.CENTER
        fmt.space_before = Pt(6)
        fmt.space_after = Pt(3)
        fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        fmt.line_spacing = Pt(12)
        run = paragraph.add_run(text.upper())
        set_run_font(run, BODY_SIZE, small_caps=True)
    else:
        fmt.alignment = WD_ALIGN_PARAGRAPH.LEFT
        fmt.space_before = Pt(5)
        fmt.space_after = Pt(1)
        fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        fmt.line_spacing = Pt(12)
        run = paragraph.add_run(text)
        set_run_font(run, BODY_SIZE, italic=True)


def border(element, edge: str, size: int) -> None:
    tag = f"w:{edge}"
    existing = element.find(qn(tag))
    if existing is not None:
        element.remove(existing)
    node = OxmlElement(tag)
    node.set(qn("w:val"), "single")
    node.set(qn("w:sz"), str(size))
    node.set(qn("w:space"), "0")
    node.set(qn("w:color"), "000000")
    element.append(node)


def style_table(table) -> None:
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    tbl_pr = table._tbl.tblPr
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "bottom"):
        border(borders, edge, 8)
    for edge in ("left", "right", "insideH", "insideV"):
        node = OxmlElement(f"w:{edge}")
        node.set(qn("w:val"), "none")
        node.set(qn("w:sz"), "0")
        node.set(qn("w:space"), "0")
        borders.append(node)
    tbl_pr.append(borders)

    cell_margins = OxmlElement("w:tblCellMar")
    for side, width in (("top", 0), ("bottom", 0), ("left", 60), ("right", 60)):
        node = OxmlElement(f"w:{side}")
        node.set(qn("w:w"), str(width))
        node.set(qn("w:type"), "dxa")
        cell_margins.append(node)
    tbl_pr.append(cell_margins)

    for cell in table.rows[0].cells:
        cell_pr = cell._tc.get_or_add_tcPr()
        borders_cell = OxmlElement("w:tcBorders")
        border(borders_cell, "bottom", 4)
        cell_pr.append(borders_cell)

    for index, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if index == 0:
            tr_pr.append(OxmlElement("w:tblHeader"))
        for cell in row.cells:
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            for paragraph in cell.paragraphs:
                fmt = paragraph.paragraph_format
                fmt.space_before = Pt(0)
                fmt.space_after = Pt(0)
                fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
                fmt.line_spacing = Pt(8.5)
                # Keep rows with the following row so a table cannot be split.
                if index < len(table.rows) - 1:
                    fmt.keep_with_next = True
                for run in paragraph.runs:
                    set_run_font(run, TABLE_SIZE)


def set_widths(table, rows: list[list[str]], usable_inches: float = 3.42) -> None:
    """Allocate column width from the longest cell so entries stay on one line."""
    columns = len(table.columns)
    longest = [
        max(len(row[c]) if c < len(row) else 0 for row in rows)
        for c in range(columns)
    ]
    raw = [max(0.28, 0.058 * length + 0.10) for length in longest]
    total = sum(raw)
    widths = [value * usable_inches / total for value in raw]

    tbl_pr = table._tbl.tblPr
    table_width = tbl_pr.find(qn("w:tblW"))
    if table_width is None:
        table_width = OxmlElement("w:tblW")
        tbl_pr.insert(0, table_width)
    table_width.set(qn("w:w"), str(int(round(usable_inches * 1440))))
    table_width.set(qn("w:type"), "dxa")
    for row in table.rows:
        for cell, width in zip(row.cells, widths):
            cell.width = Inches(width)


def add_table(doc, rows: list[list[str]]) -> None:
    width = max(len(row) for row in rows)
    table = doc.add_table(rows=len(rows), cols=width)
    for r, values in enumerate(rows):
        for c in range(width):
            text = values[c] if c < len(values) else ""
            paragraph = table.rows[r].cells[c].paragraphs[0]
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if c == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
            add_inline(paragraph, text, TABLE_SIZE, bold=(r == 0))
    style_table(table)
    set_widths(table, rows)


def add_columns(section, count: int, space_twips: int = 288) -> None:
    sect_pr = section._sectPr
    cols = sect_pr.find(qn("w:cols"))
    if cols is None:
        cols = OxmlElement("w:cols")
        sect_pr.append(cols)
    cols.set(qn("w:num"), str(count))
    cols.set(qn("w:space"), str(space_twips))
    cols.set(qn("w:equalWidth"), "1")


def setup_page(doc) -> None:
    section = doc.sections[0]
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(0.75)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(0.625)
    section.right_margin = Inches(0.625)
    section.header_distance = Inches(0.4)
    section.footer_distance = Inches(0.4)

    normal = doc.styles["Normal"]
    normal.font.name = BODY_FONT
    normal.font.size = BODY_SIZE
    rpr = normal.element.get_or_add_rPr()
    fonts = rpr.find(qn("w:rFonts"))
    if fonts is None:
        fonts = OxmlElement("w:rFonts")
        rpr.append(fonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        fonts.set(qn(attr), BODY_FONT)


def add_author_block(doc) -> None:
    """Place the authors in a borderless three-column IEEE-style block."""
    table = doc.add_table(rows=1, cols=len(AUTHORS))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    for cell, author in zip(table.rows[0].cells, AUTHORS):
        cell.width = Inches(2.3)
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.TOP
        lines = [
            (author["name"], Pt(11), False, Pt(12), 1),
            (author["department"], Pt(8.5), True, Pt(9.5), 0),
            ("RV College of Engineering", Pt(8.5), True, Pt(9.5), 0),
            ("Bengaluru, India", Pt(8.5), False, Pt(9.5), 0),
            (author["email"], Pt(8.5), False, Pt(9.5), 0),
        ]
        for index, (text, size, italic, line, after) in enumerate(lines):
            paragraph = cell.paragraphs[0] if index == 0 else cell.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            fmt = paragraph.paragraph_format
            fmt.space_before = Pt(0)
            fmt.space_after = Pt(after)
            fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            fmt.line_spacing = line
            run = paragraph.add_run(text)
            set_run_font(run, size, italic=italic)


def front_matter(doc, title: str, abstract: str, terms: str,
                  anonymous: bool = False) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(6)
    paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
    paragraph.paragraph_format.line_spacing = Pt(26)
    run = paragraph.add_run(title)
    set_run_font(run, Pt(24))

    if anonymous:
        author = doc.add_paragraph()
        author.alignment = WD_ALIGN_PARAGRAPH.CENTER
        author.paragraph_format.space_after = Pt(2)
        run = author.add_run("Anonymous Submission")
        set_run_font(run, Pt(11))

        note = doc.add_paragraph()
        note.alignment = WD_ALIGN_PARAGRAPH.CENTER
        note.paragraph_format.space_after = Pt(8)
        run = note.add_run("Author information withheld for double-blind review")
        set_run_font(run, Pt(9), italic=True)
    else:
        add_author_block(doc)

    for index, (label, text, italic_body) in enumerate((
        ("Abstract—", abstract, False),
        ("Index Terms—", terms, True),
    )):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        fmt = paragraph.paragraph_format
        fmt.first_line_indent = Inches(0)
        fmt.space_before = Pt(4 if index == 0 and not anonymous else 0)
        fmt.space_after = Pt(5)
        fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
        fmt.line_spacing = Pt(10.5)
        run = paragraph.add_run(label)
        set_run_font(run, Pt(9), bold=True)
        add_inline(paragraph, text, Pt(9), italic=italic_body)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--anonymous", action="store_true",
        help="build the double-blind version with author information withheld",
    )
    args = parser.parse_args()
    lines = SOURCE.read_text(encoding="utf-8").splitlines()
    title = lines[0].lstrip("# ").strip()

    doc = Document()
    setup_page(doc)

    abstract = terms = ""
    body_start = 0
    for index, line in enumerate(lines):
        if line.startswith("## Abstract"):
            abstract = " ".join(
                part.strip() for part in lines[index + 1:] if part.strip()
            ).split("## Index Terms")[0].strip()
        if line.startswith("## Index Terms"):
            terms = " ".join(
                part.strip() for part in lines[index + 1:] if part.strip()
            ).split("## I.")[0].strip()
            body_start = next(
                i for i in range(index, len(lines)) if lines[i].startswith("## I.")
            )
            break

    front_matter(doc, title, abstract, terms, anonymous=args.anonymous)

    body = doc.add_section(WD_SECTION.CONTINUOUS)
    body.top_margin = Inches(0.75)
    body.bottom_margin = Inches(1.0)
    body.left_margin = Inches(0.625)
    body.right_margin = Inches(0.625)
    add_columns(body, 2, 288)

    index = body_start
    first_after_heading = True
    while index < len(lines):
        line = lines[index].rstrip()
        if not line.strip():
            index += 1
            continue

        if line.startswith("## ") and not line.startswith("### "):
            text = line[3:].strip()
            heading(doc, text, 1)
            first_after_heading = True
            index += 1
            continue

        if line.startswith("### "):
            heading(doc, line[4:].strip(), 2)
            first_after_heading = True
            index += 1
            continue

        if line.startswith("TABLE "):
            label = line.strip()
            caption = lines[index + 1].strip()
            if caption.startswith("*") and caption.endswith("*"):
                caption = caption[1:-1]
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.keep_with_next = True
            paragraph.paragraph_format.space_before = Pt(6)
            paragraph.paragraph_format.space_after = Pt(1)
            paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            paragraph.paragraph_format.line_spacing = Pt(10)
            run = paragraph.add_run(label)
            set_run_font(run, TABLE_SIZE, small_caps=True)

            caption_par = doc.add_paragraph()
            caption_par.alignment = WD_ALIGN_PARAGRAPH.CENTER
            caption_par.paragraph_format.keep_with_next = True
            caption_par.paragraph_format.space_before = Pt(0)
            caption_par.paragraph_format.space_after = Pt(2)
            caption_par.paragraph_format.line_spacing_rule = (
                WD_LINE_SPACING.EXACTLY
            )
            caption_par.paragraph_format.line_spacing = Pt(10)
            run = caption_par.add_run(caption)
            set_run_font(run, TABLE_SIZE, italic=True)

            rows = []
            cursor = index + 2
            while cursor < len(lines) and lines[cursor].startswith("|"):
                cells = [cell.strip() for cell in lines[cursor].strip().strip("|").split("|")]
                rows.append(cells)
                cursor += 1
            add_table(doc, rows)
            spacer = doc.add_paragraph()
            spacer.paragraph_format.space_before = Pt(0)
            spacer.paragraph_format.space_after = Pt(0)
            spacer.paragraph_format.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            spacer.paragraph_format.line_spacing = Pt(2)
            index = cursor
            first_after_heading = False
            continue

        match = re.match(r"!\[[^\]]*\]\(([^)]+)\)", line.strip())
        if match:
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            paragraph.paragraph_format.space_before = Pt(6)
            paragraph.paragraph_format.space_after = Pt(2)
            paragraph.add_run().add_picture(
                str(SOURCE.parent / match.group(1)), width=Inches(3.15)
            )
            index += 1
            continue

        if line.startswith("**Fig."):
            body_paragraph(doc, line, indent=False, size=TABLE_SIZE, line=9.5,
                           space_after=6)
            first_after_heading = False
            index += 1
            continue

        if line.startswith("[") and re.match(r"\[\d+\]", line):
            paragraph = doc.add_paragraph()
            fmt = paragraph.paragraph_format
            fmt.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            fmt.left_indent = Inches(0.18)
            fmt.first_line_indent = Inches(-0.18)
            fmt.space_before = Pt(0)
            fmt.space_after = Pt(0.5)
            fmt.line_spacing_rule = WD_LINE_SPACING.EXACTLY
            fmt.line_spacing = Pt(8.5)
            add_inline(paragraph, line, TABLE_SIZE)
            first_after_heading = False
            index += 1
            continue

        body_paragraph(doc, line.strip(), indent=not first_after_heading)
        first_after_heading = False
        index += 1

    props = doc.core_properties
    props.author = "" if args.anonymous else "; ".join(a["name"] for a in AUTHORS)
    props.last_modified_by = ""
    props.title = title
    props.comments = ""

    output = OUTPUT_ANONYMOUS if args.anonymous else OUTPUT
    doc.save(output)
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
