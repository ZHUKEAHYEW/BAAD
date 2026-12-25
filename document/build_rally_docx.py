"""Build the BAAD rally-analysis design document from its Markdown source."""

from __future__ import annotations

import re
import shutil
import tempfile
import uuid
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from latex2mathml.converter import convert as latex_to_mathml
from mathml2omml import convert as mathml_to_omml
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.style import WD_STYLE_TYPE
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "羽毛球击球与回合检测方法设计.md"
OUTPUT = ROOT / "BAAD羽毛球击球与回合检测方法设计.docx"
LOGO = ROOT.parent / "webui" / "static" / "baad-icon.png"
EMBED_FONT = ROOT.parent / "simhei.ttf"

INK = RGBColor(20, 40, 34)
GREEN = RGBColor(20, 91, 65)
ACID = RGBColor(157, 205, 44)
MUTED = RGBColor(92, 111, 103)
PALE = "F1F7F3"
LINE = "C9D8D0"
FONT = "Arial Unicode MS"
CN_FONT = "Arial Unicode MS"


def set_fonts(run, size=None, bold=None, color=None, italic=None, name=FONT):
    run.font.name = name
    run._element.get_or_add_rPr().rFonts.set(qn("w:ascii"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:hAnsi"), name)
    run._element.get_or_add_rPr().rFonts.set(qn("w:eastAsia"), CN_FONT)
    if size is not None:
        run.font.size = Pt(size)
    if bold is not None:
        run.bold = bold
    if italic is not None:
        run.italic = italic
    if color is not None:
        run.font.color.rgb = color


def shade_paragraph(paragraph, fill):
    p_pr = paragraph._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    p_pr.append(shd)


def add_page_field(paragraph):
    paragraph.add_run("第 ")
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instruction = OxmlElement("w:instrText")
    instruction.set(qn("xml:space"), "preserve")
    instruction.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    for node in (begin, instruction, separate, text, end):
        paragraph._p.append(node)
    paragraph.add_run(" 页")


def configure_styles(doc):
    normal = doc.styles["Normal"]
    normal.font.name = FONT
    normal._element.rPr.rFonts.set(qn("w:ascii"), FONT)
    normal._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.line_spacing = 1.25

    tokens = {
        "Heading 1": (16, GREEN, 18, 10),
        "Heading 2": (13, GREEN, 14, 7),
        "Heading 3": (12, GREEN, 10, 5),
    }
    for name, (size, color, before, after) in tokens.items():
        style = doc.styles[name]
        style.font.name = FONT
        style._element.rPr.rFonts.set(qn("w:ascii"), FONT)
        style._element.rPr.rFonts.set(qn("w:hAnsi"), FONT)
        style._element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = color
        style.paragraph_format.space_before = Pt(before)
        style.paragraph_format.space_after = Pt(after)
        style.paragraph_format.keep_with_next = True

    for name in ("List Bullet", "List Number"):
        style = doc.styles[name]
        style.font.name = FONT
        style._element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
        style.font.size = Pt(11)
        style.paragraph_format.left_indent = Inches(0.375)
        style.paragraph_format.first_line_indent = Inches(-0.188)
        style.paragraph_format.space_after = Pt(4)
        style.paragraph_format.line_spacing = 1.25

    code = doc.styles.add_style("BAAD Code", WD_STYLE_TYPE.PARAGRAPH)
    code.font.name = "Menlo"
    code._element.rPr.rFonts.set(qn("w:ascii"), "Menlo")
    code._element.rPr.rFonts.set(qn("w:hAnsi"), "Menlo")
    code._element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
    code.font.size = Pt(9)
    code.font.color.rgb = INK
    code.paragraph_format.left_indent = Inches(0.18)
    code.paragraph_format.right_indent = Inches(0.18)
    code.paragraph_format.space_before = Pt(5)
    code.paragraph_format.space_after = Pt(7)
    code.paragraph_format.line_spacing = 1.15

    equation = doc.styles.add_style("BAAD Equation", WD_STYLE_TYPE.PARAGRAPH)
    equation.font.name = "Cambria Math"
    equation._element.rPr.rFonts.set(qn("w:ascii"), "Cambria Math")
    equation._element.rPr.rFonts.set(qn("w:hAnsi"), "Cambria Math")
    equation._element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)
    equation.font.size = Pt(10.5)
    equation.font.color.rgb = GREEN
    equation.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    equation.paragraph_format.space_before = Pt(5)
    equation.paragraph_format.space_after = Pt(7)


def configure_page(section):
    section.page_width = Inches(8.5)
    section.page_height = Inches(11)
    section.top_margin = Inches(1)
    section.bottom_margin = Inches(1)
    section.left_margin = Inches(1)
    section.right_margin = Inches(1)
    section.header_distance = Inches(0.492)
    section.footer_distance = Inches(0.492)


def configure_header_footer(section):
    header = section.header
    p = header.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(0)
    left = p.add_run("BAAD")
    set_fonts(left, 8.5, True, GREEN)
    right = p.add_run("  |  羽毛球击球与回合检测方法设计")
    set_fonts(right, 8.5, False, MUTED)

    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    p.paragraph_format.space_before = Pt(0)
    run = p.add_run("BAAD · METHOD DESIGN")
    set_fonts(run, 8.5, False, MUTED)


def new_decimal_num(doc):
    numbering = doc.part.numbering_part.element
    abstract_ids = [int(node.get(qn("w:abstractNumId"))) for node in numbering.findall(qn("w:abstractNum"))]
    num_ids = [int(node.get(qn("w:numId"))) for node in numbering.findall(qn("w:num"))]
    abstract_id = max(abstract_ids, default=0) + 1
    num_id = max(num_ids, default=0) + 1

    abstract = OxmlElement("w:abstractNum")
    abstract.set(qn("w:abstractNumId"), str(abstract_id))
    multi = OxmlElement("w:multiLevelType")
    multi.set(qn("w:val"), "singleLevel")
    abstract.append(multi)
    level = OxmlElement("w:lvl")
    level.set(qn("w:ilvl"), "0")
    start = OxmlElement("w:start")
    start.set(qn("w:val"), "1")
    level.append(start)
    num_fmt = OxmlElement("w:numFmt")
    num_fmt.set(qn("w:val"), "decimal")
    level.append(num_fmt)
    level_text = OxmlElement("w:lvlText")
    level_text.set(qn("w:val"), "%1.")
    level.append(level_text)
    justification = OxmlElement("w:lvlJc")
    justification.set(qn("w:val"), "left")
    level.append(justification)
    p_pr = OxmlElement("w:pPr")
    tabs = OxmlElement("w:tabs")
    tab = OxmlElement("w:tab")
    tab.set(qn("w:val"), "num")
    tab.set(qn("w:pos"), "540")
    tabs.append(tab)
    p_pr.append(tabs)
    indent = OxmlElement("w:ind")
    indent.set(qn("w:left"), "540")
    indent.set(qn("w:hanging"), "270")
    p_pr.append(indent)
    level.append(p_pr)
    abstract.append(level)
    numbering.append(abstract)

    num = OxmlElement("w:num")
    num.set(qn("w:numId"), str(num_id))
    abstract_ref = OxmlElement("w:abstractNumId")
    abstract_ref.set(qn("w:val"), str(abstract_id))
    num.append(abstract_ref)
    numbering.append(num)
    return num_id


def apply_decimal_num(paragraph, num_id):
    p_pr = paragraph._p.get_or_add_pPr()
    num_pr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    num = OxmlElement("w:numId")
    num.set(qn("w:val"), str(num_id))
    num_pr.append(ilvl)
    num_pr.append(num)
    p_pr.append(num_pr)


def add_cover(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(42)
    if LOGO.is_file():
        p.add_run().add_picture(str(LOGO), width=Inches(0.72))

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_after = Pt(12)
    run = p.add_run("BAAD · TECHNICAL METHOD")
    set_fonts(run, 10, True, ACID)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(8)
    run = p.add_run("羽毛球击球与回合\n检测方法设计")
    set_fonts(run, 29, True, GREEN)

    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(30)
    run = p.add_run("基于运动状态突变、轨迹动力学与人球空间关系的可解释方法")
    set_fonts(run, 14, False, MUTED)

    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Inches(0.18)
    p.paragraph_format.right_indent = Inches(0.35)
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(12)
    shade_paragraph(p, PALE)
    run = p.add_run(
        "核心观点  将击球建模为羽毛球连续飞行过程中一次无法由正常减速运动解释的状态突变，"
        "并通过速度、方向、冲量、飞行模型残差以及运动员击球区域进行联合验证。"
    )
    set_fonts(run, 11, False, INK)

    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(54)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run("Badminton Analysis and Detection")
    set_fonts(run, 11, True, GREEN)
    p = doc.add_paragraph()
    run = p.add_run("深度学习驱动的羽毛球全自动化分析系统 · 方法设计文档")
    set_fonts(run, 10, False, MUTED)
    doc.add_page_break()


def add_contents(doc, headings):
    p = doc.add_paragraph("文档结构", style="Heading 1")
    p.paragraph_format.space_before = Pt(0)
    num_id = new_decimal_num(doc)
    for heading in headings:
        p = doc.add_paragraph(style="List Number")
        apply_decimal_num(p, num_id)
        p.paragraph_format.keep_with_next = False
        run = p.add_run(re.sub(r"^\d+\.\s*", "", heading))
        set_fonts(run, 10.5, False, INK)
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    shade_paragraph(p, PALE)
    run = p.add_run("阅读提示  第 2～10 节描述算法原理，第 12～13 节给出工程实现路径，第 14 节说明评估方法。")
    set_fonts(run, 10, False, MUTED)
    doc.add_page_break()


def clean_inline(text):
    text = text.replace("**", "").replace("`", "")
    return clean_equation(text)


def clean_equation(text):
    def group(value, start):
        if start >= len(value) or value[start] != "{":
            return None, start
        depth = 0
        for index in range(start, len(value)):
            if value[index] == "{":
                depth += 1
            elif value[index] == "}":
                depth -= 1
                if depth == 0:
                    return value[start + 1:index], index + 1
        return None, start

    while r"\frac{" in text:
        start = text.find(r"\frac{")
        numerator, after_numerator = group(text, start + len(r"\frac"))
        denominator, after_denominator = group(text, after_numerator)
        if numerator is None or denominator is None:
            break
        replacement = f"({numerator})/({denominator})"
        text = text[:start] + replacement + text[after_denominator:]
    replacements = {
        r"\lVert": "‖", r"\rVert": "‖", r"\Delta": "Δ", r"\theta": "θ",
        r"\epsilon": "ε", r"\cdot": "·", r"\max": "max", r"\hat{p}": "p̂",
        r"\ldots": "…", r"\geq": "≥", r"\leq": "≤", r"\left": "", r"\right": "",
        r"\arccos": "arccos", r"\(": "", r"\)": "",
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = text.replace("_{", "_").replace("^{", "^").replace("}", "").replace("{", "")
    text = text.replace("\\", "")
    return text.strip()


def append_word_equation(paragraph, latex):
    """Append a LaTeX expression as an editable native Word equation (OMML)."""
    mathml = latex_to_mathml(latex.strip())
    omml = mathml_to_omml(mathml)
    wrapper = (
        '<root xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math">'
        f"{omml}</root>"
    )
    paragraph._p.append(parse_xml(wrapper)[0])


def add_mixed_runs(paragraph, text):
    """Add ordinary Markdown text while preserving inline math as Word equations."""
    text = text.replace("**", "").replace("`", "")
    cursor = 0
    for match in re.finditer(r"\\\((.+?)\\\)", text):
        if match.start() > cursor:
            paragraph.add_run(text[cursor:match.start()])
        append_word_equation(paragraph, match.group(1))
        cursor = match.end()
    if cursor < len(text):
        paragraph.add_run(text[cursor:])


def add_body(doc, lines):
    in_code = False
    in_equation = False
    code_lines = []
    equation_lines = []
    decimal_num_id = None
    previous_was_decimal = False
    for raw in lines:
        line = raw.rstrip()
        is_decimal_line = bool(re.match(r"^\d+\.\s+", line))
        if not is_decimal_line:
            previous_was_decimal = False
        if line.startswith("```"):
            if in_code:
                p = doc.add_paragraph(style="BAAD Code")
                shade_paragraph(p, "EEF4F0")
                p.add_run("\n".join(code_lines))
                code_lines = []
            in_code = not in_code
            continue
        if in_code:
            code_lines.append(line)
            continue
        if line.strip() == r"\[":
            in_equation = True
            equation_lines = []
            continue
        if line.strip() == r"\]":
            p = doc.add_paragraph(style="BAAD Equation")
            append_word_equation(p, " ".join(equation_lines))
            in_equation = False
            continue
        if in_equation:
            equation_lines.append(line.strip())
            continue
        if not line.strip():
            continue
        if line.startswith("## "):
            doc.add_paragraph(clean_inline(line[3:]), style="Heading 1")
            continue
        if line.startswith("### "):
            doc.add_paragraph(clean_inline(line[4:]), style="Heading 2")
            continue
        if line.startswith("> "):
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.18)
            p.paragraph_format.right_indent = Inches(0.18)
            p.paragraph_format.space_before = Pt(5)
            p.paragraph_format.space_after = Pt(8)
            shade_paragraph(p, PALE)
            add_mixed_runs(p, line[2:])
            for run in p.runs:
                set_fonts(run, 10.5, True, GREEN)
            continue
        if re.match(r"^-\s+", line):
            p = doc.add_paragraph(style="List Bullet")
            add_mixed_runs(p, re.sub(r"^-\s+", "", line))
            continue
        if is_decimal_line:
            if not previous_was_decimal:
                decimal_num_id = new_decimal_num(doc)
            p = doc.add_paragraph(style="List Number")
            apply_decimal_num(p, decimal_num_id)
            add_mixed_runs(p, re.sub(r"^\d+\.\s+", "", line))
            previous_was_decimal = True
            continue
        p = doc.add_paragraph()
        p.paragraph_format.widow_control = True
        add_mixed_runs(p, line)


def embed_font(docx_path, font_path, font_name="SimHei"):
    """Embed a TrueType font using the OOXML obfuscated-font convention."""
    if not font_path.is_file():
        return
    w_ns = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    r_ns = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    rel_ns = "http://schemas.openxmlformats.org/package/2006/relationships"
    ct_ns = "http://schemas.openxmlformats.org/package/2006/content-types"
    ET.register_namespace("w", w_ns)
    ET.register_namespace("r", r_ns)
    ET.register_namespace("", rel_ns)

    font_key = uuid.uuid4()
    key = font_key.bytes_le
    font_data = bytearray(font_path.read_bytes())
    for index in range(min(32, len(font_data))):
        font_data[index] ^= key[index % 16]

    with tempfile.TemporaryDirectory(prefix="baad_docx_") as temp_dir:
        unpacked = Path(temp_dir) / "docx"
        with zipfile.ZipFile(docx_path) as archive:
            archive.extractall(unpacked)

        fonts_dir = unpacked / "word" / "fonts"
        fonts_dir.mkdir(parents=True, exist_ok=True)
        (fonts_dir / "simhei.odttf").write_bytes(font_data)

        font_table_path = unpacked / "word" / "fontTable.xml"
        font_table = ET.parse(font_table_path)
        font_root = font_table.getroot()
        font_node = next(
            (node for node in font_root.findall(f"{{{w_ns}}}font") if node.get(f"{{{w_ns}}}name") == font_name),
            None,
        )
        if font_node is None:
            font_node = ET.SubElement(font_root, f"{{{w_ns}}}font", {f"{{{w_ns}}}name": font_name})

        rels_path = unpacked / "word" / "_rels" / "fontTable.xml.rels"
        if rels_path.is_file():
            rels = ET.parse(rels_path)
            rel_root = rels.getroot()
        else:
            rel_root = ET.Element(f"{{{rel_ns}}}Relationships")
            rels = ET.ElementTree(rel_root)
        used_ids = {node.get("Id", "") for node in rel_root}
        rel_index = 1
        while f"rId{rel_index}" in used_ids:
            rel_index += 1
        rel_id = f"rId{rel_index}"
        ET.SubElement(
            rel_root,
            f"{{{rel_ns}}}Relationship",
            {
                "Id": rel_id,
                "Type": "http://schemas.openxmlformats.org/officeDocument/2006/relationships/font",
                "Target": "fonts/simhei.odttf",
            },
        )
        embed = ET.SubElement(font_node, f"{{{w_ns}}}embedRegular")
        embed.set(f"{{{r_ns}}}id", rel_id)
        embed.set(f"{{{w_ns}}}fontKey", "{" + str(font_key).upper() + "}")
        embed.set(f"{{{w_ns}}}subsetted", "false")
        font_table.write(font_table_path, encoding="UTF-8", xml_declaration=True)
        rels_path.parent.mkdir(parents=True, exist_ok=True)
        rels.write(rels_path, encoding="UTF-8", xml_declaration=True)

        content_types_path = unpacked / "[Content_Types].xml"
        content_types = ET.parse(content_types_path)
        content_root = content_types.getroot()
        if not any(node.get("Extension") == "odttf" for node in content_root):
            ET.SubElement(
                content_root,
                f"{{{ct_ns}}}Default",
                {
                    "Extension": "odttf",
                    "ContentType": "application/vnd.openxmlformats-officedocument.obfuscatedFont",
                },
            )
        content_types.write(content_types_path, encoding="UTF-8", xml_declaration=True)

        rebuilt = Path(temp_dir) / "rebuilt.docx"
        with zipfile.ZipFile(rebuilt, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in unpacked.rglob("*"):
                if path.is_file():
                    archive.write(path, path.relative_to(unpacked).as_posix())
        shutil.copyfile(rebuilt, docx_path)


def build():
    source_lines = SOURCE.read_text(encoding="utf-8").splitlines()
    headings = [line[3:] for line in source_lines if line.startswith("## ")]
    body_start = next(index for index, line in enumerate(source_lines) if line.startswith("## "))

    doc = Document()
    configure_styles(doc)
    for section in doc.sections:
        configure_page(section)
        configure_header_footer(section)
    doc.core_properties.title = "BAAD 羽毛球击球与回合检测方法设计"
    doc.core_properties.subject = "羽毛球击球检测、轨迹分析与回合划分方法"
    doc.core_properties.author = "BAAD Project"
    doc.core_properties.keywords = "BAAD, badminton, shuttlecock, rally detection, trajectory analysis"

    add_cover(doc)
    add_contents(doc, headings)
    add_body(doc, source_lines[body_start:])
    doc.save(OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    build()
