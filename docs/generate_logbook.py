"""Generator Laporan Logbook Progress Proyek UAS PSD (100% Monokrom DOCX & PDF).

Menghasilkan:
- docs/Laporan_Logbook_Progress_PSD_ANC.docx
- docs/Laporan_Logbook_Progress_PSD_ANC.pdf (via Microsoft Word COM)

Seluruh angka progres 4 Desember 2026 diisi dari hasil eksekusi aktual
pipeline data, modul DSP, notebook verifikasi, dan pytest.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Mm, Pt, RGBColor
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = PROJECT_ROOT / "docs"
ASSETS_DIR = DOCS_DIR / "assets"
OUT_DOCX = DOCS_DIR / "Laporan_Logbook_Progress_PSD_ANC.docx"
OUT_PDF = DOCS_DIR / "Laporan_Logbook_Progress_PSD_ANC.pdf"

GDRIVE_RAW_URL = (
    "https://drive.google.com/drive/folders/1SNF4-sMIj_Z1V7TTQYXt8c88asdmuIj1?usp=sharing"
)
GITHUB_REPO_URL = (
    "https://github.com/ZeroCraft12/"
    "Pemrosesan-Sinyal-Digital_Pemodelan-Studi-Komparasi-Sistem-Active-Noise-Cancellation-ANC-.git"
)

BLACK = RGBColor(0, 0, 0)
FONT_NAME = "Times New Roman"
USABLE_WIDTH_MM = 159.2  # A4 (210 mm) - 2 * 25.4 mm margins

# Data faktual terverifikasi (diisi dari output aktual pipeline data & verifikasi)
VERIFIED_FACTS: dict[str, object] = {
    "python_version": "3.12.13",
    "package_count": 104,
    "git_branch": "main",
    "data_raw_mb": 830.701,
    "data_raw_files": 599,
    "curated_total_mb": 4.737,
    "curated_total_files": 23,
    "curated_noise_count": 14,
    "curated_speech_count": 4,
    "curated_rir_count": 4,
    "extended_curated_count": 18,
    "scenarios_core_count": 6,
    "scenarios_core_mb": 10.813,
    "scenarios_extended_count": 8,
    "scenarios_extended_mb": 14.701,
    "audio_preview_count": 14,
    "audio_preview_mb": 4.273,
    "rir_summary": (
        "Car 0,0628 s; Bedroom 0,1585 s; Hallway_MITCampus 1,8887 s; "
        "Hallway_ElementarySchool 2,1695 s"
    ),
    "librispeech_f0_summary": (
        "F0 pria spk6930 153,32 Hz & spk1320 119,60 Hz; "
        "F0 wanita spk260 175,88 Hz & spk2094 201,20 Hz"
    ),
    "s3_snr_db": "0,0000",
    "sqnr_summary": (
        "16 ke 4 bit (sinus 997 Hz: 97,259 menjadi 25,514 dB; "
        "S5_adc_stress_base: 82,396 menjadi 10,164 dB)"
    ),
    "aliasing_suppression_db": "59,71",
    "s5_aliasing_ratio": "-15,12 dB (tanpa AA) menjadi -262,22 dB (dengan AA)",
    "phase_shift_summary": (
        "0° hingga 120° pada S4 h_s (0°: mean 0,000°, Re=+1,0974; "
        "80°: mean 79,406°, Re=+0,1998; 90°: mean 89,666°, Re=+0,0035; "
        "105°: mean 105,094°, Re=-0,2889; 120°: mean 120,387°, Re=-0,5583)"
    ),
    "convolve_diff": "1,388e-16",
    "delay_slope": "-0,045000 deg/Hz untuk inject_delay(2)",
    "pytest_summary": "18 passed in 4.06s (9/9 test_contracts.py, 9/9 test_anggota1.py, 0 failed, 0 skipped)",
    "notebook_status": "10 sel dieksekusi via nbclient dengan 0 error dan 3 gambar ter-render",
}


def set_run_black_tnr(
    run,
    size_pt: float,
    bold: bool = False,
    italic: bool = False,
) -> None:
    """Atur font Times New Roman dan warna hitam murni #000000 pada satu run."""
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = BLACK
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("w:ascii", "w:hAnsi", "w:cs", "w:eastAsia"):
        rFonts.set(qn(attr), FONT_NAME)


def configure_base_styles(doc: Document) -> None:
    """Konfigurasi seluruh style dokumen agar 100% hitam Times New Roman."""
    normal = doc.styles["Normal"]
    normal.font.name = FONT_NAME
    normal.font.size = Pt(11)
    normal.font.color.rgb = BLACK
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(4.5)

    for style in doc.styles:
        if hasattr(style, "font") and style.font is not None:
            style.font.name = FONT_NAME
            if style.font.color is not None:
                style.font.color.rgb = BLACK


def setup_a4_margins_and_footer(doc: Document) -> None:
    """Set kertas A4 (210x297 mm), margin 25.4 mm semua sisi, dan footer halaman."""
    sec = doc.sections[0]
    sec.page_width = Mm(210.0)
    sec.page_height = Mm(297.0)
    sec.top_margin = Mm(25.4)
    sec.bottom_margin = Mm(25.4)
    sec.left_margin = Mm(25.4)
    sec.right_margin = Mm(25.4)
    sec.header_distance = Mm(12.7)
    sec.footer_distance = Mm(12.7)

    footer = sec.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    fp.paragraph_format.space_before = Pt(0)
    fp.paragraph_format.space_after = Pt(0)

    def _append_text(txt: str) -> None:
        r = fp.add_run(txt)
        set_run_black_tnr(r, 9.5)

    def _append_field(field_name: str) -> None:
        r_begin = fp.add_run()
        set_run_black_tnr(r_begin, 9.5)
        r_begin._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="begin"/>'))

        r_instr = fp.add_run()
        set_run_black_tnr(r_instr, 9.5)
        instr = parse_xml(
            f'<w:instrText {nsdecls("w")} xml:space="preserve"> {field_name} </w:instrText>'
        )
        r_instr._r.append(instr)

        r_sep = fp.add_run()
        set_run_black_tnr(r_sep, 9.5)
        r_sep._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="separate"/>'))

        r_val = fp.add_run("1")
        set_run_black_tnr(r_val, 9.5)

        r_end = fp.add_run()
        set_run_black_tnr(r_end, 9.5)
        r_end._r.append(parse_xml(f'<w:fldChar {nsdecls("w")} w:fldCharType="end"/>'))

    _append_text("Halaman ")
    _append_field("PAGE")
    _append_text(" dari ")
    _append_field("NUMPAGES")


def add_body_para(
    doc: Document,
    text: str = "",
    bold: bool = False,
    italic: bool = False,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_before: float = 0.0,
    space_after: float = 4.5,
    keep_with_next: bool = False,
):
    """Tambahkan paragraf isi dengan Times New Roman 11 pt hitam murni."""
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = keep_with_next
    if text:
        r = p.add_run(text)
        set_run_black_tnr(r, 11.0, bold=bold, italic=italic)
    return p


def add_mixed_runs_para(
    doc: Document,
    segments: list[tuple[str, bool, bool]],
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.JUSTIFY,
    space_before: float = 0.0,
    space_after: float = 4.5,
    keep_with_next: bool = False,
    size_pt: float = 11.0,
    left_indent_cm: float = 0.0,
):
    """Tambahkan paragraf dengan campuran run (teks, bold, italic)."""
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.keep_with_next = keep_with_next
    if left_indent_cm > 0:
        p.paragraph_format.left_indent = Cm(left_indent_cm)
    for txt, is_bold, is_italic in segments:
        r = p.add_run(txt)
        set_run_black_tnr(r, size_pt, bold=is_bold, italic=is_italic)
    return p


def add_bullet_para(doc: Document, lead_bold: str, rest_text: str) -> None:
    """Tambahkan item poin formal tanpa simbol berwarna dan tanpa spasi ganda."""
    add_mixed_runs_para(
        doc,
        [("-  ", True, False), (lead_bold, True, False), (rest_text, False, False)],
        align=WD_ALIGN_PARAGRAPH.JUSTIFY,
        space_before=0.0,
        space_after=3.5,
        left_indent_cm=0.5,
    )


def add_bab_heading(doc: Document, title: str, page_break_before: bool = False) -> None:
    """Tambahkan judul Bab (12 pt bold hitam, keep_with_next=True)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(11)
    p.paragraph_format.space_after = Pt(4.5)
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.page_break_before = page_break_before
    r = p.add_run(title)
    set_run_black_tnr(r, 12.0, bold=True)


def add_sub_heading(doc: Document, title: str) -> None:
    """Tambahkan sub-judul (11 pt bold hitam, keep_with_next=True)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3.5)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(title)
    set_run_black_tnr(r, 11.0, bold=True)


def add_table_caption(doc: Document, caption: str) -> None:
    """Tambahkan keterangan tabel di atas tabel (keep_with_next=True)."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(caption)
    set_run_black_tnr(r, 10.0, bold=True)


def _set_cell_margins(
    cell,
    top_dxa: int = 70,
    bottom_dxa: int = 70,
    left_dxa: int = 100,
    right_dxa: int = 100,
) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = parse_xml(
        f'<w:tcMar {nsdecls("w")}>'
        f'<w:top w:w="{top_dxa}" w:type="dxa"/>'
        f'<w:left w:w="{left_dxa}" w:type="dxa"/>'
        f'<w:bottom w:w="{bottom_dxa}" w:type="dxa"/>'
        f'<w:right w:w="{right_dxa}" w:type="dxa"/>'
        f"</w:tcMar>"
    )
    tcPr.append(tcMar)


def _set_cell_borders(cell, bottom_sz: int = 4) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="{bottom_sz}" w:space="0" w:color="000000"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f"</w:tcBorders>"
    )
    tcPr.append(tcBorders)


def _apply_table_borders_xml(table) -> None:
    tblPr = table._tbl.tblPr
    tblBorders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="000000"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(tblBorders)


def _format_cell_text(
    cell,
    content: str | list[tuple[str, bool, bool]],
    bold: bool = False,
    align: WD_ALIGN_PARAGRAPH = WD_ALIGN_PARAGRAPH.LEFT,
    size_pt: float = 9.5,
) -> None:
    cell.vertical_alignment = WD_ALIGN_VERTICAL.TOP
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.line_spacing = 1.12
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(1.5)

    if isinstance(content, str):
        lines = content.split("\n")
        for idx, line in enumerate(lines):
            tp = p if idx == 0 else cell.add_paragraph()
            tp.alignment = align
            tp.paragraph_format.line_spacing = 1.12
            tp.paragraph_format.space_before = Pt(0)
            tp.paragraph_format.space_after = Pt(1.5 if idx < len(lines) - 1 else 0)
            r = tp.add_run(line)
            set_run_black_tnr(r, size_pt, bold=bold)
    else:
        for txt, r_bold, r_italic in content:
            r = p.add_run(txt)
            set_run_black_tnr(r, size_pt, bold=(bold or r_bold), italic=r_italic)


def add_monochrome_table(
    doc: Document,
    headers: list[str],
    rows: list[list[str | list[tuple[str, bool, bool]]]],
    col_widths_mm: list[float],
    col_aligns: list[WD_ALIGN_PARAGRAPH] | None = None,
    size_pt: float = 9.5,
) -> None:
    """Bangun tabel monokrom ketat dengan tblHeader, cantSplit, dan border hitam tipis."""
    assert abs(sum(col_widths_mm) - USABLE_WIDTH_MM) < 0.5, (
        f"Total lebar kolom {sum(col_widths_mm)} mm harus mendekati {USABLE_WIDTH_MM} mm"
    )
    n_cols = len(headers)
    table = doc.add_table(rows=1 + len(rows), cols=n_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _apply_table_borders_xml(table)

    hdr_row = table.rows[0]
    hdr_trPr = hdr_row._tr.get_or_add_trPr()
    hdr_trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    hdr_trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))

    for c_idx, h_text in enumerate(headers):
        cell = hdr_row.cells[c_idx]
        cell.width = Mm(col_widths_mm[c_idx])
        _set_cell_margins(cell, top_dxa=80, bottom_dxa=80, left_dxa=100, right_dxa=100)
        _set_cell_borders(cell, bottom_sz=12)
        h_align = WD_ALIGN_PARAGRAPH.LEFT
        if col_aligns and col_aligns[c_idx] == WD_ALIGN_PARAGRAPH.CENTER:
            h_align = WD_ALIGN_PARAGRAPH.CENTER
        _format_cell_text(cell, h_text, bold=True, align=h_align, size_pt=size_pt)
        if rows:
            for hp in cell.paragraphs:
                hp.paragraph_format.keep_with_next = True

    for r_idx, row_data in enumerate(rows):
        row = table.rows[r_idx + 1]
        trPr = row._tr.get_or_add_trPr()
        trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
        for c_idx, val in enumerate(row_data):
            cell = row.cells[c_idx]
            cell.width = Mm(col_widths_mm[c_idx])
            _set_cell_margins(cell, top_dxa=65, bottom_dxa=65, left_dxa=100, right_dxa=100)
            _set_cell_borders(cell, bottom_sz=4)
            c_align = col_aligns[c_idx] if col_aligns else WD_ALIGN_PARAGRAPH.LEFT
            _format_cell_text(cell, val, bold=False, align=c_align, size_pt=size_pt)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(4)


def add_image_frame(
    doc: Document,
    image_path: Path,
    caption_text: str,
    width_cm: float | None = None,
    height_cm: float | None = None,
) -> None:
    """Sematkan gambar dokumentasi dalam bingkai tabel monokrom anti-pecah."""
    if not image_path.exists():
        raise FileNotFoundError(f"Asset gambar dokumentasi tidak ditemukan: {image_path}")

    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _apply_table_borders_xml(table)

    row = table.rows[0]
    trPr = row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))

    cell = row.cells[0]
    cell.width = Mm(USABLE_WIDTH_MM)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    _set_cell_margins(cell, top_dxa=90, bottom_dxa=90, left_dxa=90, right_dxa=90)
    _set_cell_borders(cell, bottom_sz=4)

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run()
    set_run_black_tnr(r, 10.0)
    pic_kwargs: dict[str, object] = {}
    if width_cm is not None:
        pic_kwargs["width"] = Cm(width_cm)
    if height_cm is not None:
        pic_kwargs["height"] = Cm(height_cm)
    r.add_picture(str(image_path), **pic_kwargs)

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(3)
    cap.paragraph_format.space_after = Pt(7)
    cap.paragraph_format.keep_with_next = False
    rc = cap.add_run(caption_text)
    set_run_black_tnr(rc, 9.5, bold=True)


def add_placeholder_frame(doc: Document, caption_text: str, height_cm: float = 4.6) -> None:
    """Bangun bingkai kotak placeholder foto berbatas hitam tipis anti-pecah."""
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    _apply_table_borders_xml(table)

    row = table.rows[0]
    trPr = row._tr.get_or_add_trPr()
    trPr.append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))
    trPr.append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))
    height_dxa = int(height_cm * 567)
    trPr.append(parse_xml(f'<w:trHeight {nsdecls("w")} w:val="{height_dxa}" w:hRule="exact"/>'))

    cell = row.cells[0]
    cell.width = Mm(USABLE_WIDTH_MM)
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    _set_cell_margins(cell, top_dxa=90, bottom_dxa=90, left_dxa=120, right_dxa=120)
    _set_cell_borders(cell, bottom_sz=4)

    p = cell.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    r = p.add_run("[Tempel Foto Dokumentasi Diskusi di Sini]")
    set_run_black_tnr(r, 10.5, bold=False, italic=True)

    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(3)
    cap.paragraph_format.space_after = Pt(7)
    cap.paragraph_format.keep_with_next = False
    rc = cap.add_run(caption_text)
    set_run_black_tnr(rc, 9.5, bold=True)


def add_kop_and_identity(doc: Document) -> None:
    """Bangun Kop Institusi, Judul Dokumen, dan Tabel Identitas."""
    kop_lines = [
        ("UNIVERSITAS NEGERI SURABAYA", 12.0, True),
        ("FAKULTAS MATEMATIKA DAN ILMU PENGETAHUAN ALAM", 11.5, True),
        ("PROGRAM STUDI S1 SAINS DATA", 11.5, True),
        ("Mata Kuliah Pengolahan Sinyal Digital (Gasal 2026/2027)", 10.0, False),
    ]
    for idx, (text, sz, is_bold) in enumerate(kop_lines):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.line_spacing = 1.1
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(1.5 if idx < len(kop_lines) - 1 else 6)
        r = p.add_run(text)
        set_run_black_tnr(r, sz, bold=is_bold)
        if idx == len(kop_lines) - 1:
            pPr = p._p.get_or_add_pPr()
            pBdr = parse_xml(
                f'<w:pBdr {nsdecls("w")}>'
                f'<w:bottom w:val="single" w:sz="12" w:space="4" w:color="000000"/>'
                f"</w:pBdr>"
            )
            pPr.append(pBdr)

    title_p = doc.add_paragraph()
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title_p.paragraph_format.space_before = Pt(6)
    title_p.paragraph_format.space_after = Pt(6)
    title_p.paragraph_format.keep_with_next = True
    rt = title_p.add_run("LAPORAN LOGBOOK PROGRESS PROYEK UAS")
    set_run_black_tnr(rt, 13.5, bold=True)

    id_rows: list[list[str | list[tuple[str, bool, bool]]]] = [
        [
            "Judul Proyek",
            [
                (
                    "Pemodelan & Studi Komparasi Sistem Active Noise Cancellation (ANC) "
                    "Digital Berbasis Hybrid Subband & Robust VSS-FxLMS pada Bising "
                    "Lingkungan Nyata",
                    False,
                    True,
                )
            ],
        ],
        [
            "Topik Proyek",
            "Kategori 8: Teknik analisis dan manipulasi sinyal digital pada studi kasus nyata (Audio)",
        ],
        ["Kelompok / Kelas", "Kelompok 10 / [Diisi Kelas]"],
        ["Dosen Pengampu", "Moh. Khoridatul Huda, S.Pd., M.Si., Ph.D."],
        [
            "Ketua / Anggota 1",
            [
                ("Fathan Faqrurozi (2501554107) - ", True, False),
                ("Data, Preprocessing, Acoustic Path & ADC Stress Engineer", False, True),
            ],
        ],
        [
            "Anggota 2",
            [
                ("Najwan Farhan Kusuma (2501554045) - ", True, False),
                ("Core DSP & Adaptive ANC Algorithm Developer", False, True),
            ],
        ],
        [
            "Anggota 3",
            [
                ("Muhammad Irfan Pratama (2501554135) - ", True, False),
                ("Evaluation Metrics, Visualization, Benchmark & Streamlit Sandbox Developer", False, True),
            ],
        ],
        ["Repositori GitHub", GITHUB_REPO_URL],
        [
            "Tautan Data Mentah (Google Drive)",
            f"{GDRIVE_RAW_URL} (referensi pada data/LINK_DATA_RAW.txt)",
        ],
        [
            "Periode & Tanggal Pelaporan",
            "25 November - 4 Desember 2026 (Laporan Progress H+2 dari tenggat awal 2 Desember 2026)",
        ],
    ]
    add_table_caption(doc, "Tabel 1. Identitas Proyek dan Tim Pelaksana")
    add_monochrome_table(
        doc,
        headers=["Atribut Identitas", "Keterangan"],
        rows=id_rows,
        col_widths_mm=[48.0, 111.2],
        size_pt=9.5,
    )


def add_bab1(doc: Document) -> None:
    """Bab 1: Ringkasan Proyek & Pembagian Peran Tim."""
    add_bab_heading(doc, "BAB 1. RINGKASAN PROYEK DAN PEMBAGIAN PERAN TIM")
    add_body_para(
        doc,
        "Proyek ini memodelkan dan membandingkan sistem Active Noise Cancellation (ANC) "
        "digital berbasis Python (NumPy, SciPy, Librosa) pada sinyal bising lingkungan nyata "
        "dengan laju cuplik 16.000 Hz dan durasi baku 10 detik per skenario (N = 160.000 sampel). "
        "Pendekatan penelitian mengangkat Topik Kategori 8 melalui empat pilar utama: "
        "(1) metodologi adaptif Hybrid 3-Band Subband-FxLMS dan Robust Variable Step-Size "
        "(VSS) Leaky-FxLMS terhadap filter statis FIR/IIR serta LMS/NLMS/RLS/FxLMS standar; "
        "(2) evaluasi pada data akustik nyata gabungan sekitar 75% dataset publik terkurasi "
        "(DEMAND, ESC-50, LibriSpeech, MIT RIR) dan sekitar 25% rekaman lokal melalui lintasan "
        "akustik Primary Path P(z) dan Secondary Path S(z); (3) pemetaan failure mode pada batas "
        "galat fasa 90 derajat serta degradasi ADC (16 bit hingga 4 bit dan aliasing akibat "
        "tanpa anti-aliasing filter); serta (4) paket benchmark enam metrik dan aplikasi "
        "interaktif Streamlit.",
    )
    add_body_para(
        doc,
        "Agar seluruh anggota tim dapat bekerja kolaboratif dan paralel sejak hari pertama, tim "
        "menetapkan tiga kontrak antarmuka bersama: Kontrak 1 mengatur struktur folder dan "
        "kepemilikan berkas berbasis konstanta config.py; Kontrak 2 mewajibkan setiap skenario "
        ".npz memuat delapan kunci standar (x, s, h_p, h_s, h_s_hat, d, fs, meta); dan Kontrak 3 "
        "menyeragamkan keluaran seluruh algoritma filter dalam bentuk dictionary sembilan kunci.",
    )
    add_table_caption(doc, "Tabel 2. Pembagian Peran Tim dan Kontrak Kerja Paralel")
    role_rows: list[list[str | list[tuple[str, bool, bool]]]] = [
        [
            "Anggota 1 (Ketua)\nFathan Faqrurozi\nNIM 2501554107",
            "Data, Preprocessing, Acoustic Path & ADC Stress Engineer",
            "src/audio_loader.py,\nsrc/adc_simulator.py,\nsrc/acoustic_paths.py,\n"
            "experiments/download_datasets.py,\nexperiments/build_scenarios.py,\n"
            "data/secondary_curated/,\ndata/scenarios/",
            "Kontrak 1 & 2: menyediakan sinyal 16 kHz ternormalisasi, simulator ADC, "
            "model RIR P(z)/S(z), injeksi fasa 0-120 derajat, dan paket skenario .npz.",
        ],
        [
            "Anggota 2\nNajwan Farhan Kusuma\nNIM 2501554045",
            "Core DSP & Adaptive ANC Algorithm Developer",
            "src/static_filters.py,\nsrc/adaptive_core.py,\nsrc/novel_anc.py,\n"
            "tests/test_algorithms.py",
            "Kontrak 3: mengimplementasikan filter statis FIR/IIR, LMS/NLMS/RLS/FxLMS, "
            "serta 3-Band Subband-FxLMS dan Robust VSS-Leaky-FxLMS dengan return dict seragam.",
        ],
        [
            "Anggota 3\nMuhammad Irfan Pratama\nNIM 2501554135",
            "Evaluation Metrics, Visualization, Benchmark & Streamlit Sandbox Developer",
            "experiments/mock_engine.py,\nsrc/metrics.py,\nsrc/visualizer.py,\n"
            "experiments/run_benchmark.py,\napp/streamlit_app.py",
            "Kontrak 2 & 3: mengembangkan 6 metrik (NR, dSNR, PSD Welch, T90, STOI/LSD, "
            "runtime), 7 grafik publikasi 300 DPI, batch benchmark, dan antarmuka Streamlit.",
        ],
    ]
    add_monochrome_table(
        doc,
        headers=["Anggota", "Peran Teknis", "Kepemilikan Modul", "Tanggung Jawab Antarmuka"],
        rows=role_rows,
        col_widths_mm=[32.5, 31.0, 51.5, 44.2],
        size_pt=9.0,
    )


def add_bab2(doc: Document) -> None:
    """Bab 2: Logbook Aktivitas Bersama Kelompok 10."""
    f = VERIFIED_FACTS
    add_bab_heading(doc, "BAB 2. LOGBOOK AKTIVITAS BERSAMA KELOMPOK 10")
    add_body_para(
        doc,
        "Tabel berikut mencatat kronologi aktivitas kolaboratif Kelompok 10 (Fathan, Najwan, "
        "dan Irfan) sejak perumusan ide dan presentasi proposal pada 25 November 2026 hingga "
        "capaian bersama pembangunan infrastruktur, kurasi dataset, modul pemrosesan sinyal, "
        "dan verifikasi otomatis pada 4 Desember 2026, serta agenda lanjutan menuju Code Freeze "
        "9 Desember 2026.",
    )
    add_table_caption(doc, "Tabel 3. Logbook Kronologis Aktivitas Kolaboratif Kelompok 10")
    dec4_detail = (
        f"Kerja kelompok sinkronisasi repositori dan pengujian pipeline bersama tim:\n"
        f"1. Inisialisasi repositori GitHub (branch {f['git_branch']}, remote SSH terverifikasi), "
        f"environment .venv Python {f['python_version']} ({f['package_count']} paket terpasang), "
        "config.py, dan panduan perekaman data primer.\n"
        f"2. Akuisisi hemat kuota Mode Extended selesai: arsip data mentah {f['data_raw_files']} "
        f"berkas ({f['data_raw_mb']:.3f} MB < 1,5 GB) diunggah ke Google Drive dan ditautkan "
        f"melalui data/LINK_DATA_RAW.txt; dataset terkurasi inti di data/secondary_curated/ "
        f"berjumlah {f['curated_total_files']} berkas ({f['curated_noise_count']} klip noise, "
        f"{f['curated_speech_count']} klip speech, {f['curated_rir_count']} file RIR, dan "
        f"manifest.json; {f['curated_total_mb']:.3f} MB < batas 7,5 MB) plus "
        f"{f['extended_curated_count']} aset extended (total 40 berkas audio terkurasi).\n"
        "3. Implementasi dan verifikasi bersama modul src/audio_loader.py, src/adc_simulator.py, "
        f"dan src/acoustic_paths.py (selisih konvolusi lfilter vs manual {f['convolve_diff']}; "
        f"supresi aliasing 3 kHz -> 4 kHz sebesar {f['aliasing_suppression_db']} dB; "
        f"rasio aliasing S5 membaik {f['s5_aliasing_ratio']}).\n"
        f"4. Pembangkitan {f['scenarios_core_count']} skenario inti .npz "
        f"({f['scenarios_core_mb']:.3f} MB; P1_primary_local.npz dilewati aman saat "
        f"data/primary/ masih kosong), {f['scenarios_extended_count']} skenario extended "
        f"({f['scenarios_extended_mb']:.3f} MB), dan {f['audio_preview_count']} audio preview "
        f"WAV ({f['audio_preview_mb']:.3f} MB).\n"
        f"5. Eksekusi notebook 01_anggota1_data_adc_acoustic.ipynb ({f['notebook_status']}) dan "
        f"pengujian otomatis ({f['pytest_summary']})."
    )
    chrono_rows: list[list[str | list[tuple[str, bool, bool]]]] = [
        [
            "25 November 2026",
            "Perumusan Ide & Presentasi Proposal Tim",
            "Diskusi bersama merumuskan konsep proyek ANC digital pada bising lingkungan nyata, "
            "menyusun dan mempresentasikan Slide Proposal ANC.pdf (latar belakang bising dinamis vs "
            "filter statis, prinsip interferensi destruktif 180 derajat, 4 fokus pengembangan, serta "
            "diagram alur kerja 5 tahap terintegrasi materi PSD), dan menyepakati peran awal tim.",
            "Selesai",
        ],
        [
            "2 Desember 2026",
            "Diskusi Blueprint Induk, Audit Dataset & Kontrak",
            "Pertemuan tim di Ketintang, Surabaya untuk memfinalisasi Blueprint Induk (formulasi "
            "matematis LMS, NLMS, RLS, FxLMS, 3-Band Subband-FxLMS, Robust VSS & Leaky-FxLMS, "
            "batas stabilitas fasa 90 derajat, dan kuantisasi ADC), mengaudit 6 tautan dataset "
            "mentah dengan strategi Stratified Purposive Sampling hemat kuota, serta menyepakati "
            "Kontrak Antarmuka 1 hingga 3.",
            "Selesai",
        ],
        [
            "4 Desember 2026",
            "Kerja Kelompok Repo, Akuisisi Data & Verifikasi Pipeline",
            dec4_detail,
            "Selesai",
        ],
        [
            "5 - 7 Desember 2026\n(Rencana)",
            "Perekaman Data Primer & Penyelesaian Modul Algoritma-UI",
            "Pengambilan bersama 5 klip rekaman lokal di data/primary/ (3 bising lokal dan 2 ucapan "
            "bahasa Indonesia), dilanjutkan penyelesaian serta sinkronisasi modul algoritma adaptif, "
            "metrik evaluasi, visualisasi, dan aplikasi Streamlit di repositori utama.",
            "[Belum Dilaksanakan]",
        ],
        [
            "8 - 9 Desember 2026\n(Rencana)",
            "Integrasi Penuh, Benchmark & Code Freeze",
            "Eksekusi bersama experiments/run_benchmark.py --include-primary pada seluruh skenario, "
            "verifikasi audio before-after dan grafik 300 DPI, Clean Clone Test pada perangkat bersih, "
            "serta penetapan Code Freeze teknis pada 9 Desember 2026 malam.",
            "[Belum Dilaksanakan]",
        ],
    ]
    add_monochrome_table(
        doc,
        headers=["Tanggal", "Tahap / Fokus", "Rincian Aktivitas dan Capaian Bersama Tim", "Status"],
        rows=chrono_rows,
        col_widths_mm=[28.0, 32.0, 77.2, 22.0],
        col_aligns=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        size_pt=9.0,
    )


def add_bab3(doc: Document) -> None:
    """Bab 3: Ringkasan Progres Teknis dan Status Modul Proyek."""
    f = VERIFIED_FACTS
    add_bab_heading(doc, "BAB 3. RINGKASAN PROGRES TEKNIS DAN STATUS MODUL PROYEK")

    add_sub_heading(doc, "3.1 Komponen Teknis Terverifikasi per 4 Desember 2026")
    add_body_para(
        doc,
        "Hingga 4 Desember 2026, fondasi repositori, akuisisi dan kurasi dataset sekunder, "
        "tiga modul DSP inti, pembangkit skenario pengujian, serta rangkaian uji otomatis "
        "telah diselesaikan dan diverifikasi oleh tim dengan rincian sebagai berikut.",
    )
    add_table_caption(doc, "Tabel 4. Capaian Komponen Teknis Terverifikasi per 4 Desember 2026")
    verified_rows: list[list[str | list[tuple[str, bool, bool]]]] = [
        [
            "Infrastruktur, Repo & Arsip Data Mentah",
            "config.py, .gitignore, requirements.txt, README.md, data/LINK_DATA_RAW.txt, .venv",
            f"Python {f['python_version']} ({f['package_count']} paket), branch {f['git_branch']}, "
            f"remote SSH terverifikasi; tautan Google Drive data mentah (~{f['data_raw_mb']:.1f} MB) "
            "terdokumentasi di data/LINK_DATA_RAW.txt.",
        ],
        [
            "Akuisisi & Kurasi Dataset Sekunder",
            "experiments/download_datasets.py, data/secondary_curated/, manifest.json",
            f"{f['curated_noise_count']} klip noise (8 DEMAND + 6 ESC-50), "
            f"{f['curated_speech_count']} klip speech LibriSpeech ({f['librispeech_f0_summary']}), "
            f"{f['curated_rir_count']} file MIT RIR ({f['rir_summary']}); total folder inti "
            f"{f['curated_total_mb']:.3f} MB; plus {f['extended_curated_count']} aset extended.",
        ],
        [
            "Modul Loader & Standardisasi Audio",
            "src/audio_loader.py",
            "Resampling 16 kHz, konversi mono, DC offset < 1e-12, puncak 0,9, loop crossfade 10 ms "
            "/ zero-pad, dan auto-scan data/primary/ dengan graceful fallback.",
        ],
        [
            "Simulator ADC (Pilar 3B)",
            "src/adc_simulator.py",
            f"Kuantisasi seragam {f['sqnr_summary']}; downsampling 16 kHz -> 4 kHz menghasilkan "
            f"puncak aliasing 1.000 Hz pada sinyal 3.000 Hz, supresi {f['aliasing_suppression_db']} "
            f"dB saat anti-aliasing aktif, serta rasio aliasing S5 {f['s5_aliasing_ratio']}.",
        ],
        [
            "Lintasan Akustik & Fasa (Pilar 3A)",
            "src/acoustic_paths.py",
            f"Konvolusi kausal vs manual selisih {f['convolve_diff']}; pre-delay kausal tau_p=24 > "
            f"tau_s=16; kemiringan fasa {f['delay_slope']}; injeksi galat fasa Type-III Kaiser "
            f"FIR Hilbert: {f['phase_shift_summary']}.",
        ],
        [
            "Paket Skenario .npz",
            "experiments/build_scenarios.py, data/scenarios/, scenarios_summary.json",
            f"{f['scenarios_core_count']} skenario inti ({f['scenarios_core_mb']:.3f} MB), "
            f"{f['scenarios_extended_count']} skenario extended ({f['scenarios_extended_mb']:.3f} MB), "
            f"{f['audio_preview_count']} WAV preview ({f['audio_preview_mb']:.3f} MB); "
            f"SNR_in S3 terverifikasi {f['s3_snr_db']} dB.",
        ],
        [
            "Verifikasi Kontrak & Notebook",
            "tests/test_contracts.py,\ntests/test_anggota1.py,\nnotebooks/01_anggota1_data_adc_acoustic.ipynb",
            f"{f['pytest_summary']}; eksekusi notebook {f['notebook_status']}.",
        ],
    ]
    add_monochrome_table(
        doc,
        headers=["Komponen Teknis", "Berkas Output Utama", "Hasil Angka & Status Verifikasi"],
        rows=verified_rows,
        col_widths_mm=[36.0, 56.0, 67.2],
        size_pt=9.0,
    )

    add_sub_heading(doc, "3.2 Komponen dalam Pengembangan dan Tahap Lanjutan Tim")
    add_body_para(
        doc,
        "Modul algoritma inti, kerangka evaluasi, aplikasi interaktif, serta perekaman data "
        "primer dijadwalkan untuk diselesaikan dan diintegrasikan pada 5 hingga 9 Desember 2026 "
        "sesuai kontrak antarmuka proyek.",
    )
    add_table_caption(doc, "Tabel 5. Status Modul dalam Pengembangan dan Agenda Lanjutan Tim")
    ongoing_rows: list[list[str | list[tuple[str, bool, bool]]]] = [
        [
            "src/static_filters.py",
            "Desain FIR Window (rectangular, hann, hamming, blackman), IIR Bilinier (butter, "
            "cheby1, ellip), analyze_filter (freqz, group_delay, tf2zpk), dan pembungkus Kontrak 3.",
            "Dalam Pengembangan Tim",
        ],
        [
            "src/adaptive_core.py",
            "Implementasi LMS, NLMS, RLS (orde 16-64), dan FxLMS beserta penjaga divergensi "
            "NaN/Inf atau |e[n]| > 10,0 sesuai Kontrak 3.",
            "Dalam Pengembangan Tim",
        ],
        [
            "src/novel_anc.py",
            "Hybrid 3-Band Subband-FxLMS (Filter Bank FIR Linear-Phase orde genap 0-500, "
            "500-2000, >2000 Hz) dan Robust VSS & Leaky-FxLMS (tanh soft-clipping).",
            "Dalam Pengembangan Tim",
        ],
        [
            "tests/test_algorithms.py",
            "Uji sinyal dummy (sinus 150/400 Hz + colored noise + impuls): redaman FxLMS > 15 dB, "
            "kecepatan konvergensi Subband, ketahanan impuls VSS, dan runtime < 1,5 dtk.",
            "Dalam Pengembangan Tim",
        ],
        [
            "experiments/mock_engine.py",
            "Generator dict dummy sesuai Kontrak 3 untuk pengujian independen metrik dan UI.",
            "Dalam Pengembangan Tim",
        ],
        [
            "src/metrics.py",
            "Enam metrik evaluasi: NR_dB, dSNR, Band-wise Welch PSD (Low/Mid/High), T90 ms, "
            "STOI & LSD, serta fungsi agregator evaluate_all.",
            "Dalam Pengembangan Tim",
        ],
        [
            "src/visualizer.py",
            "Tujuh fungsi plot 300 DPI (waveform, PSD, spektrogram STFT, learning curve MSE, "
            "Pole-Zero |z|=1, phase failure curve, dan degradasi ADC).",
            "Dalam Pengembangan Tim",
        ],
        [
            "experiments/run_benchmark.py",
            "Batch runner seluruh skenario S1-S6 terhadap 8 metode (termasuk flag "
            "--include-primary) menghasilkan CSV, grafik PNG, dan audio sampel.",
            "Terjadwal (5 - 9 Des 2026)",
        ],
        [
            "app/streamlit_app.py",
            "Aplikasi ANC Sandbox 4 tab: Live ANC Studio, Multi-Method Comparison, Failure Mode "
            "& ADC Stress Lab, serta Filter & Z-Plane Inspector.",
            "Dalam Pengembangan Tim",
        ],
        [
            "data/primary/ (5 Klip Lokal)",
            "Perekaman 3 bising lokal (kipas/AC, jalan raya, ruang ramai) dan 2 ucapan bahasa "
            "Indonesia untuk membangkitkan skenario P1_primary_local.npz.",
            "Terjadwal (5 - 7 Des 2026)",
        ],
    ]
    add_monochrome_table(
        doc,
        headers=["Modul / Komponen", "Lingkup Teknis", "Status"],
        rows=ongoing_rows,
        col_widths_mm=[48.0, 81.2, 30.0],
        col_aligns=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        size_pt=9.0,
    )


def add_bab4(doc: Document) -> None:
    """Bab 4: Kendala Teknis, Solusi & Kesiapan Luaran UAS."""
    add_bab_heading(doc, "BAB 4. KENDALA TEKNIS, SOLUSI DAN KESIAPAN LUARAN UAS")
    add_body_para(
        doc,
        "Selama tahap pembangunan infrastruktur dan verifikasi jalur data hingga 4 Desember 2026, "
        "tim menemukan dan menyelesaikan tiga kendala teknis nyata sebagai berikut:",
    )
    add_bullet_para(
        doc,
        "Circular Wrap-Around pada Injeksi Fasa Hilbert RIR: ",
        "Puncak impuls RIR yang berada di sampel indeks 0 menyebabkan filter Hilbert memicu "
        "kebocoran kausal (wrap-around) ke ekor sinyal. Masalah ini diselesaikan dengan "
        "menerapkan pre-delay kausal (tau_p = 24 sampel pada h_p dan tau_s = 16 sampel pada h_s) "
        "dikombinasikan dengan filter Type-III Kaiser-windowed FIR Hilbert (kaiser_beta = 5,0, "
        "half-order K = 15) serta pengaman FFT non-sirkular zero-padded untuk kasus indeks puncak < 4.",
    )
    add_bullet_para(
        doc,
        "Kegagalan Decoder torchcodec pada Streaming LibriSpeech di Windows: ",
        "Pustaka datasets versi terbaru memicu galat decoding audio bawaan di Windows saat "
        "streaming. Solusinya adalah memakai cast_column('audio', Audio(decode=False)) dan "
        "mendekode byte FLAC/WAV langsung melalui soundfile.read(io.BytesIO(...)).",
    )
    add_bullet_para(
        doc,
        "Kendala SSL schannel Git pada Windows: ",
        "Koneksi awal ke GitHub terhambat pemeriksaan sertifikat Windows schannel. Kendala "
        "diatasi dengan mengatur konfigurasi lokal git config http.sslBackend openssl serta "
        "memakai remote SSH terautentikasi (git ls-remote origin keluar dengan kode 0).",
    )

    add_table_caption(
        doc,
        "Tabel 6. Checklist Kepatuhan Pedoman UAS PSD (Mata_Kuliah_SADA_Gasal_26_27-6 (1).pdf)",
    )
    checklist_rows: list[list[str | list[tuple[str, bool, bool]]]] = [
        [
            "Penamaan File SIDIA",
            "Format wajib: kelompok_10_Fathan_<jenis>_<kelas> (laporan PDF, slide PDF/PPTX, "
            "dan file video sesuai ketentuan kelas [Diisi]).",
            "Siap Acuan\n(Kelas: [Diisi])",
        ],
        [
            "Laporan Akhir Proyek (PDF)",
            "Memuat struktur (a) Pendahuluan, (b) Metode, (c) Hasil dan Diskusi, (d) Kesimpulan, "
            "(e) Referensi, penjelasan alur program, listing code lengkap, serta tautan GitHub dan YouTube.",
            "Terjadwal\n10 - 13 Des 2026",
        ],
        [
            "Repositori GitHub Reproducible",
            "Kode modular, requirements.txt, README.md, skrip notebook/program mandiri, dataset "
            "terkurasi < 10 MB, dan tautan arsip data mentah pada repositori GitHub Kelompok 10.",
            "Dalam Progres\n(Tahap Data Selesai)",
        ],
        [
            "Video Edukasi Beranimasi",
            "Durasi 5-10 menit, memuat animasi/visualisasi spektrum & audio before-after "
            "(matplotlib.animation/Manim), demo kerja kode GitHub, dan diunggah ke YouTube "
            "(Public/Unlisted).",
            "Terjadwal\n10 - 12 Des 2026",
        ],
        [
            "Slide Presentasi & Ujian UAS",
            "Slide presentasi (15 menit paparan + demo langsung) dan kesiapan sesi tanya jawab "
            "individu 30 menit bagi seluruh 3 anggota.",
            "Terjadwal\n10 - 13 Des 2026",
        ],
        [
            "Formulir Pendataan Proyek",
            "Pengisian tautan GitHub dan tautan YouTube pada formulir pendataan proyek kelas "
            "sebelum tenggat Minggu, 13 Desember 2026 pukul 23.59 WIB.",
            "Terjadwal\n13 Des 2026",
        ],
    ]
    add_monochrome_table(
        doc,
        headers=["Butir Pedoman UAS", "Ketentuan Dokumen Pedoman", "Status Kesiapan"],
        rows=checklist_rows,
        col_widths_mm=[42.0, 86.2, 31.0],
        col_aligns=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        size_pt=9.0,
    )


def add_bab5_and_signature(doc: Document) -> None:
    """Bab 5: Lampiran Dokumentasi Kegiatan Tim dan Blok Pengesahan."""
    add_bab_heading(doc, "BAB 5. LAMPIRAN DOKUMENTASI KEGIATAN TIM", page_break_before=True)
    add_body_para(
        doc,
        "Bagian ini memuat dokumentasi salindia proposal, foto pertemuan diskusi tim Kelompok 10, "
        "serta satu bingkai lanjutan untuk agenda integrasi dan pengujian akhir.",
        keep_with_next=True,
    )

    add_image_frame(
        doc,
        ASSETS_DIR / "ppt_proposal_25nov.png",
        "Dokumentasi 1: Salindia Presentasi Proposal Proyek (Slide Proposal ANC.pdf) - 25 November 2026",
        width_cm=14.6,
    )
    add_image_frame(
        doc,
        ASSETS_DIR / "diskusi_2des_2026.jpg",
        "Dokumentasi 2: Diskusi Tim Penyusunan Blueprint Induk, Audit Dataset & Kontrak Antarmuka - "
        "2 Desember 2026 (Ketintang, Surabaya)",
        height_cm=8.2,
    )
    add_image_frame(
        doc,
        ASSETS_DIR / "diskusi_4des_2026.jpg",
        "Dokumentasi 3: Kerja Kelompok Sinkronisasi Repositori, Akuisisi Data & Modul Teknis - "
        "4 Desember 2026 (Karah, Surabaya)",
        height_cm=8.2,
    )
    add_placeholder_frame(
        doc,
        "Dokumentasi 4: Diskusi Integrasi Sistem, Pengujian Benchmark & Rekaman Primer - [Diisi Tanggal]",
        height_cm=4.4,
    )

    add_body_para(
        doc,
        "Surabaya, 4 Desember 2026",
        align=WD_ALIGN_PARAGRAPH.RIGHT,
        space_before=8,
        space_after=4,
        keep_with_next=True,
    )

    def _add_sig_pair(
        left_role: str,
        right_role: str,
        left_name: str,
        right_name: str,
        left_nim: str,
        right_nim: str,
    ) -> None:
        p_role = doc.add_paragraph()
        p_role.paragraph_format.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.LEFT)
        p_role.paragraph_format.space_before = Pt(3)
        p_role.paragraph_format.space_after = Pt(32)
        p_role.paragraph_format.keep_with_next = True
        r1 = p_role.add_run(f"{left_role}\t{right_role}")
        set_run_black_tnr(r1, 10.5)

        p_name = doc.add_paragraph()
        p_name.paragraph_format.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.LEFT)
        p_name.paragraph_format.space_before = Pt(0)
        p_name.paragraph_format.space_after = Pt(1.5)
        p_name.paragraph_format.keep_with_next = True
        rn = p_name.add_run(f"{left_name}\t{right_name}")
        set_run_black_tnr(rn, 10.5, bold=True)

        p_nim = doc.add_paragraph()
        p_nim.paragraph_format.tab_stops.add_tab_stop(Cm(8.5), WD_TAB_ALIGNMENT.LEFT)
        p_nim.paragraph_format.space_before = Pt(0)
        p_nim.paragraph_format.space_after = Pt(8)
        ri = p_nim.add_run(f"{left_nim}\t{right_nim}")
        set_run_black_tnr(ri, 10.0)

    _add_sig_pair(
        "Ketua / Anggota 1,",
        "Anggota 2,",
        "Fathan Faqrurozi",
        "Najwan Farhan Kusuma",
        "NIM 2501554107",
        "NIM 2501554045",
    )
    _add_sig_pair(
        "Anggota 3,",
        "Mengetahui, Dosen Pengampu PSD",
        "Muhammad Irfan Pratama",
        "Moh. Khoridatul Huda, S.Pd., M.Si., Ph.D.",
        "NIM 2501554135",
        "Program Studi S1 Sains Data, FMIPA UNESA",
    )


def build_docx(output_path: Path) -> Path:
    """Bangun dokumen DOCX monokrom lengkap dan simpan ke output_path."""
    doc = Document()
    configure_base_styles(doc)
    setup_a4_margins_and_footer(doc)

    add_kop_and_identity(doc)
    add_bab1(doc)
    add_bab2(doc)
    add_bab3(doc)
    add_bab4(doc)
    add_bab5_and_signature(doc)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    return output_path


def verify_docx_xml(docx_path: Path) -> dict[str, object]:
    """Audit XML DOCX: run/dokumen hanya 000000/None, tanpa shading, semua tabel tblHeader+cantSplit."""
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    non_black_colors: list[tuple[str, str]] = []
    non_white_shadings: list[tuple[str, str]] = []
    runs_without_explicit_black = 0
    table_count = 0
    tables_missing_header: list[int] = []
    rows_missing_cantsplit: list[tuple[int, int]] = []

    with zipfile.ZipFile(docx_path, "r") as zf:
        content_parts = [
            n
            for n in zf.namelist()
            if (n == "word/document.xml" or n.startswith("word/header") or n.startswith("word/footer"))
            and n.endswith(".xml")
        ]
        for part in content_parts:
            root = ET.fromstring(zf.read(part))
            for elem in root.iter(f"{{{ns['w']}}}color"):
                val = elem.attrib.get(f"{{{ns['w']}}}val")
                if val is None or val.upper() != "000000":
                    non_black_colors.append((part, str(val)))

            for run in root.iter(f"{{{ns['w']}}}r"):
                rPr = run.find("w:rPr", ns)
                col = rPr.find("w:color", ns) if rPr is not None else None
                val = col.attrib.get(f"{{{ns['w']}}}val") if col is not None else None
                if val is None or val.upper() != "000000":
                    runs_without_explicit_black += 1

            for shd in root.iter(f"{{{ns['w']}}}shd"):
                fill = shd.attrib.get(f"{{{ns['w']}}}fill")
                if fill is not None and fill.upper() not in ("FFFFFF", "AUTO"):
                    non_white_shadings.append((part, fill))

            if part == "word/document.xml":
                for t_idx, tbl in enumerate(root.iter(f"{{{ns['w']}}}tbl")):
                    table_count += 1
                    trs = tbl.findall("w:tr", ns)
                    if trs:
                        tr0_pr = trs[0].find("w:trPr", ns)
                        if tr0_pr is None or tr0_pr.find("w:tblHeader", ns) is None:
                            tables_missing_header.append(t_idx)
                    for r_idx, tr in enumerate(trs):
                        tr_pr = tr.find("w:trPr", ns)
                        if tr_pr is None or tr_pr.find("w:cantSplit", ns) is None:
                            rows_missing_cantsplit.append((t_idx, r_idx))

        if "word/styles.xml" in zf.namelist():
            sroot = ET.fromstring(zf.read("word/styles.xml"))
            for style in sroot.findall("w:style", ns):
                sid = style.attrib.get(f"{{{ns['w']}}}styleId", "")
                if sid in ("Normal", "Footer", "Header", "TableNormal", "TableGrid"):
                    for elem in style.iter(f"{{{ns['w']}}}color"):
                        val = elem.attrib.get(f"{{{ns['w']}}}val")
                        if val is not None and val.upper() != "000000":
                            non_black_colors.append((f"word/styles.xml#{sid}", val))
                    for shd in style.iter(f"{{{ns['w']}}}shd"):
                        fill = shd.attrib.get(f"{{{ns['w']}}}fill")
                        if fill is not None and fill.upper() not in ("FFFFFF", "AUTO"):
                            non_white_shadings.append((f"word/styles.xml#{sid}", fill))

    report = {
        "non_black_colors": non_black_colors,
        "runs_without_explicit_black": runs_without_explicit_black,
        "non_white_shadings": non_white_shadings,
        "table_count": table_count,
        "tables_missing_header": tables_missing_header,
        "rows_missing_cantsplit": rows_missing_cantsplit,
        "ok": (
            not non_black_colors
            and runs_without_explicit_black == 0
            and not non_white_shadings
            and not tables_missing_header
            and not rows_missing_cantsplit
            and table_count > 0
        ),
    }
    if not report["ok"]:
        raise RuntimeError(f"DOCX XML verification failed: {json.dumps(report, indent=2)}")
    return report


def export_pdf_via_word_com(docx_path: Path, pdf_path: Path) -> None:
    """Ekspor DOCX ke PDF memakai Microsoft Word COM dengan pembaruan seluruh field."""
    src = str(docx_path.resolve()).replace("'", "''")
    dst = str(pdf_path.resolve()).replace("'", "''")
    ps_script = (
        f"$src = '{src}'; "
        f"$dst = '{dst}'; "
        "$w = New-Object -ComObject Word.Application; "
        "$w.Visible = $false; "
        "$w.DisplayAlerts = 0; "
        "$d = $null; "
        "try { "
        "  $d = $w.Documents.Open($src); "
        "  foreach ($s in $d.Sections) { "
        "    foreach ($idx in 1,2,3) { "
        "      $s.Headers.Item($idx).Range.Fields.Update() | Out-Null; "
        "      $s.Footers.Item($idx).Range.Fields.Update() | Out-Null; "
        "    } "
        "  }; "
        "  $d.Fields.Update() | Out-Null; "
        "  $d.ExportAsFixedFormat($dst, 17); "
        "} finally { "
        "  if ($null -ne $d) { $d.Close([ref]0) }; "
        "  $w.Quit(); "
        "}"
    )
    res = subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", ps_script],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0 or not pdf_path.exists():
        raise RuntimeError(
            f"Word COM PDF export failed (rc={res.returncode}): {res.stderr or res.stdout}"
        )


def verify_pdf_output(pdf_path: Path) -> dict[str, object]:
    """Periksa jumlah halaman PDF dan pastikan teks terekstrak rapi tanpa error."""
    reader = PdfReader(str(pdf_path))
    pages_text = [page.extract_text() or "" for page in reader.pages]
    empty_pages = [i + 1 for i, t in enumerate(pages_text) if not t.strip()]
    footer_hits = [
        i + 1 for i, t in enumerate(pages_text) if f"Halaman {i + 1} dari {len(pages_text)}" in t
    ]
    info = {
        "page_count": len(reader.pages),
        "empty_pages": empty_pages,
        "footer_verified_pages": footer_hits,
        "pdf_bytes": pdf_path.stat().st_size,
    }
    if empty_pages:
        raise RuntimeError(f"PDF has empty pages: {empty_pages}")
    return info


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate monochrome PSD ANC progress logbook.")
    parser.add_argument("--skip-pdf", action="store_true", help="Lewati ekspor PDF via Word COM.")
    args = parser.parse_args()

    docx_path = build_docx(OUT_DOCX)
    xml_report = verify_docx_xml(docx_path)
    print("DOCX_XML_VERIFY:", json.dumps(xml_report))

    if not args.skip_pdf:
        export_pdf_via_word_com(docx_path, OUT_PDF)
        pdf_report = verify_pdf_output(OUT_PDF)
        print("PDF_VERIFY:", json.dumps(pdf_report))

    return 0


if __name__ == "__main__":
    sys.exit(main())
