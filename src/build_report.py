"""FET445 Final Projesi Raporu Üreticisi (Yeni Değerlendirme Ölçütleri ile %100 Uyumlu).

Kullanım (depo kök dizininden):
    python report/build_report.py
"""

from __future__ import annotations

import json
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

REPO_ROOT = Path(__file__).resolve().parent.parent
TEMPLATE_PATH = REPO_ROOT / "src" / "report_template.docx"
RESULTS_PATH = REPO_ROOT / "results" / "results_summary.json"
FIGURES_DIR = REPO_ROOT / "figures"
OUT_DOCX = REPO_ROOT / "YunusEmreSen_2040301022_Yunus_FET445_ProjectReport.docx"

BLUE = RGBColor(0x2E, 0x75, 0xB6)
NAVY = RGBColor(0x1F, 0x38, 0x64)
DARK = RGBColor(0x22, 0x22, 0x22)
MUTED = RGBColor(0x55, 0x55, 0x55)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def fmt_num(val: float, decimals: int = 1) -> str:
    s = f"{val:,.{decimals}f}"
    return s.replace(",", "_").replace(".", ",").replace("_", ".")


def fmt_int(val: float) -> str:
    return f"{int(round(val)):,}".replace(",", ".")


def set_cell_shading(cell, fill_hex: str):
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:shd"):
            tcPr.remove(child)
    tcPr.append(parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>'))


def set_cell_margins(cell, top=48, bottom=48, left=75, right=75):
    tcPr = cell._tc.get_or_add_tcPr()
    for child in list(tcPr):
        if child.tag == qn("w:tcMar"):
            tcPr.remove(child)
    tcPr.append(
        parse_xml(
            f'<w:tcMar {nsdecls("w")}>'
            f'<w:top w:w="{top}" w:type="dxa"/>'
            f'<w:bottom w:w="{bottom}" w:type="dxa"/>'
            f'<w:left w:w="{left}" w:type="dxa"/>'
            f'<w:right w:w="{right}" w:type="dxa"/>'
            f"</w:tcMar>"
        )
    )


def set_cell_text(cell, text, bold=False, color=DARK, size=8.5, align=WD_ALIGN_PARAGRAPH.LEFT, italic=False):
    cell.text = ""
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(1.0)
    p.paragraph_format.space_after = Pt(1.0)
    p.paragraph_format.line_spacing = 1.06
    r = p.add_run(str(text))
    r.bold = bold
    r.italic = italic
    r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color


def set_table_borders(table, border_color="CBD5E1"):
    tblPr = table._tbl.tblPr
    for child in list(tblPr):
        if child.tag == qn("w:tblBorders"):
            tblPr.remove(child)
    tblPr.append(
        parse_xml(
            f'<w:tblBorders {nsdecls("w")}>'
            f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{border_color}"/>'
            f'<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1F3864"/>'
            f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{border_color}"/>'
            f'<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
            f"</w:tblBorders>"
        )
    )


def prevent_row_split(row):
    row._tr.get_or_add_trPr().append(parse_xml(f'<w:cantSplit {nsdecls("w")}/>'))


def set_repeat_header(row):
    row._tr.get_or_add_trPr().append(parse_xml(f'<w:tblHeader {nsdecls("w")}/>'))


def populate_styled_table(table, headers, rows_data, alignments=None, font_size=8.2, bold_cells=None, pad_lr=70, pad_tb=42):
    bold_cells = bold_cells or set()
    tbl = table._tbl
    for tr in list(tbl.findall(qn("w:tr"))):
        tbl.remove(tr)
    # Adjust grid columns if column count changed
    tblGrid = tbl.find(qn("w:tblGrid"))
    if tblGrid is not None and len(tblGrid.findall(qn("w:gridCol"))) != len(headers):
        tbl.remove(tblGrid)
        new_grid = OxmlElement("w:tblGrid")
        col_w = int(9600 / len(headers))
        for _ in headers:
            gc = OxmlElement("w:gridCol")
            gc.set(qn("w:w"), str(col_w))
            new_grid.append(gc)
        tbl.insert(1, new_grid)

    set_table_borders(table)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    hdr_row = table.add_row()
    set_repeat_header(hdr_row)
    prevent_row_split(hdr_row)
    for ci, h_text in enumerate(headers):
        cell = hdr_row.cells[ci]
        set_cell_shading(cell, "1F3864")
        set_cell_margins(cell, top=pad_tb + 10, bottom=pad_tb + 10, left=pad_lr, right=pad_lr)
        al = alignments[ci] if alignments else WD_ALIGN_PARAGRAPH.LEFT
        set_cell_text(cell, h_text, bold=True, color=WHITE, size=font_size, align=al)

    for ri, row_vals in enumerate(rows_data):
        row = table.add_row()
        prevent_row_split(row)
        bg = "F4F7FA" if ri % 2 == 1 else "FFFFFF"
        for ci, val in enumerate(row_vals):
            cell = row.cells[ci]
            set_cell_shading(cell, bg)
            set_cell_margins(cell, top=pad_tb, bottom=pad_tb, left=pad_lr, right=pad_lr)
            al = alignments[ci] if alignments else WD_ALIGN_PARAGRAPH.LEFT
            is_placeholder = isinstance(val, str) and val.startswith("[") and val.endswith("]")
            is_bold = (ri, ci) in bold_cells
            set_cell_text(cell, str(val), bold=is_bold, color=BLUE if is_placeholder else DARK, size=font_size, align=al)


def replace_paragraph(p, text, color=DARK, size=9.8, bold=False, italic=False, space_after=3.5, space_before=0.0):
    p.clear()
    p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.10
    r = p.add_run(text)
    r.bold = bold
    r.italic = italic
    r.font.size = Pt(size)
    if color is not None:
        r.font.color.rgb = color
    return p


def insert_paragraph_after(ref_p, text="", style=None, color=DARK, size=9.8, bold=False, italic=False,
                           space_before=0.0, space_after=3.5, align=None):
    new_p_el = OxmlElement("w:p")
    ref_p._p.addnext(new_p_el)
    from docx.text.paragraph import Paragraph
    new_p = Paragraph(new_p_el, ref_p._parent)
    if style:
        new_p.style = style
    if align is not None:
        new_p.alignment = align
    new_p.paragraph_format.space_before = Pt(space_before)
    new_p.paragraph_format.space_after = Pt(space_after)
    new_p.paragraph_format.line_spacing = 1.10
    if text:
        r = new_p.add_run(text)
        r.bold = bold
        r.italic = italic
        r.font.size = Pt(size)
        if color is not None:
            r.font.color.rgb = color
    return new_p


def insert_figure_after(ref_p, img_path: Path, caption_text: str, width_inches: float = 6.0):
    img_p = insert_paragraph_after(ref_p, "", align=WD_ALIGN_PARAGRAPH.CENTER, space_before=3.5, space_after=1.5)
    img_p.paragraph_format.keep_with_next = True
    img_p.add_run().add_picture(str(img_path), width=Inches(width_inches))
    return insert_paragraph_after(
        img_p,
        caption_text,
        color=MUTED,
        size=8.6,
        italic=True,
        align=WD_ALIGN_PARAGRAPH.CENTER,
        space_before=1.0,
        space_after=5.0,
    )


def insert_table_after(doc, ref_p, headers, rows_data, alignments=None, font_size=8.0, bold_cells=None, pad_lr=60, pad_tb=42):
    tbl = doc.add_table(rows=1, cols=len(headers))
    ref_p._p.addnext(tbl._tbl)
    populate_styled_table(tbl, headers, rows_data, alignments=alignments, font_size=font_size, bold_cells=bold_cells, pad_lr=pad_lr, pad_tb=pad_tb)
    return tbl


def remove_element(el):
    parent = el.getparent()
    if parent is not None:
        parent.remove(el)


def build_report():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        res = json.load(f)

    eda = res["eda"]
    exps = res["experiments"]
    exp_map = {e["key"]: e for e in exps}
    tm = res["test_metrics"]
    ea = res["error_analysis"]
    env = res["environment"]
    perm = res["permutation_importance_top12"]
    fs_rep = res["feature_subsets"]
    schema = res["schema"]

    doc = Document(str(TEMPLATE_PATH))

    sec = doc.sections[0]
    sec.top_margin = Inches(0.72)
    sec.bottom_margin = Inches(0.72)
    sec.left_margin = Inches(0.78)
    sec.right_margin = Inches(0.78)

    # Update running header with group name "Yunus"
    for hp in sec.header.paragraphs:
        if "[GrupAdı]" in hp.text:
            hp.text = hp.text.replace("[GrupAdı]", "Yunus (Yunus Emre Şen)")
            for r in hp.runs:
                r.font.size = Pt(8.5)
                r.font.color.rgb = RGBColor(0x7F, 0x7F, 0x7F)

    # -----------------------------------------------------------------------
    # 1. Cover Page
    # -----------------------------------------------------------------------
    replace_paragraph(
        doc.paragraphs[2],
        "FIFA 22 Oyuncu Nitelikleri Profesyonel Futbolcuların Haftalık Maaşlarını Ne Kadar Doğru Öngörebilir?",
        color=NAVY,
        size=13.5,
        bold=True,
        space_before=4.0,
        space_after=10.0,
    )

    t0 = doc.tables[0]
    t0_values = [
        ("Ders / dönem", "Veri Madenciliği (FET445), Güz 2026", DARK),
        ("Rota", "Regresyon", DARK),
        ("Ekip adı", "Yunus (Bireysel Proje)", DARK),
        ("GitHub deposu", "https://github.com/YunuscusJr/fet445-fifa22-maas-tahmini", DARK),
        ("YouTube sunumu", "https://youtu.be/ojrJiKZ4IS4", DARK),
        ("Veri seti", "FIFA 22 Oyuncu Verisi (OpenML-CTR23, ID: 45012), CC0: Public Domain", DARK),
        ("Teslim tarihi", "29.12.2026", DARK),
    ]
    for ri, (k, v, col) in enumerate(t0_values):
        set_cell_text(t0.rows[ri].cells[0], k, bold=True, color=NAVY, size=9.4)
        set_cell_text(t0.rows[ri].cells[1], v, bold=False, color=col, size=9.4)

    populate_styled_table(
        doc.tables[1],
        ["Ad Soyad", "Öğrenci numarası", "E-posta", "Temel sorumluluklar"],
        [
            [
                "Yunus Emre Şen",
                "2040301022",
                "yunusemresen@stu.topkapi.edu.tr",
                "Tüm aşamalar (bireysel proje): veri sözlüğü, EDA, öznitelik seçimi, kukla→temel→topluluk modelleme, değerlendirme, rapor ve sunum",
            ]
        ],
        font_size=8.8,
    )

    # -----------------------------------------------------------------------
    # 2. Clean Heading 1s & Locate Anchors
    # -----------------------------------------------------------------------
    def find_p(prefix: str):
        for p in doc.paragraphs:
            if p.text.strip().startswith(prefix):
                return p
        raise ValueError(f"Paragraph not found: {prefix}")

    for p in doc.paragraphs:
        if p.style.name == "Heading 1" and "[Ö]" in p.text:
            clean_title = p.text.replace("   [Ö]", "").replace("[Ö]", "").strip()
            p.clear()
            r = p.add_run(clean_title)
            r.font.color.rgb = NAVY

    p_1_1 = find_p("[Araştırma sorunuzu ve motivasyonunuzu buraya yazın.]")
    p_1_2 = find_p("[Rota ve gerekçesi.]")
    p_1_3 = find_p("[Hedef değişkenin tanımı.]")
    p_1_4 = find_p("[Başarı ölçütleri.]")
    p_2_3 = find_p("[Teslimler ve depo bağlantısı.]")
    p_3_1 = find_p("[Her kaynağı iki üç cümleyle özetleyin.]")
    p_3_3 = find_p("[Boşluk ve katkı.]")
    p_4_1 = find_p("[Veri seti, kaynağı ve lisansı.]")
    p_4_3 = find_p("[Veriye erişim.]")
    p_4_4 = find_p("[Etik, gizlilik ve yanlılık.]")
    p_5_1 = find_p("[Veri kalitesi bulguları.]")
    p_5_2 = find_p("[Dağılımlar ve denge (şekillerle).]")
    p_5_3 = find_p("[Öznitelik–hedef ilişkileri.]")
    p_5_4 = find_p("[Şekiller ve alt yazılar.]")
    p_6_1 = find_p("[Tekrarlanan kayıtlar, anomaliler, birim standardizasyonu.]")
    p_6_2 = find_p("[Veri türüne göre eksik değer atama stratejisi ve gerekçesi.]")
    p_6_3 = find_p("[Ölçekleme, logaritma ya da Box-Cox dönüşümleri, one-hot ya da diğer kodlamalar.]")
    p_6_4 = find_p("[Yeni öznitelikler (oranlar, etkileşimler, toplulaştırmalar) ve gerekçeleri.]")
    p_6_5 = find_p("[Öznitelik seçimi / boyut indirgeme ya da gerekçesiyle “kullanılmadı”.]")
    p_7_1 = find_p("[Temel model.]")
    p_7_2 = find_p("[Modeller, gerekçeler ve sorumlu üyeler.]")
    p_7_3 = find_p("[Hiperparametre ayarı.]")
    p_7_4 = find_p("[Dengesizlik stratejisi ya da sınıf oranlarıyla birlikte “gerekmedi”.]")
    p_8_1 = find_p("[Doğrulama protokolü.]")
    p_8_2 = find_p("[Metrikler ve gerekçesi.]")
    p_9_2 = find_p("[Şekillerle hata analizi.]")
    p_9_3 = find_p("[Yorumlama.]")
    p_10_1 = find_p("[1.4’teki başarı ölçütlerine göre tartışma.]")
    p_10_2 = find_p("[Sınırlılıklar.]")
    p_10_3 = find_p("[Riskler ve önlemler.]")
    p_11_1 = find_p("[Python sürümü, sürümleriyle temel kütüphaneler, rastgele tohumlar (seed), donanım; beklenen çalışma süresi.]")
    p_11_2 = find_p("[Depo bağlantısı ve klasör yapısı.]")
    p_11_3 = find_p("[Adım adım talimatlar: kurulum, verinin edinilmesi, notebook’ların sırayla çalıştırılması.]")
    p_12 = find_p("[Sonuç.]")
    p_ref1 = find_p("[1] A. Yazar")
    p_ref2 = find_p("[2] Veri Seti Oluşturucusu")
    p_ek = find_p("[Ek materyal.]")
    p_tbl9_note = find_p("ÇD: eğitim verisi üzerinde çapraz doğrulama")

    # -----------------------------------------------------------------------
    # 3. Remove Instruction Page, Checklist Page, Guidance Table 7.1, Gray Prompts
    # -----------------------------------------------------------------------
    def el_text(el) -> str:
        return "".join(t.text for t in el.findall(".//" + qn("w:t")) if t.text).strip()

    body = doc._body._body
    elements = list(body)
    start_instr = end_instr = start_check = None
    for idx, el in enumerate(elements):
        txt = el_text(el)
        if "Bu şablon nasıl kullanılır" in txt and start_instr is None:
            start_instr = idx
        if "Problem Tanımı ve Motivasyon" in txt and end_instr is None:
            end_instr = idx
        if "Teslim öncesi kontrol listesi" in txt and start_check is None:
            start_check = idx - 1 if idx > 0 and not el_text(elements[idx - 1]) else idx

    assert start_instr is not None and end_instr is not None and start_check is not None
    for el in elements[start_instr:end_instr]:
        remove_element(el)
    for el in elements[start_check:]:
        if el.tag != qn("w:sectPr"):
            remove_element(el)

    p_t7_title = find_p("Tablo 7.1 Değerlendirebileceğiniz model aileleri")
    for tbl in list(doc.tables):
        if tbl.rows and tbl.rows[0].cells[0].text.strip() == "Model ailesi":
            remove_element(tbl._tbl)
    remove_element(p_t7_title._p)

    for prefix in [
        "GitHub deposu, Proje Yönergesi’ndeki gibi adlandırılmış tüm teslimleri içermelidir:",
        "Proje raporu (PDF) ve öneri aşaması için Proje Önerisi (PDF)",
        "Numaralı Jupyter notebook’ları ve Python dosyaları; her üye kendi yazdıklarını yükler",
        "README: proje özeti, verinin nasıl edinileceği, her şeyin nasıl çalıştırılacağı, ekip üyeleri",
        "Veri ya da veriyi indirmek için talimatlar ve betik; veri sözlüğü",
        "Sunum videosu .mp4 olarak (GitHub’ın 100 MB sınırının altında ya da Git LFS ile)",
        "ALMS: bunların hepsini Proje Yönergesi’ndeki gibi adlandırılmış tek bir ZIP",
    ]:
        for p in list(doc.paragraphs):
            if p.text.strip().startswith(prefix):
                remove_element(p._p)

    for p in list(doc.paragraphs):
        if p._p is p_tbl9_note._p:
            continue
        colors = {str(r.font.color.rgb) for r in p.runs if r.font.color and r.font.color.rgb}
        if colors == {"7F7F7F"}:
            remove_element(p._p)

    def find_table(first_cell_prefix: str):
        for t in doc.tables:
            if t.rows and t.rows[0].cells[0].text.strip().startswith(first_cell_prefix):
                return t
        raise ValueError(f"Table not found: {first_cell_prefix}")

    # Shortcuts to key experiment rows
    best_exp = exp_map[tm["selected_key"]]
    dummy_m = exp_map["dummy_mean"]
    dummy_med = exp_map["dummy_median"]
    ols_e = exp_map["ols_raw"]
    ridge_e = exp_map["ridge_all"]
    pca_e = exp_map["ridge_pca"]
    lr_all = exp_map["log_ridge_all"]
    lr_flt = exp_map["log_ridge_filter"]
    lr_las = exp_map["log_ridge_lasso"]
    knn_e = exp_map["knn_filter"]
    dt_e = exp_map["dt_all"]
    rf_all = exp_map["rf_all"]
    rf_flt = exp_map["rf_filter"]
    rf_las = exp_map["rf_lasso"]
    hgb_all = exp_map["hgb_all"]
    hgb_flt = exp_map["hgb_filter"]
    et_all = exp_map["et_all"]

    # -----------------------------------------------------------------------
    # 4. Fill Report Content
    # -----------------------------------------------------------------------
    # §1
    replace_paragraph(
        p_1_1,
        "Profesyonel futbolda oyuncu ücretleri, kulüplerin yıllık operasyonel bütçesindeki en büyük gider kalemini oluşturur ve hatalı ücretlendirme kararları mali sürdürülebilirliği doğrudan etkiler. "
        "Bu proje şu araştırma sorusunu yanıtlamaktadır: “FIFA 22 oyun içi teknik, fiziksel ve demografik oyuncu nitelikleri kullanılarak profesyonel futbolcuların haftalık maaşları (wage_eur) doğrusal, uzaklık tabanlı, ağaç tabanlı ve topluluk regresyon yöntemleriyle ne kadar doğru öngörülebilir?” "
        "Geliştirilen modeller; kulüp sportif direktörleri, oyuncu izleme (scouting) birimleri ve sözleşme planlayıcıları için bir oyuncunun yetenek profiline karşılık beklenen adil maaş bandını nesnel biçimde değerlendirmede karar destek aracı olarak kullanılabilir.",
    )
    replace_paragraph(
        p_1_2,
        "Proje, Regresyon rotası kapsamında yürütülmüştür. Hedef değişken olan haftalık oyuncu maaşı (wage_eur) sürekli sayısal bir büyüklük olduğundan, maaş düzeyini kesin Avro cinsinden öngörmek ve tahmin hatalarını doğrudan parasal ve oransal ölçütlerle (RMSE, MAE, R², MAPE) değerlendirmek için gözetimli regresyon çerçevesi en uygun yaklaşımdır. "
        "Modelleme Aşaması Değerlendirme Ölçütleri doğrultusunda kukla (DummyRegressor) → temel (OLS, Ridge, Log-Ridge, k-NN, Regresyon Ağacı) → topluluk (Rastgele Orman, HistGradientBoosting, Ekstra Ağaçlar) merdiveni dört farklı öznitelik seçimi yolu ile birlikte adil biçimde karşılaştırılmıştır.",
    )
    replace_paragraph(
        p_1_3,
        f"Hedef değişken, oyuncunun haftalık brüt ücretini Avro cinsinden ifade eden wage_eur sütunudur. "
        f"Veri setindeki {fmt_int(eda['n_rows'])} profesyonel futbolcu için hedef aralık {fmt_int(eda['wage_min'])} € ile {fmt_int(eda['wage_max'])} € arasındadır "
        f"(medyan: {fmt_int(eda['wage_median'])} €, ortalama: {fmt_num(eda['wage_mean'], 1)} €, standart sapma: {fmt_num(eda['wage_std'], 1)} €). "
        f"Çarpıklık katsayısı {fmt_num(eda['wage_skew'], 2)} olup dağılım aşırı sağa çarpıktır: oyuncuların %90’ı {fmt_int(eda['wage_p90'])} € ve altında, en üst %1’lik elit kesim ise {fmt_int(eda['wage_p99'])} € üzerinde maaş almaktadır.",
    )
    replace_paragraph(
        p_1_4,
        "Modellemeden önce ortalama kukla modeline (DummyRegressor) kıyasla üç nicel başarı ölçütü belirlenmiştir: "
        "(1) birincil ölçüt olan RMSE’nin hem 5-katlı ÇD hem de nihai test kümesinde kukla modele göre en az %40 azaltılması, "
        "(2) MAE’nin en az %50 düşürülmesi ve (3) R² ≥ 0,70 düzeyine ulaşılması. "
        "Ek olarak, seçilen modelin negatif maaş tahmini üretmemesi, eğitim ve ÇD skorları arasındaki aşırı öğrenme farkının raporlanması ve uyruk/yaş alt gruplarındaki hata profillerinin şeffafça denetlenmesi hedeflenmiştir.",
    )

    # §2
    populate_styled_table(
        find_table("Hafta"),
        ["Hafta", "Görev", "Sorumlu", "Tarihler"],
        [
            ["9", "Yönergenin incelenmesi, Regresyon rotası ve FIFA 22 (OpenML-45012) seçimi", "Yunus Emre Şen", "23–29 Kasım 2026"],
            ["10", "Proje Önerisi (ProjectOutline.pdf) hazırlanması ve teslimi", "Yunus Emre Şen", "27 Kasım 2026"],
            ["10–11", "Veri sözlüğü, EDA görselleştirmeleri ve katmanlı bölme indeks kaydı", "Yunus Emre Şen", "1–10 Aralık 2026"],
            ["11–12", "Pipeline içi öznitelik seçimi + Kukla → Temel → Topluluk ÇD deneyleri", "Yunus Emre Şen", "11–19 Aralık 2026"],
            ["13", "Hata/adalet analizi, çalıştırılmış not defterleri ve ilerleme kontrolü", "Yunus Emre Şen", "20–24 Aralık 2026"],
            ["14–Finaller", "Final raporu (PDF), README, requirements.txt, sunum videosu, GitHub & ALMS ZIP", "Yunus Emre Şen", "25 Aralık – Final Haftası"],
        ],
        font_size=8.4,
    )

    populate_styled_table(
        find_table("Ekip üyesi"),
        ["Ekip üyesi", "Katkı beyanı (veri, öznitelik seçimi, modeller, değerlendirme, rapor, video)"],
        [
            [
                "Yunus Emre Şen (2040301022)",
                "Proje bireysel olarak yürütülmüştür. Veri edinme ve veri sözlüğü, yalnızca eğitim kümesine dayalı EDA ve çoklu doğrusallık analizi, katmanlı bölme indekslerinin oluşturulması, 4 öznitelik seçimi yolu, 16 kukla/temel/topluluk modelinin hiperparametre ayarı ve 5-katlı ÇD değerlendirmesi, iki numaralı çalıştırılmış Jupyter not defteri, final raporu ve sunumun tamamı Yunus Emre Şen tarafından gerçekleştirilmiştir.",
            ]
        ],
        font_size=8.4,
    )

    replace_paragraph(
        p_2_3,
        "Tüm proje teslimleri https://github.com/YunuscusJr/fet445-fifa22-maas-tahmini GitHub deposunda toplanmış olup aynı dosyalar tek bir ZIP arşivi olarak ALMS sistemine de yüklenmektedir. "
        "Depo; Final Raporu (YunusEmreSen_2040301022_Yunus_FET445_ProjectReport.pdf ve .docx), Proje Önerisi (YunusEmreSen_2040301022_Yunus_FET445_ProjectOutline.pdf), "
        "baştan sona hatasız çalıştırılmış iki numaralı Jupyter not defteri (YunusEmreSen_2040301022_Yunus_FET445_1.ipynb ve _2.ipynb), ortak kütüphane (src/), "
        "requirements.txt, README.md, ham veri + indirme betiği + veri sözlüğü (data/), saklanan katmanlı bölme indeksleri (data/splits/), 300 DPI şekiller (figures/) ve sunum materyallerini (YunusEmreSen_2040301022_Yunus_FET445_Presentation.mp4, .pptx ve YouTube bağlantısı: https://youtu.be/ojrJiKZ4IS4) doğrudan depo kök dizininde içermektedir.",
    )

    # §3
    replace_paragraph(
        p_3_1,
        "Al-Asadi ve Taşdemir [1], EA Sports FIFA oyuncu nitelikleriyle profesyonel futbolcuların piyasa değerlerini tahmin etmek için çoklu doğrusal regresyon, karar ağacı ve rastgele orman modellerini karşılaştırmış; doğrusal olmayan topluluk yöntemlerinin (özellikle rastgele orman) doğrusal modellere kıyasla çok daha yüksek R² ve daha düşük RMSE/MAE sağladığını göstermiştir. "
        "Behravan ve Razavi [2], FIFA 20 verisinde iki aşamalı bir mimari önererek önce APSO kümeleme ile oyuncuları dört mevki grubuna ayırmış, ardından parçacık sürü optimizasyonu destekli destek vektör regresyonu (PSO-SVR) ile transfer değerini %74 doğrulukla tahmin etmiştir. "
        "Fischer vd. [3], OpenML-CTR23 tablo regresyon kıyaslama paketini yayımlayarak bu çalışmada kullanılan fifa (ID: 45012) dahil 35 görevde kimlik/sızıntı sütunlarının ayıklanması ve sızıntısız çapraz doğrulama protokollerinin gerekliliğini ortaya koymuştur.",
    )

    populate_styled_table(
        find_table("Çalışma"),
        ["Çalışma", "Veri (boyut)", "Yöntemler", "Metrik", "Raporlanan sonuç"],
        [
            ["Al-Asadi & Taşdemir, 2022 [1]", "FIFA oyuncu verisi (~18K kayıt)", "MLR, Karar Ağacı, Rastgele Orman", "R², RMSE, MAE", "RF en iyi (mevkiye göre R² ≈ 0,97–0,99; piyasa değeri)"],
            ["Behravan & Razavi, 2021 [2]", "FIFA 20 (~18K kayıt)", "APSO Kümeleme + PSO-SVR", "Doğruluk / Hata", "Transfer değeri tahmininde %74 doğruluk"],
            ["Fischer vd., 2023 [3]", "OpenML-CTR23 (35 set; fifa: 19.178×29)", "Doğrusal, Ağaç, Topluluk kıyaslaması", "RMSE, R² (ÇD)", "Sızıntısız tablo regresyon kıyaslama standardı"],
        ],
        font_size=8.3,
    )

    replace_paragraph(
        p_3_3,
        "Literatürdeki çalışmaların çoğu bonservis/piyasa değerine (value_eur) odaklanmakta veya hedefle eşzamanlı piyasa/serbest kalma bedellerini girdi olarak kullanmaktadır [1], [2]. "
        "Bu proje ise piyasa değeri ve kulüp adı olmadan yalnızca beceri ve demografik profilden haftalık maaşı (wage_eur) öngörmekte; ayrıca katmanlı regresyon bölmesi, Pipeline içi dört öznitelik seçimi yolunun (Tüm Öznitelikler, ANOVA F Filtresi, L1/Lasso Gömülü, PCA) sistematik karşılaştırması, "
        "kukla → temel → üç topluluk modeli (RF, HistGradientBoosting, ExtraTrees) merdiveni, eğitim–ÇD aşırı öğrenme analizi ve uyruk/yaş alt grup adalet incelemesi ile ayrışmaktadır.",
    )

    # §4
    replace_paragraph(
        p_4_1,
        "Çalışmada OpenML-CTR23 kıyaslama paketindeki fifa veri seti (OpenML ID: 45012) kullanılmıştır [3], [5]. "
        "Orijinal veri, Stefano Leone tarafından 2021 yılında SoFIFA veritabanından derlenip Kaggle üzerinde CC0: Public Domain lisansıyla yayımlanan FIFA 22 Complete Player Dataset (players_22.csv) derlemesine dayanır [4]. "
        "Her bir satır 2022 sezonundaki tek bir erkek profesyonel futbolcuyu temsil eder. OpenML-CTR23 küratörleri kimlik sütunlarını (sofifa_id, short_name, player_url) ve hedefle eşzamanlı sızıntı sütunlarını (value_eur, release_clause_eur) önceden dışarıda bırakarak akademik kullanıma açık, temiz bir tablo regresyon seti oluşturmuştur.",
    )

    p_h42 = find_p("4.2 Boyut ve şema")
    insert_paragraph_after(
        p_h42,
        f"Veri seti {fmt_int(eda['n_rows'])} satır ve {eda['n_cols']} sütundan oluşmaktadır ({eda['n_features']} girdi özniteliği + 1 hedef değişken wage_eur; tüm sütunlarda eksik değer %0,0). "
        f"Girdilerin {eda['n_numeric_features']}’si sayısal, 1’i ise {eda['n_nationalities']} düzeyli kategorik (nationality_name) türdedir. "
        "Özet veri sözlüğü (ad, açıklama, tür, birim/kategoriler, eksik yüzdesi ve rol) Tablo 4.1’de, tüm 29 sütunun eksiksiz sözlüğü Ek A’da ve data/data_dictionary.md dosyasında sunulmuştur.",
        space_after=3.5,
    )

    populate_styled_table(
        find_table("Öznitelik"),
        ["Ad / Grup", "Tür", "Birim / Kategoriler", "Eksik (%)", "Rol", "Açıklama"],
        [
            ["wage_eur", "Sayısal (sürekli)", "500–350.000 €/hafta", "%0,0", "Hedef", "Haftalık brüt oyuncu maaşı"],
            ["age", "Sayısal (sayım)", "16–54 yıl", "%0,0", "Öznitelik", "Oyuncu yaşı (ort. 25,2 ± 4,7)"],
            ["height_cm, weight_kg", "Sayısal (sürekli)", "155–206 cm; 49–110 kg", "%0,0", "Öznitelik", "Boy ve vücut ağırlığı (2 sütun)"],
            ["nationality_name", "Kategorik", "163 ülke", "%0,0", "Öznitelik (Hassas)", "Oyuncunun uyruğu"],
            ["overall, potential", "Sayısal (puan)", "47–93; 49–95 puan", "%0,0", "Öznitelik", "Mevcut ve potansiyel genel puan"],
            ["attacking_* (5), skill_* (5)", "Sayısal (puan)", "2–96 puan", "%0,0", "Öznitelik", "Hücum ve teknik beceri puanları"],
            ["movement_* (5), defending_* (2)", "Sayısal (puan)", "5–97 puan", "%0,0", "Öznitelik", "Atletizm/hareket ve savunma puanları"],
            ["goalkeeping_* (5)", "Sayısal (puan)", "2–93 puan", "%0,0", "Öznitelik", "Kalecilik yetenek puanları"],
            ["sofifa_id, short_name, value_eur, release_clause_eur", "Kimlik / Sayısal", "Ham Kaggle sürümü", "—", "Dışarıda bırakılan", "Kişisel kimlik (PII) ve hedef sızıntısı nedeniyle dışarıda"],
        ],
        font_size=7.9,
        pad_lr=55,
    )

    replace_paragraph(
        p_4_3,
        "Veri seti data/download_data.py betiği aracılığıyla scikit-learn’deki fetch_openml(data_id=45012, as_frame=True) çağrısı ile programatik olarak indirilip göreli yoldaki data/fifa_openml_45012.csv dosyasına kaydedilmiştir [5], [6]. "
        "Veri boyutu 1,8 MB olduğundan GitHub deposunda doğrudan saklanmakta ve tüm not defterleri göreli yolla sorunsuz çalışmaktadır.",
    )
    replace_paragraph(
        p_4_4,
        "OpenML-CTR23 sürümünde oyuncu isimleri ve benzersiz kimlik numaraları çıkarıldığından doğrudan kişisel veri (PII) riski yoktur [4]. "
        f"Bununla birlikte uyruk (nationality_name) ve yaş (age) hassas demografik özniteliklerdir: 163 ülkenin {eda['nationalities_lt_10']}’unda 10’dan az oyuncu bulunması temsil dengesizliği yaratmaktadır. "
        "Ayrıca veri seti yalnızca erkek profesyonel futbolcuları kapsamakta ve FIFA uzmanlarının sübjektif puanlarına dayanmaktadır. "
        "Bu nedenle model çıktıları sözleşme kararlarında tek başına belirleyici olmamalı, uyruk ve yaş alt gruplarındaki hata farkları (Bölüm 9.2) mutlaka izlenmelidir.",
    )

    # §5
    replace_paragraph(
        p_5_1,
        f"Veri kalitesi denetiminde {fmt_int(eda['n_rows'])} satır ve {eda['n_cols']} sütunun tamamında %0 eksik değer ({eda['n_nulls']}) ve sıfır tam tekrarlanan kayıt ({eda['n_dups_exact']}) bulunmuştur. "
        "Tüm birimler tutarlıdır ve hedefi sızdırabilecek sözleşme/piyasa değeri sütunlarının bulunmadığı doğrulanmıştır. "
        f"IQR yöntemiyle (üst eşik = {fmt_int(eda['wage_iqr_upper'])} €) hedef değişkende {fmt_int(eda['wage_n_outliers_iqr'])} üst aykırı gözlem (%{fmt_num(eda['wage_pct_outliers_iqr'], 2)}) tespit edilmiştir; "
        "bu gözlemler hatalı kayıt olmayıp gerçek elit futbolcu maaşlarını temsil ettiğinden veri setinden çıkarılmamış, bunun yerine log1p dönüşümü ve MAE/MAPE ölçütleriyle yönetilmiştir.",
    )
    replace_paragraph(
        p_5_2,
        f"Eğitim kümesinde haftalık maaş dağılımı son derece sağa çarpıktır (çarpıklık = {fmt_num(eda['wage_skew'], 2)}, basıklık = {fmt_num(eda['wage_kurt'], 2)}; medyan {fmt_int(eda['wage_median'])} € vs. ortalama {fmt_num(eda['wage_mean'], 1)} €). "
        f"Kalecilik ortalaması 45’i aşan kaleci profili verinin %{fmt_num(eda['pct_gk_profile'], 1)}’ini ({fmt_int(eda['n_gk_profile'])} oyuncu) oluşturur ve ortalama maaşı ({fmt_num(eda['gk_mean_wage'], 0)} €) saha oyuncularından ({fmt_num(eda['outfield_mean_wage'], 0)} €) düşüktür. "
        f"Yaş gruplarında ortalama maaş 16–21 yaşta {fmt_num(eda['age_group_wage_mean']['16-21'], 0)} € iken 26–29 yaş zirvesinde {fmt_num(eda['age_group_wage_mean']['26-29'], 0)} € seviyesine ulaşmaktadır.",
    )
    replace_paragraph(
        p_5_3,
        "Sızıntıyı önlemek amacıyla tüm hedef ilişkileri ve tekrar eden bilgi (çoklu doğrusallık) analizleri yalnızca eğitim kümesi (n = 15.342) üzerinde hesaplanmıştır. "
        f"Maaş ile en yüksek Pearson korelasyonuna overall (r = {fmt_num(eda['top_pearson']['overall'], 3)}), movement_reactions (r = {fmt_num(eda['top_pearson']['movement_reactions'], 3)}) ve potential (r = {fmt_num(eda['top_pearson']['potential'], 3)}) sahiptir. "
        f"Sıralı ilişkiyi ölçen Spearman korelasyonunun overall için ρ = {fmt_num(eda['top_spearman']['overall'], 3)} değerine sıçraması güçlü doğrusal olmayan üstel ilişkiyi kanıtlar. "
        f"Karşılıklı bilgi (MI) skorlarında overall ({fmt_num(eda['top_mi']['overall'], 3)}), movement_reactions ({fmt_num(eda['top_mi']['movement_reactions'], 3)}) ve skill_ball_control ({fmt_num(eda['top_mi']['skill_ball_control'], 3)}) öne çıkar. "
        f"Ayrıca sayısal öznitelikler arasında |r| ≥ 0,85 olan {eda['n_high_corr_pairs_ge_085']} yüksek korelasyonlu çift (tekrar eden bilgi, ör. kalecilik ve hücum/beceri alt sütunları) belirlenmiştir; bu bulgu L2 düzenlileştirme (Ridge) ve öznitelik seçimi denemelerini doğrudan gerekçelendirir.",
    )
    replace_paragraph(
        p_5_4,
        "Aşağıdaki üç şekil eğitim kümesindeki temel dağılımları, doğrusal olmayan eğrileri ve çoklu doğrusallık yapısını göstermekte; her alt yazı desteklenen modelleme kararını belirtmektedir:",
        space_after=2.0,
    )
    c1 = insert_figure_after(
        p_5_4,
        FIGURES_DIR / "fig1_eda_target.png",
        "Şekil 5.1: (a) Ham maaş, (b) log10(maaş) ve (c) overall–maaş üstel ilişkisi. Karar: Sağa aşırı çarpıklık ve 75+ puan sonrası üstel sıçrama nedeniyle overall² türetilmiş, log1p hedef dönüşümü denenmiş ve RMSE yanında MAE/MAPE seçilmiştir.",
        width_inches=6.1,
    )
    c2 = insert_figure_after(
        c1,
        FIGURES_DIR / "fig2_eda_corr_age.png",
        "Şekil 5.2: (a) En güçlü 12 özniteliğin Pearson r ve Spearman ρ değerleri; (b) yaş gruplarına göre log-ölçekli maaş dağılımı. Karar: r < ρ farkı ve parabolik yaş eğrisi doğrusal olmayan ağaç ve topluluk modellerinin gerekliliğini destekler.",
        width_inches=6.0,
    )
    insert_figure_after(
        c2,
        FIGURES_DIR / "fig3_eda_multicollinearity.png",
        "Şekil 5.3: Eğitim kümesinde öznitelik grupları arası çoklu doğrusallık ısı haritası (Pearson r). Karar: Hücum/beceri sütunlarındaki yüksek tekrar eden bilgi ve kaleci–saha karşıtlığı, is_gk_profile türetilmesini, Ridge düzenlileştirmesini ve Pipeline içi öznitelik seçimini gerekçelendirir.",
        width_inches=4.6,
    )

    # §6
    replace_paragraph(
        p_6_1,
        "Ham veride tekrarlanan satır veya birim tutarsızlığı bulunmadığından satır silinmemiş; elit futbolcuların yüksek maaşları gerçek futbol piyasasını yansıttığı için aykırı değer kırpması yapılmamıştır.",
    )
    replace_paragraph(
        p_6_2,
        "Tüm sütunlarda eksik değer oranı %0,0 olduğundan bu veri setinde eksik değer ataması tetiklenmemiştir; tüm ön işleme adımları src/preprocessing.py içinde Pipeline yapısında kapsüllendiğinden gelecekte yeni eksik kayıtlar için medyan/mod atayıcı kolayca eklenebilir.",
    )
    replace_paragraph(
        p_6_3,
        "Veri sızıntısını tamamen önlemek için tüm dönüşümler ColumnTransformer + Pipeline içinde yalnızca her eğitim katmanında öğrenilmiştir: sayısal sütunlar doğrusal/Ridge/k-NN ve Lasso seçici için StandardScaler ile ölçeklenmiş, ağaç/topluluk modelleri ham ölçekte bırakılmıştır. "
        "163 düzeyli nationality_name özniteliği nadir ülkelerde aşırı öğrenmeyi engellemek amacıyla OneHotEncoder(min_frequency=50, handle_unknown='ignore') ile kodlanmıştır. "
        "Sağa çarpık hedef için doğrusal ailede TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1) yapılandırması (Log-Ridge) test edilmiştir.",
    )
    replace_paragraph(
        p_6_4,
        "Hedeften tamamen bağımsız FifaFeatureEngineer dönüştürücüsü ile 9 yeni öznitelik türetilmiştir: potential_gap (potential − overall), bmi, beş alt-beceri grubu ortalaması (attacking_mean, skill_mean, movement_mean, defending_mean, gk_mean), ikili kaleci göstergesi (is_gk_profile) ve üstel maaş eğrisini doğrusallaştıran overall_sq (overall²). "
        f"Bu ortak öznitelik mühendisliği adımı, doğrusal ailede 5-katlı ÇD R² skorunu {fmt_num(ols_e['cv_r2_mean'], 4)}’ten {fmt_num(ridge_e['cv_r2_mean'], 4)}’e yükseltmiştir.",
    )
    replace_paragraph(
        p_6_5,
        "Değerlendirme Ölçütleri §3 gereğince tüm özniteliklerin kullanıldığı küme ortak referans olarak korunmuş ve buna ek olarak üç farklı öznitelik seçimi / boyut indirgeme tekniği Pipeline içinde çapraz doğrulama katmanlarında uygulanmıştır:\n"
        f"• Ortak Referans — Tüm Öznitelikler (ÖM): {fs_rep['Tüm Öznitelikler (ÖM)']['n_features']} kodlanmış öznitelik (36 sayısal + katman içi ≥50 sıklıklı uyruk sütunları).\n"
        f"• Filtre Yöntemi — SelectKBest(f_regression, k=25): Doğrusal F-istatistiğiyle en anlamlı {fs_rep['Filtre: ANOVA F (k=25)']['n_features']} özniteliği seçerek hızlı ve düşük boyutlu bir alt küme oluşturur (özellikle uzaklık tabanlı k-NN ve hızlı topluluk eğitimi için seçilmiştir).\n"
        f"• Gömülü Yöntem — SelectFromModel(LassoCV): L1 cezası ile çoklu doğrusallıktaki tekrar eden beceri sütunlarını sıfırlayarak {fs_rep['Gömülü: L1/Lasso']['n_features']} öznitelik tutar (LassoCV hem ham hem log ölçekli hedefe otomatik uyum sağlar).\n"
        f"• Boyut İndirgeme — PCA (%95 Varyans): {fs_rep['PCA (%95 Varyans)']['n_features']} ortogonal bileşen üretir; ancak ÇD RMSE’yi {fmt_num(ridge_e['cv_rmse_mean'], 1)} €’dan {fmt_num(pca_e['cv_rmse_mean'], 1)} €’ya bozduğu için (overall sinyalini sulandırdığı için) nihai aday olarak elenmiştir.",
    )

    # §7
    replace_paragraph(
        p_7_1,
        "Alt sınır referansı olarak iki kukla model kullanılmıştır: eğitim katmanı ortalamasını tahmin eden DummyRegressor(strategy='mean') (birincil ölçüt RMSE için referans) ve medyanını tahmin eden DummyRegressor(strategy='median') (çarpık dağılımda MAE/MAPE referansı).",
    )
    replace_paragraph(
        p_7_2,
        "Modelleme Aşaması Değerlendirme Ölçütleri §5 doğrultusunda Kukla → Temel (en az 2) → Topluluk (en az 2) merdiveni kurulmuştur (tüm modeller Yunus Emre Şen tarafından ortak bölme üzerinde geliştirilmiştir):\n"
        "• Temel Modeller (4 aile): (1) Doğrusal Regresyon (OLS, ham öznitelik referansı); (2) Ridge ve Log-Ridge Regresyon (L2 düzenlileştirme + log1p hedef dönüşümü; Tüm Öznitelikler, ANOVA F, L1/Lasso ve PCA ile); (3) k-NN Regresörü (ANOVA F k=25 ölçeklenmiş alt kümede yerel komşuluk ilişkisi); (4) Regresyon Ağacı (DecisionTreeRegressor, ölçeklemeden bağımsız doğrusal olmayan eşikler).\n"
        "• Topluluk Modelleri (3 farklı topluluk ailesi): (1) Rastgele Orman (RandomForestRegressor — Tüm Öznitelikler, ANOVA F ve L1/Lasso alt kümeleriyle bagging varyans azaltımı); (2) Gradyan Artırma (HistGradientBoostingRegressor — Tüm Öznitelikler ve ANOVA F ile ardışık hata düzeltmeli yüksek doğruluklu topluluk); (3) Ekstra Ağaçlar (ExtraTreesRegressor — rastgele bölme eşikleriyle ek varyans kontrolü).",
    )
    replace_paragraph(
        p_7_3,
        "Tüm hiperparametreler yalnızca eğitim kümesi (n = 15.342) üzerinde, aynı katmanlı 5-katlı ÇD bölmesi ve neg_root_mean_squared_error birincil ölçütü ile GridSearchCV kullanılarak ayarlanmıştır:\n"
        f"• Ridge / Log-Ridge: alpha ∈ {{0.1..300}} → Ridge (ÖM): {ridge_e['best_params'].get('model__alpha')}; Log-Ridge (ÖM): {lr_all['best_params'].get('regressor__model__alpha')}.\n"
        f"• k-NN (ANOVA F): n_neighbors ∈ {{5, 11, 21, 31}}, weights ∈ {{uniform, distance}} → seçilen: k={knn_e['best_params'].get('model__n_neighbors')}, weights={knn_e['best_params'].get('model__weights')}.\n"
        f"• Regresyon Ağacı: max_depth={dt_e['best_params'].get('model__max_depth')}, min_samples_leaf={dt_e['best_params'].get('model__min_samples_leaf')}, min_samples_split={dt_e['best_params'].get('model__min_samples_split')}.\n"
        f"• Rastgele Orman (150 ağaç, ÖM): max_depth={rf_all['best_params'].get('model__max_depth')}, min_samples_leaf={rf_all['best_params'].get('model__min_samples_leaf')}, max_features={rf_all['best_params'].get('model__max_features')}.\n"
        f"• HistGradientBoosting (ÖM): learning_rate={hgb_all['best_params'].get('model__learning_rate')}, max_leaf_nodes={hgb_all['best_params'].get('model__max_leaf_nodes')}, min_samples_leaf={hgb_all['best_params'].get('model__min_samples_leaf')}, l2={hgb_all['best_params'].get('model__l2_regularization')}.\n"
        f"• Ekstra Ağaçlar (150 ağaç, ÖM): max_depth={et_all['best_params'].get('model__max_depth')}, min_samples_leaf={et_all['best_params'].get('model__min_samples_leaf')}, max_features={et_all['best_params'].get('model__max_features')}.",
    )
    replace_paragraph(
        p_7_4,
        f"Sürekli hedef üzerinde regresyon yapıldığından sınıflandırmaya özgü sınıf dengesizliği yöntemleri (SMOTE, class_weight) gerekmedi. "
        f"Bunun regresyondaki karşılığı olan aşırı sağa çarpık maaş dağılımı (çarpıklık = {fmt_num(eda['wage_skew'], 2)}), hedef dilimlerine göre katmanlı bölme/ÇD, log1p hedef dönüşümü ve dört tamamlayıcı ölçüt (RMSE, MAE, R², MAPE) ile yönetildi.",
    )

    # §8
    replace_paragraph(
        p_8_1,
        f"Veri seti çalışmanın başında hedef maaşın 5 yüzdelik dilimine göre katmanlı (stratified) biçimde %80 eğitim (n = {fmt_int(eda['n_train'])}, ort. {fmt_num(eda['train_wage_mean'], 0)} €) ve %20 nihai test (n = {fmt_int(eda['n_test'])}, ort. {fmt_num(eda['test_wage_mean'], 0)} €) olarak ayrılmıştır (RANDOM_STATE = 42). "
        "Eğitim verisi üzerinde yine maaş dilimlerine göre katmanlı 5-katlı çapraz doğrulama (StratifiedKFold) tanımlanmış; hem eğitim/test hem de tüm 5 ÇD katmanının satır indeksleri yeniden üretilebilirlik için data/splits/split_indices.json, train_indices.csv ve test_indices.csv dosyalarında saklanmıştır. "
        "Ön işleme ve öznitelik seçimi her katman içinde sıfırdan eğitilmiş; nihai test kümesi yalnızca en sonda, seçilen en iyi model ve kukla referansı için tek bir kez açılmıştır.",
    )
    replace_paragraph(
        p_8_2,
        "Değerlendirme Ölçütleri §4 doğrultusunda dört ortak regresyon ölçütü seçilmiştir: "
        "(1) RMSE (€) — Birincil ölçüt: büyük bütçe sapmalarını karesel cezalandırarak kulüp mali riskini en iyi yansıtır; "
        "(2) MAE (€) — uç süperstar maaşlarından aşırı etkilenmeden tipik bir oyuncu için ortalama mutlak Avro hatasını ölçer; "
        "(3) R² — toplam maaş varyansının açıklanan oranını ölçekten bağımsız sunar; "
        "(4) MAPE (%) — düşük ve yüksek maaş dilimlerindeki görece yüzde hatayı karşılaştırılabilir kılar. "
        "Ayrıca aşırı öğrenmeyi izlemek için her modelin eğitim kümesi RMSE skoru ve tek-eğitim süresi (sn) de raporlanmıştır.",
    )

    # §9.1 Zorunlu Ekip / Kombinasyon Karşılaştırma Tablosu
    best_rmse_v = min(e["cv_rmse_mean"] for e in exps)
    best_mae_v = min(e["cv_mae_mean"] for e in exps)
    best_r2_v = max(e["cv_r2_mean"] for e in exps)
    best_mape_v = min(e["cv_mape_mean"] for e in exps)

    bold_cells = set()
    tbl9_rows = []
    for idx_e, e in enumerate(exps):
        if e["cv_rmse_mean"] == best_rmse_v:
            bold_cells.add((idx_e, 3))
        if e["cv_mae_mean"] == best_mae_v:
            bold_cells.add((idx_e, 5))
        if e["cv_r2_mean"] == best_r2_v:
            bold_cells.add((idx_e, 6))
        if e["cv_mape_mean"] == best_mape_v:
            bold_cells.add((idx_e, 7))
        if e["key"] == tm["selected_key"]:
            test_str = f"RMSE {fmt_num(tm['selected_rmse'], 0)} | R² {fmt_num(tm['selected_r2'], 3)}"
            bold_cells.add((idx_e, 8))
        elif e["key"] == "dummy_mean":
            test_str = f"RMSE {fmt_num(tm['dummy_rmse'], 0)} | R² {fmt_num(tm['dummy_r2'], 3)}"
        else:
            test_str = "—"

        fs_clean_map = {
            "Yok (0)": "Yok (0)",
            "Ham Öznitelikler": f"Ham ({e['n_features']})",
            "Tüm Öznitelikler (ÖM)": f"Tüm Öznitelikler ({e['n_features']})",
            "Filtre: ANOVA F (k=25)": f"Filtre: ANOVA F ({e['n_features']})",
            "Gömülü: L1/Lasso": f"Gömülü: L1/Lasso ({e['n_features']})",
            "PCA (%95 Varyans)": f"PCA %95 ({e['n_features']})",
        }
        m_short = e["model_name"].replace("DummyRegressor", "Dummy")
        model_lbl = m_short + ("*" if e["key"] == tm["selected_key"] else "")
        tbl9_rows.append([
            e["category"],
            model_lbl,
            fs_clean_map.get(e["fs_label"], f"{e['fs_label']} ({e['n_features']})"),
            f"{fmt_num(e['cv_rmse_mean'], 0)} ± {fmt_num(e['cv_rmse_std'], 0)}",
            f"{fmt_num(e['train_rmse_mean'], 0)}",
            f"{fmt_num(e['cv_mae_mean'], 0)} ± {fmt_num(e['cv_mae_std'], 0)}",
            f"{fmt_num(e['cv_r2_mean'], 3)} ± {fmt_num(e['cv_r2_std'], 3)}",
            f"{fmt_num(e['cv_mape_mean'], 1)} ± {fmt_num(e['cv_mape_std'], 1)}",
            test_str,
            f"{fmt_num(e['fit_time_s'], 2)}",
        ])

    populate_styled_table(
        find_table("Model"),
        ["Kat.", "Model (Üye: Yunus E. Şen)", "Öznitelik Yolu (n)", "ÇD RMSE (€)", "Eğt. RMSE", "ÇD MAE (€)", "ÇD R²", "ÇD MAPE (%)", "Nihai Test", "Süre (sn)"],
        tbl9_rows,
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        font_size=7.0,
        bold_cells=bold_cells,
        pad_lr=36,
    )

    replace_paragraph(
        p_tbl9_note,
        f"Tablo 9.1 (Zorunlu Ekip & Model Karşılaştırma Tablosu): Tüm 16 kombinasyon aynı katmanlı 5-katlı ÇD üzerinde Yunus Emre Şen tarafından değerlendirilmiştir (ort. ± ss; her ölçütte en iyi değer kalın). "
        f"*Genel en iyi kombinasyon (birincil ölçüt ÇD RMSE): {tm['selected_model']} ({tm['selected_n_features']} öznitelik). "
        f"Nihai test skoru: RMSE = {fmt_num(tm['selected_rmse'], 1)} € (kukla modele göre %{fmt_num(tm['rmse_reduction_vs_dummy_pct'], 1)} azalma), "
        f"MAE = {fmt_num(tm['selected_mae'], 1)} € (%{fmt_num(tm['mae_reduction_vs_dummy_pct'], 1)} azalma), MedAE = {fmt_num(tm['selected_medae'], 1)} €, R² = {fmt_num(tm['selected_r2'], 4)}, MAPE = %{fmt_num(tm['selected_mape'], 1)}.",
        color=MUTED,
        size=8.4,
        italic=True,
        space_before=2.0,
        space_after=4.0,
    )

    p_win_why = insert_paragraph_after(
        p_tbl9_note,
        f"En iyi kombinasyon neden kazandı ve aşırı öğrenme karşılaştırması: {tm['selected_model']} kombinasyonu, hem üstel overall–maaş ilişkisini hem de yüksek kardinaliteli uyruk ve yaş etkileşimlerini düşük varyansla yakalayarak tüm doğrusal, uzaklık tabanlı ve tekil ağaç modellerini geride bırakmıştır. "
        f"Eğitim ve ÇD RMSE karşılaştırması (Şekil 9.1b), Rastgele Orman (Eğt: {fmt_num(rf_all['train_rmse_mean'], 0)} € vs. ÇD: {fmt_num(rf_all['cv_rmse_mean'], 0)} €) ve Ekstra Ağaçlar (Eğt: {fmt_num(et_all['train_rmse_mean'], 0)} € vs. ÇD: {fmt_num(et_all['cv_rmse_mean'], 0)} €) modellerinde belirgin eğitim–ÇD aşırı öğrenme farkı oluştuğunu, buna karşın düzenlileştirilmiş Gradyan Artırma (HistGradientBoosting, Eğt: {fmt_num(hgb_all['train_rmse_mean'], 0)} € vs. ÇD: {fmt_num(hgb_all['cv_rmse_mean'], 0)} €) ve Log-Ridge (Eğt: {fmt_num(lr_all['train_rmse_mean'], 0)} € vs. ÇD: {fmt_num(lr_all['cv_rmse_mean'], 0)} €) modellerinin çok daha dar aşırı öğrenme aralığıyla genellediğini göstermektedir. "
        f"Ayrıca Log-Ridge (ÖM), logaritmik hedef ölçeği sayesinde görece hata ölçütü MAPE’de (%{fmt_num(lr_all['cv_mape_mean'], 1)}) açık ara en iyi skoru üretmiştir.",
        space_after=3.5,
    )
    insert_figure_after(
        p_win_why,
        FIGURES_DIR / "fig4_model_comparison.png",
        "Şekil 9.1: Kukla → Temel → Topluluk merdiveni ve öznitelik seçimi yollarının (a) 5-katlı ÇD RMSE (± ss) ve (b) Eğitim vs. ÇD RMSE aşırı öğrenme karşılaştırması.",
        width_inches=6.2,
    )

    # §9.2 Error Analysis + Ethics/Subgroup
    wt = ea["wage_tiers"]
    ng = ea["nationality_groups"]
    rl = ea["roles"]
    ag = ea["age_groups"]

    replace_paragraph(
        p_9_2,
        f"Seçilen {tm['selected_model']} modelinin nihai test kümesindeki tahmin–gerçek ilişkisi ve artık grafiği Şekil 9.2’de verilmiştir. "
        f"Artık grafiği güçlü heteroskedastisite sergiler: düşük (≤2K €, MAE = {fmt_num(wt['Düşük (≤2K €)']['mae'], 0)} €) ve orta (2K–10K €, MAE = {fmt_num(wt['Orta (2K–10K €)']['mae'], 0)} €) maaş dilimlerinde mutlak hata düşükken, "
        f"elit dilimde (>50K €, n = {wt['Elit (>50K €)']['n']}) MAE {fmt_num(wt['Elit (>50K €)']['mae'], 0)} € düzeyine çıkmakta ve pozitif ortalama artık (+{fmt_num(wt['Elit (>50K €)']['mean_bias'], 0)} €) süperstar maaşlarının sistematik olarak eksik tahmin edildiğini göstermektedir. "
        "Bunun temel nedeni, aynı yetenek puanına sahip oyuncuların oynadıkları kulüp ve ligin bütçesine bağlı olarak çok farklı maaş alabilmesidir.\n"
        f"Etik ve adalet (alt grup) analizi: Hassas uyruk gruplarında İspanya (MAE = {fmt_num(ng['Spain']['mae'], 0)} €, MAPE = %{fmt_num(ng['Spain']['mape'], 1)}) ve Fransa (MAE = {fmt_num(ng['France']['mae'], 0)} €) gibi maaş makası geniş ülkelerde mutlak hata daha yüksekken, "
        f"en çok temsil edilen İngiltere’de MAE = {fmt_num(ng['England']['mae'], 0)} € ve 'Diğer (158 Ülke)' grubunda MAE = {fmt_num(ng['Diğer (158 Ülke)']['mae'], 0)} € (MAPE = %{fmt_num(ng['Diğer (158 Ülke)']['mape'], 1)}) olarak ölçülmüştür. "
        f"Yaş gruplarında 16–21 yaş MAE {fmt_num(ag['16-21']['mae'], 0)} € iken 26–29 yaşta {fmt_num(ag['26-29']['mae'], 0)} €; kalecilerde MAE {fmt_num(rl['Kaleci']['mae'], 0)} € iken saha oyuncularında {fmt_num(rl['Saha Oyuncusu']['mae'], 0)} € düzeyindedir (tam alt grup tablosu Ek B’dedir).",
        space_after=3.0,
    )
    insert_figure_after(
        p_9_2,
        FIGURES_DIR / "fig5_error_analysis.png",
        "Şekil 9.2: Seçilen en iyi modelin test kümesinde (a) gerçek–tahmin saçılımı, (b) artık grafiği ve (c) maaş dilimlerine göre Test MAE kırılımı.",
        width_inches=6.2,
    )

    # §9.3 Interpretation
    p0, p1, p2, p3 = perm[0], perm[1], perm[2], perm[3]
    replace_paragraph(
        p_9_3,
        f"Test kümesinde 10 tekrarlı permütasyon önemi (Şekil 9.3), karar mekanizmasında {p0['feature']} özniteliğinin açık ara birinci belirleyici olduğunu göstermektedir: "
        f"{p0['feature']} karıştırıldığında test RMSE değeri ortalama +{fmt_num(p0['importance_mean'], 0)} € (±{fmt_num(p0['importance_std'], 0)} €) bozulmaktadır. "
        f"Bunu sırasıyla {p1['feature']} (+{fmt_num(p1['importance_mean'], 0)} €), {p2['feature']} (+{fmt_num(p2['importance_mean'], 0)} €) ve {p3['feature']} (+{fmt_num(p3['importance_mean'], 0)} €) izler. "
        "Kulüp veya lig bütçesi veri setinde yer almadığından model, genel yetenek puanı ve temel top kontrolü becerilerinin hemen yanında uyruk (nationality_name) özniteliğini yerel liglerin ekonomik gücünün vekili (proxy) olarak kullanmaktadır. "
        "Log-Ridge katsayıları da overall² sonrasında Suudi Arabistan, Çin ve İngiltere uyruklarının pozitif, Bolivya ve Peru gibi liglerin negatif katsayı aldığını teyit ederek uyruk temelli vekil yanlılık riskini açıkça ortaya koyar.",
        space_after=3.0,
    )
    insert_figure_after(
        p_9_3,
        FIGURES_DIR / "fig6_feature_importance.png",
        "Şekil 9.3: Seçilen en iyi model için test kümesinde 10 tekrarlı permütasyon önem skorları (RMSE artışı, bin €).",
        width_inches=5.2,
    )

    # §10
    replace_paragraph(
        p_10_1,
        f"Bölüm 1.4’te tanımlanan üç başarı ölçütünün tamamı fazlasıyla aşılmıştır: nihai {tm['selected_model']} modeli test kümesinde kukla modele kıyasla RMSE’yi %{fmt_num(tm['rmse_reduction_vs_dummy_pct'], 1)} (hedef ≥%40) ve MAE’yi %{fmt_num(tm['mae_reduction_vs_dummy_pct'], 1)} (hedef ≥%50) azaltmış, R² = {fmt_num(tm['selected_r2'], 4)} (hedef ≥0,70) elde etmiştir. "
        f"İşe yarayanlar: (1) overall² ve alt-beceri ortalamaları doğrusal ailede R²’yi {fmt_num(ols_e['cv_r2_mean'], 3)}’ten {fmt_num(ridge_e['cv_r2_mean'], 3)}’e sıçratmıştır; "
        f"(2) Log-Ridge hem ham OLS’deki %{fmt_num(eda['ols_raw_neg_pred_pct'], 1)} oranındaki negatif maaş tahminini sıfırlamış hem de MAPE’de (%{fmt_num(lr_all['cv_mape_mean'], 1)}) tüm modelleri geçmiştir; "
        f"(3) Filtre (ANOVA F, 25 öznitelik) ve Gömülü (L1/Lasso, {rf_las['n_features']} öznitelik) seçimi, Rastgele Orman ve Gradyan Artırma eğitim süresini belirgin hızlandırarak yakın doğruluk sunmuştur; "
        "(4) Topluluk modelleri (RF, HistGradientBoosting, ExtraTrees) tüm temel modellerin önüne geçmiştir. "
        f"İşe yaramayanlar: PCA (%95 varyans, 14 bileşen) kritik overall bilgisini sulandırarak Ridge RMSE’sini {fmt_num(pca_e['cv_rmse_mean'], 0)} €’ya bozmuş; uzaklık tabanlı k-NN (ÇD RMSE = {fmt_num(knn_e['cv_rmse_mean'], 0)} €) ise yüksek boyut ve aykırı elit maaşlar nedeniyle ağaç topluluklarının gerisinde kalmıştır.",
    )
    replace_paragraph(
        p_10_2,
        "Üç temel sınırlılık bulunmaktadır: (1) Veri sınırlılığı — kulüp bütçesi, lig düzeyi, sözleşme süresi ve ticari değer veride yer almadığından 50K € üzeri süperstar maaşlarında yüksek artık oluşmaktadır; ayrıca veri yalnızca 2022 sezonundaki erkek futbolcuları kapsar. "
        "(2) Yöntem sınırlılığı — ağaç tabanlı topluluklar eğitim aralığının dışına ekstrapolasyon yapamaz ve en uç maaşları aşağı büker; derin RF/ET modellerinde eğitim–ÇD aşırı öğrenme farkı gözlenir. "
        "(3) Değerlendirme sınırlılığı — tek sezon içi katmanlı bölme kullanılmış, farklı sezonlar arası zamansal genelleme (ör. FIFA 22 → FIFA 23) henüz sınanmamıştır.",
    )
    replace_paragraph(
        p_10_3,
        "Karşılaşılan riskler ve alınan önlemler: (1) Veri sızıntısı riski — tüm ölçekleme, kodlama ve öznitelik seçimi Pipeline içinde her ÇD katmanında sıfırdan eğitildi, test kümesi yalnızca en sonda bir kez açıldı. "
        "(2) Ölçek uyumsuzluğu riski — ilk denemede sabit alpha değerli Lasso, log1p ölçekli hedefte tüm katsayıları sıfırladı; bu sorun ölçekten bağımsız LassoCV ile kalıcı biçimde çözüldü. "
        "(3) Yüksek kardinaliteli uyruk ve çarpık hedef — OneHotEncoder(min_frequency=50), maaş dilimine göre katmanlı bölme ve dört tamamlayıcı ölçüt (RMSE, MAE, R², MAPE) uygulandı. "
        "(4) Çalışma süresi — iç içe paralellik önlenerek (model n_jobs=1, GridSearchCV n_jobs=-1) tüm 16 deney dizüstü bilgisayarda dakikalar içinde tamamlandı.",
    )

    # §11
    replace_paragraph(
        p_11_1,
        f"Tüm deneyler ve çalıştırılmış not defterleri Python {env['python']} ortamında ({env['os']}, {env['cpu']}) yürütülmüştür. "
        f"Sabitlenmiş kütüphane sürümleri requirements.txt dosyasında yer alır: scikit-learn {env['scikit_learn']}, pandas {env['pandas']}, numpy {env['numpy']}, matplotlib {env['matplotlib']}, seaborn {env['seaborn']}. "
        f"Tüm bölme, ÇD, model ve permütasyon adımlarında sabit tohum (RANDOM_STATE = {env['random_state']}) kullanılmış; 16 deneyin, 5-katlı ÇD ızgara aramalarının ve 6 grafiğin toplam uçtan uca çalışma süresi {fmt_num(env['total_runtime_s'], 1)} saniye olarak ölçülmüştür.",
    )
    replace_paragraph(
        p_11_2,
        "GitHub deposu (https://github.com/YunuscusJr/fet445-fifa22-maas-tahmini) ve ALMS tek ZIP teslimi aşağıdaki yapıdadır:\n"
        "• YunusEmreSen_2040301022_Yunus_FET445_ProjectReport.pdf (.docx) ve _ProjectOutline.pdf — Final raporu ve proje önerisi\n"
        "• YunusEmreSen_2040301022_Yunus_FET445_Presentation.mp4 (38 MB, https://youtu.be/ojrJiKZ4IS4) ve .pptx — Sunum videosu ve slaytları\n"
        "• YunusEmreSen_2040301022_Yunus_FET445_1.ipynb ve _2.ipynb — Baştan sona hatasız çalıştırılmış numaralı not defterleri\n"
        "• README.md ve requirements.txt — Çalıştırma sırası ve sabitlenmiş paket sürümleri\n"
        "• data/ — download_data.py, fifa_openml_45012.csv, data_dictionary.md ve splits/ (saklanan katmanlı bölme indeksleri)\n"
        "• src/ — preprocessing.py, modeling.py, visualization.py (ortak kütüphane), run_experiments.py, build_notebooks.py, build_report.py\n"
        "• results/ — results_summary.json, model_comparison_table.csv · figures/ — 6 adet 300 DPI PNG şekil",
    )
    replace_paragraph(
        p_11_3,
        "Depo kök dizininden adım adım yeniden üretim: (1) python3 -m venv .venv && source .venv/bin/activate; (2) pip install -r requirements.txt; "
        "(3) python data/download_data.py (CSV zaten depoda hazırdır); (4) python src/run_experiments.py (tüm bölmeleri, 16 deneyi, tabloları ve 6 grafiği üretir); "
        "(5) Sırayla YunusEmreSen_2040301022_Yunus_FET445_1.ipynb ve _2.ipynb not defterlerini çalıştırın; (6) İsteğe bağlı olarak python src/build_report.py ile raporu yeniden derleyin.",
    )

    # §12
    replace_paragraph(
        p_12,
        f"Bu çalışmada 19.178 profesyonel futbolcuyu içeren FIFA 22 (OpenML-45012) veri setinde, katmanlı 5-katlı çapraz doğrulama ve sızıntısız Pipeline mimarisiyle dört öznitelik seçimi yolu ile Kukla → Temel → Topluluk model merdiveni karşılaştırılmıştır. "
        f"Seçilen en iyi kombinasyon olan {tm['selected_model']}, nihai test kümesinde RMSE = {fmt_num(tm['selected_rmse'], 1)} € (kukla modele göre %{fmt_num(tm['rmse_reduction_vs_dummy_pct'], 1)} azalma), MAE = {fmt_num(tm['selected_mae'], 1)} € (%{fmt_num(tm['mae_reduction_vs_dummy_pct'], 1)} azalma), MedAE = {fmt_num(tm['selected_medae'], 1)} €, R² = {fmt_num(tm['selected_r2'], 4)} ve MAPE = %{fmt_num(tm['selected_mape'], 1)} sonuçlarına ulaşarak tüm başarı ölçütlerini karşılamıştır. "
        "Sonraki adımlar olarak, elit oyuncu artıklarını azaltmak için kulüp/lig bütçe göstergelerinin eklenmesi ve çok sezonlu zamansal doğrulama (FIFA 22 → FIFA 23) önerilmektedir.",
    )

    # References (IEEE)
    refs = [
        "[1] M. A. Al-Asadi ve Ş. Taşdemir, “Predict the value of football players using FIFA video game data and machine learning techniques,” IEEE Access, cilt 10, ss. 22631–22645, 2022, doi: 10.1109/ACCESS.2022.3154767.",
        "[2] I. Behravan ve S. M. Razavi, “A novel machine learning method for estimating football players’ value in the transfer market,” Soft Computing, cilt 25, ss. 2499–2511, 2021, doi: 10.1007/s00500-020-05319-3.",
        "[3] S. F. Fischer, L. Harutyunyan, M. Feurer ve B. Bischl, “OpenML-CTR23 – A curated tabular regression benchmarking suite,” AutoML Conference (Workshop Track), 2023. [Çevrimiçi]. Erişim: https://openreview.net/forum?id=HebAOoMm94",
        "[4] S. Leone, “FIFA 22 complete player dataset,” Kaggle, 2021. [Çevrimiçi]. Erişim: https://www.kaggle.com/datasets/stefanoleone992/fifa-22-complete-player-dataset",
        "[5] OpenML, “fifa (Dataset ID: 45012),” OpenML-CTR23 Repository, 2023. [Çevrimiçi]. Erişim: https://www.openml.org/search?type=data&status=active&id=45012",
        "[6] F. Pedregosa vd., “Scikit-learn: Machine learning in Python,” Journal of Machine Learning Research, cilt 12, ss. 2825–2830, 2011.",
    ]
    replace_paragraph(p_ref1, refs[0], size=9.0, space_after=2.5)
    replace_paragraph(p_ref2, refs[1], size=9.0, space_after=2.5)
    prev_ref = p_ref2
    for ref_txt in refs[2:]:
        prev_ref = insert_paragraph_after(prev_ref, ref_txt, size=9.0, space_after=2.5)

    # Appendix A & B
    replace_paragraph(
        p_ek,
        "Ek A: Eksiksiz Veri Sözlüğü (29 Sütun — OpenML ID: 45012)",
        color=NAVY,
        size=10.5,
        bold=True,
        space_before=4.0,
        space_after=4.0,
    )
    ek_a_rows = []
    for col, info in schema.items():
        if info["dtype"] == "categorical":
            rng = f"{info['nunique']} ülke (en sık: {info['top']})"
            typ = "Kategorik"
            rol = "Öznitelik (Hassas)"
        else:
            rng = f"{fmt_num(info['min'], 0)} – {fmt_num(info['max'], 0)} (ort: {fmt_num(info['mean'], 1)})"
            typ = "Sayısal"
            rol = "Hedef" if col == "wage_eur" else "Öznitelik"
        ek_a_rows.append([col, typ, rng, f"%{fmt_num(info['missing_pct'], 1)}", rol])

    tbl_ek_a = insert_table_after(
        doc,
        p_ek,
        ["Sütun Adı", "Tür", "Birim / Aralık ve Özet", "Eksik", "Rol"],
        ek_a_rows,
        font_size=7.6,
        pad_lr=50,
        pad_tb=24,
    )

    p_ek_b_title = insert_paragraph_after(
        doc.paragraphs[-1],
        f"Ek B: Test Kümesi Alt Grup Hata ve Adalet Analizi ({tm['selected_model']})",
        color=NAVY,
        size=10.2,
        bold=True,
        space_before=7.0,
        space_after=3.0,
    )
    tbl_ek_a._tbl.addnext(p_ek_b_title._p)

    ek_b_rows = []
    for grp_lbl, grp_dict in [
        ("Maaş Dilimi", ea["wage_tiers"]),
        ("Yaş Grubu", ea["age_groups"]),
        ("Uyruk", ea["nationality_groups"]),
        ("Rol Profili", ea["roles"]),
    ]:
        for k, v in grp_dict.items():
            ek_b_rows.append([
                grp_lbl, k, fmt_int(v["n"]),
                f"{fmt_num(v['mean_wage'], 0)} €",
                f"{fmt_num(v['mae'], 0)} €",
                f"{fmt_num(v['rmse'], 0)} €",
                f"%{fmt_num(v['mape'], 1)}",
            ])

    insert_table_after(
        doc,
        p_ek_b_title,
        ["Kırılım", "Alt Grup", "n", "Ort. Maaş", "Test MAE", "Test RMSE", "Test MAPE"],
        ek_b_rows,
        alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        font_size=7.6,
        pad_lr=48,
        pad_tb=24,
    )

    doc.save(str(OUT_DOCX))
    print(f"Saved {OUT_DOCX} successfully!")


if __name__ == "__main__":
    build_report()
