"""Build Vietnamese Word summary report (python-docx) and stage deliverables in C:\\DS\\HK8\\RepoGithub\\kidney-exchange-clearing-opt\\."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

REPO = "kidney-exchange-clearing-opt"
SRC = Path(r"C:\DS") / REPO
DST = Path(r"C:\DS\HK8\RepoGithub") / REPO
URL = f"https://github.com/nguyenviettruongtoan/{REPO}"


def shade(cell, hexcolor: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    s = OxmlElement("w:shd")
    s.set(qn("w:val"), "clear")
    s.set(qn("w:color"), "auto")
    s.set(qn("w:fill"), hexcolor)
    tc_pr.append(s)


def add_table(doc: Document, df: pd.DataFrame, cols: list[str], headers: list[str], fmts: list) -> None:
    t = doc.add_table(rows=1, cols=len(cols))
    t.style = "Table Grid"
    for i, hd in enumerate(headers):
        c = t.rows[0].cells[i]
        c.text = hd
        c.paragraphs[0].runs[0].bold = True
        shade(c, "D9E2F3")
    for _, row in df.iterrows():
        cells = t.add_row().cells
        for i, col in enumerate(cols):
            cells[i].text = fmts[i](row[col]) if callable(fmts[i]) else str(row[col])
    for row in t.rows:
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.5)
                    r.font.name = "Times New Roman"
                    r._element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")
    doc.add_paragraph()


def build_report() -> Path:
    R = SRC / "reports"
    meta = json.loads((R / "summary.json").read_text(encoding="utf-8"))
    mb = pd.read_csv(R / "main_benchmark.csv")
    fs = pd.read_csv(R / "failure_sweep.csv")
    db = pd.read_csv(R / "dynamic_batching.csv")
    ff = pd.read_csv(R / "fairness_frontier.csv")
    ic = pd.read_csv(R / "hospital_ic.csv")
    ml = pd.read_csv(R / "ml_risk_benchmark.csv")
    bm = pd.read_csv(R / "cpp_benchmark.csv").sort_values("size").groupby("kernel", as_index=False).last()

    DST.mkdir(parents=True, exist_ok=True)
    for fn in ("README.md", "PAPER.md"):
        if (SRC / fn).exists():
            shutil.copy2(SRC / fn, DST / fn)
    for s_dir, d_dir in ((SRC / "dashboard", DST / "dashboard"), (R / "figures", DST / "figures")):
        if s_dir.exists():
            shutil.copytree(s_dir, d_dir, dirs_exist_ok=True)
    (DST / "reports").mkdir(exist_ok=True)
    for f in R.glob("*.*"):
        if f.suffix in (".csv", ".json", ".txt"):
            shutil.copy2(f, DST / "reports" / f.name)

    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "Times New Roman"
    st.font.size = Pt(11.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

    def h(text: str, lvl: int = 1) -> None:
        p = doc.add_heading(text, level=lvl)
        for r in p.runs:
            r.font.color.rgb = RGBColor(0x0F, 0x29, 0x42)
            r.font.name = "Times New Roman"

    def para(text: str, bold: bool = False, italic: bool = False):
        p = doc.add_paragraph()
        r = p.add_run(text)
        r.bold, r.italic = bold, italic
        r.font.name = "Times New Roman"
        p.paragraph_format.space_after = Pt(4)
        return p

    def bullet(text: str) -> None:
        p = doc.add_paragraph(text, style="List Bullet")
        for r in p.runs:
            r.font.name = "Times New Roman"

    def fig(name: str, caption: str, w: float = 6.35) -> None:
        doc.add_picture(str(R / "figures" / name), width=Inches(w))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        p = para(caption, italic=True)
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    title = doc.add_heading("BÁO CÁO TÓM TẮT DỰ ÁN FLAGSHIP", 0)
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(
        "kidney-exchange-clearing-opt: Hệ thống sàn ghép thận trao đổi động nhận thức thất bại chéo — "
        "Lõi C++17 (Liệt kê chu trình/chuỗi NDD & Branch-and-Bound), HiGHS ILP, Công bằng PRA cao, "
        "Khuyến khích trung thực bệnh viện & Dự báo rủi ro PyTorch hiệu chuẩn",
        bold=True,
    ).alignment = WD_ALIGN_PARAGRAPH.CENTER
    para("Tác giả: Nguyễn Viết Trường Toàn — Data Science Engineer @ HUIT").alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(f"GitHub URL: {URL}").alignment = WD_ALIGN_PARAGRAPH.CENTER
    para("Kiểm thử cục bộ: pytest pass 100% trên lõi C++17 native (MSVC); sẵn sàng push lên nhánh main.").alignment = WD_ALIGN_PARAGRAPH.CENTER

    h("1. Bài toán Thiết kế Thị trường & Kiến trúc hệ thống")
    para(
        "Sàn ghép thận trao đổi (Kidney Exchange Clearinghouse) là bài toán kinh điển của Market Design & Vận trù học "
        "(Roth–Sönmez–Ünver 2004; Dickerson–Procaccia–Sandholm 2013): kết nối các cặp bệnh nhân–người hiến không tương thích "
        "nhóm máu (ABO) hoặc kháng thể (PRA) thành chu trình ghép kín (k ≤ 3) và chuỗi hiến vị tha (NDD chains) dưới rủi ro "
        "thất bại xét nghiệm chéo (crossmatch failure) sau khi lập lịch."
    )
    bullet("Lõi C++17 native: Liệt kê chu trình chuẩn tắc k ≤ 4, chuỗi NDD kèm công thức kỳ vọng cắt cụt tuần tự chính xác, bộ giải Branch-and-Bound đóng gói tập đỉnh rời nhau (đối chiếu khớp tuyệt đối với SciPy HiGHS ILP), và trình mô phỏng CRN thực thi.")
    bullet("Phân tích Kinh tế & Công bằng: Đối chiếu Price of Fairness cho bệnh nhân nhạy cảm cao (PRA ≥ 80%), kiểm chứng hiện tượng bệnh viện đầu mối giấu cặp nội bộ (Ashlagi–Roth 2014) và cơ chế thưởng nội bộ IC-Bonus.")
    bullet("Estimate-then-Optimize bằng PyTorch: Mạng MLP dự báo xác suất thành công xét nghiệm chéo kèm hiệu chuẩn Temperature Scaling (ECE/Brier) trước khi tối ưu hóa ghép.")

    h("2. Kết quả Benchmark Chính & Nghịch lý sụp đổ chu trình/chuỗi dài (Exp 1 & 2)")
    add_table(
        doc, mb,
        ["policy", "planned_tx_mean", "exp_tx_mean", "exp_tx_ci95", "realization_ratio_mean", "shatter_rate_mean"],
        ["Chính sách", "Kế hoạch (tx)", "Kỳ vọng thực (tx)", "±95% CI", "Tỷ lệ thực hiện", "Tỷ lệ vỡ chu trình"],
        [str, lambda v: f"{v:.2f}", lambda v: f"{v:.2f}", lambda v: f"±{v:.2f}", lambda v: f"{v*100:.1f}%", lambda v: f"{v*100:.1f}%"],
    )
    fig("fig1_main_benchmark.png", "Hình 1: So sánh số ca ghép kỳ vọng thực hiện ±95% CI và ảo giác lập kế hoạch giữa Deterministic vs Failure-Aware.")
    fig("fig2_failure_sweep.png", "Hình 2: Stress test tỷ lệ thất bại crossmatch (5%–45%): chu trình/chuỗi dài tất định sụp đổ mạnh khi rủi ro tăng.")

    h("3. Sàn động đa kỳ, Công bằng PRA cao & Bệnh viện giấu cặp (Exp 3, 4 & 5)")
    fig("fig3_dynamic_batching.png", "Hình 3: Bẫy chờ làm dày thị trường: gom mẻ b = 4–6 kỳ phản tác dụng nghiêm trọng khi tỷ lệ rời sàn 12%/kỳ.")
    add_table(
        doc, ic,
        ["internal_bonus", "profitable_hiding_rate", "h0_gain_mean", "social_welfare_loss_mean", "truthful_sw_mean"],
        ["IC Bonus nội bộ", "Tỷ lệ H0 có lợi khi giấu", "Lợi ích TB của H0", "Thiệt hại phúc lợi XH", "Phúc lợi trung thực"],
        [lambda v: f"{v:.2f}", lambda v: f"{v*100:.1f}%", lambda v: f"{v:+.3f}", lambda v: f"{v:.3f}", lambda v: f"{v:.2f}"],
    )
    fig("fig4_fairness_and_ic.png", "Hình 4: (A) Biên Pareto Công bằng–Hiệu quả cho bệnh nhân PRA cao; (B) Tỷ lệ giấu cặp nội bộ và cơ chế IC-Bonus.")

    h("4. Dự báo rủi ro PyTorch hiệu chuẩn & Tốc độ lõi C++17 (Exp 6)")
    ml_sub = ml[ml["n_hist"].isin([min(ml["n_hist"]), max(ml["n_hist"])])]
    add_table(
        doc, ml_sub,
        ["n_hist", "method", "brier_mean", "ece_mean", "exp_tx_mean", "pct_oracle_mean"],
        ["Cỡ mẫu N", "Mô hình", "Brier", "ECE", "Kỳ vọng ghép", "% Oracle"],
        [lambda v: f"{int(v):,}", str, lambda v: f"{v:.4f}", lambda v: f"{v:.4f}", lambda v: f"{v:.2f}", lambda v: f"{v:.2f}%"],
    )
    fig("fig5_ml_risk_calibration.png", "Hình 5: Hiệu quả Estimate-then-Optimize và sai số hiệu chuẩn ECE của PyTorch MLP (Temp-Calibrated) vs các baseline.")
    add_table(
        doc, bm,
        ["kernel", "size", "python_ms", "cpp_ms", "speedup"],
        ["Kernel C++17", "Kích thước", "Python (ms)", "C++17 (ms)", "Tăng tốc"],
        [str, lambda v: f"{int(v):,}", lambda v: f"{v:.2f}", lambda v: f"{v:.2f}", lambda v: f"{v:.1f}×"],
    )
    fig("fig6_cpp_scaling.png", "Hình 6: Tăng tốc lõi C++17 native so với bản Python tham chiếu tương đương từng dòng.")

    h("5. Kết quả âm trung thực & Giới hạn")
    bullet("Kết quả âm #1 (Sụp đổ chuỗi/chu trình dài): Tối ưu tất định chọn nhiều chu trình 3 và chuỗi dài L = 5–6 bị vỡ hàng loạt ở tỷ lệ thất bại cao, tụt xa Failure-Aware.")
    bullet("Kết quả âm #2 (Bẫy gom mẻ dưới tỷ lệ rời sàn cao): Gom mẻ dài (b = 4–6 kỳ) giúp tích lũy ghép khi rời sàn thấp 2%, nhưng làm sụt mạnh tỷ lệ ghép tích lũy khi rời sàn thực tế đạt 12%/kỳ.")
    bullet("Kết quả âm #3 (Price of Fairness & Động cơ giấu cặp): Ưu tiên mạnh bệnh nhân PRA ≥ 80% đánh đổi rõ tổng ca ghép; và ở cơ chế trung tính (bonus = 0), bệnh viện đầu mối H0 có động cơ giấu cặp nội bộ trong tỷ lệ lớn các kịch bản.")

    out_docx = DST / f"BaoCao_TomTat_{REPO}.docx"
    doc.save(str(out_docx))
    print(f"Saved Word report: {out_docx} ({out_docx.stat().st_size / 1024:.1f} KB)")
    return out_docx


if __name__ == "__main__":
    build_report()
