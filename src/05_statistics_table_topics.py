import argparse, json, os, re
from pathlib import Path
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

_DEFAULT_DIR = (
    Path(__file__).parent.parent
    / "data_processed/sub_runs/chunks_no_editorial_20260301_011310"
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--data_dir",
    type=Path,
    default=_DEFAULT_DIR,
    help="chunks_with_topics.jsonl 등이 있는 폴더 (출력도 동일 폴더)",
)
args = parser.parse_args()
DATA_DIR = args.data_dir.resolve()

paper_path         = DATA_DIR / "paper_topic_assignments.csv"
chunk_path         = DATA_DIR / "chunk_topic_assignments.csv"
chunks_jsonl_path  = DATA_DIR / "chunks_with_topics.jsonl"
topic_summary_path = DATA_DIR / "topic_summary.csv"

paper_df = pd.read_csv(paper_path)
chunk_df = pd.read_csv(chunk_path)
topic_summary = pd.read_csv(topic_summary_path)

# ---- topic label map ----
def pick_name_col(df):
    for c in ["CustomName", "Name", "topic_name", "TopicName", "Label"]:
        if c in df.columns:
            return c
    return None

name_col = pick_name_col(topic_summary)
topic_col = "Topic" if "Topic" in topic_summary.columns else ("topic_id" if "topic_id" in topic_summary.columns else None)

label_map = {}
if topic_col and name_col:
    for _, r in topic_summary.iterrows():
        try:
            tid = int(r[topic_col])
            if tid >= 0:
                label = str(r[name_col]).strip()
                if label and label.lower() != "nan":
                    # Remove leading "1_" or "1 " style if present
                    label = re.sub(r"^\s*-?\d+\s*[_:.\- ]\s*", "", label).strip()
                    label_map[tid] = label
        except Exception:
            pass

# Fallback labels, based on the project's fixed topic names
fallback_labels = {
    1: "영문학·언어·교육",
    2: "페미니즘·젠더·사회",
    3: "맑스·근대성·자본",
    4: "영화·미디어·기억",
    5: "영미시·시학·낭만주의",
    6: "인종·정체성·세계화",
    7: "로맨스·가정·서사",
    8: "동물·자연·인공",
    9: "문화·역사·대중",
    10: "주체·정동·철학",
    11: "제국·무역·탈식민",
    12: "폭력·정치·국가",
    13: "대학·인문학·교육",
    14: "번역·출판·텍스트",
}
for k, v in fallback_labels.items():
    label_map.setdefault(k, v)

# ---- denominators ----
total_chunks = int(len(chunk_df))
total_papers = int(paper_df["paper_id"].nunique())

# ---- chunk-level metric ----
chunk_counts = (
    pd.to_numeric(chunk_df["topic_id"], errors="coerce")
    .dropna()
    .astype(int)
    .value_counts()
    .sort_index()
)
chunk_ratio = chunk_counts / total_chunks * 100

# ---- paper-level centrality metric: dominant topic per paper ----
top1_counts = (
    pd.to_numeric(paper_df["topic_id"], errors="coerce")
    .dropna()
    .astype(int)
    .value_counts()
    .sort_index()
)
top1_ratio = top1_counts / total_papers * 100

# ---- paper-level dispersion metric: appears in any chunk top_topics within a paper ----
# NOTE: For each topic, count unique papers where topic appears in top_topics list of at least one chunk.
top3_paper_sets = {}
with open(chunks_jsonl_path, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        rec = json.loads(line)
        pid = str(rec.get("paper_id", "")).strip()
        if not pid:
            continue
        for item in rec.get("top_topics", []) or []:
            try:
                tid = int(item.get("topic_id"))
            except Exception:
                continue
            if tid < 0:
                continue
            top3_paper_sets.setdefault(tid, set()).add(pid)

top3_counts = pd.Series({tid: len(pids) for tid, pids in top3_paper_sets.items()}, dtype="int64").sort_index()
top3_ratio = top3_counts / total_papers * 100

# ---- merge ----
topic_ids = sorted(set(chunk_counts.index) | set(top1_counts.index) | set(top3_counts.index))
out = pd.DataFrame(index=topic_ids)
out.index.name = "토픽ID"
out["토픽 라벨"] = [label_map.get(int(t), f"Topic {int(t)}") for t in out.index]
out["청크 수"] = chunk_counts.reindex(out.index).fillna(0).astype(int)
out["청크 비율(%)"] = chunk_ratio.reindex(out.index).fillna(0)
out["중심 주제 논문 수"] = top1_counts.reindex(out.index).fillna(0).astype(int)
out["중심 주제 비율(%)"] = top1_ratio.reindex(out.index).fillna(0)
out["확산 출현 논문 수"] = top3_counts.reindex(out.index).fillna(0).astype(int)
out["확산 출현 비율(%)"] = top3_ratio.reindex(out.index).fillna(0)

# order by chunk count desc, then top3 desc
out = out.reset_index().sort_values(["청크 수", "확산 출현 논문 수"], ascending=[False, False])

# Rounded display copy
display_out = out.copy()
for c in ["청크 비율(%)", "중심 주제 비율(%)", "확산 출현 비율(%)"]:
    display_out[c] = display_out[c].round(1)

# Save CSV and XLSX
csv_out  = DATA_DIR / "topic_centrality_dispersion_table.csv"
xlsx_out = DATA_DIR / "topic_centrality_dispersion_table.xlsx"
out.to_csv(csv_out, index=False, encoding="utf-8-sig")

with pd.ExcelWriter(xlsx_out, engine="openpyxl") as writer:
    out.to_excel(writer, sheet_name="Topic Indicators", index=False)
    meta = pd.DataFrame({
        "항목": ["전체 청크 수", "전체 논문 수", "청크 비율 분모", "중심 주제 비율 분모", "확산 출현 비율 분모", "비고"],
        "값": [
            total_chunks,
            total_papers,
            "전체 청크 수",
            "전체 논문 수",
            "전체 논문 수",
            "확산 출현 논문 수는 chunks_with_topics.jsonl의 chunk별 top_topics에 해당 토픽이 한 번 이상 포함된 논문 수"
        ]
    })
    meta.to_excel(writer, sheet_name="Definitions", index=False)

# Styling
wb = load_workbook(xlsx_out)
ws = wb["Topic Indicators"]
ws.freeze_panes = "A2"
ws.auto_filter.ref = ws.dimensions

header_fill = PatternFill("solid", fgColor="1F4E78")
header_font = Font(color="FFFFFF", bold=True)
subtle_fill = PatternFill("solid", fgColor="DDEBF7")
thin_gray = Side(style="thin", color="D9E2F3")
border = Border(bottom=thin_gray)

for cell in ws[1]:
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = Alignment(horizontal="center", vertical="center")
    cell.border = border

# Column formatting
widths = {
    "A": 10, "B": 24, "C": 12, "D": 13,
    "E": 18, "F": 16, "G": 18, "H": 16
}
for col, width in widths.items():
    ws.column_dimensions[col].width = width

for row in ws.iter_rows(min_row=2):
    for cell in row:
        cell.alignment = Alignment(vertical="center")
    # highlight topic label column
    row[1].fill = subtle_fill

# Number formats
for row in range(2, ws.max_row + 1):
    ws[f"C{row}"].number_format = '#,##0'
    ws[f"D{row}"].number_format = '0.0'
    ws[f"E{row}"].number_format = '#,##0'
    ws[f"F{row}"].number_format = '0.0'
    ws[f"G{row}"].number_format = '#,##0'
    ws[f"H{row}"].number_format = '0.0'

# Definitions sheet styling
ws2 = wb["Definitions"]
ws2.column_dimensions["A"].width = 24
ws2.column_dimensions["B"].width = 90
for cell in ws2[1]:
    cell.fill = header_fill
    cell.font = header_font
    cell.alignment = Alignment(horizontal="center", vertical="center")
for row in ws2.iter_rows(min_row=2):
    for cell in row:
        cell.alignment = Alignment(vertical="center", wrap_text=True)

wb.save(xlsx_out)

display_out
