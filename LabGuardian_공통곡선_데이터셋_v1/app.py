from __future__ import annotations

import csv
import json
import time
from collections import deque
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import altair as alt
import streamlit as st
import serial
from serial.tools import list_ports


# ============================================================
# 경로 및 기본 설정
# ============================================================
BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "live_logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
AI_LOG_FILE = LOG_DIR / "ai_predictions.csv"
AI_10M_LOG_FILE = LOG_DIR / "ai_10min_predictions.csv"
SENSOR_COLUMNS = ["mq3", "mq9", "mq135"]
LOG_COLUMNS = ["received_at", "arduino_ms", *SENSOR_COLUMNS]
SENSOR_LABELS = {"mq3": "MQ-3", "mq9": "MQ-9", "mq135": "MQ-135"}

st.set_page_config(
    page_title="Arduino_LabGuardian | 아두이노 가스센서를 사용한 실험실 모니터링 AI",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 가독성 중심의 절제된 실험실 대시보드 스타일
st.markdown(
    """
    <style>
    .block-container {padding-top: 1.35rem; padding-bottom: 2.5rem; max-width: 1500px;}
    [data-testid="stMetric"] {background: #F6F8FA; border: 1px solid #E5E9EF; padding: 13px 15px; border-radius: 10px;}
    [data-testid="stMetricLabel"] {color: #526171; font-size: 0.86rem;}
    [data-testid="stMetricValue"] {color: #152536; font-weight: 650;}
    div[data-testid="stTabs"] button {font-weight: 600;}
    .lg-eyebrow {color:#607080; font-size:0.78rem; letter-spacing:.08em; font-weight:700;}
    .lg-note {color:#667585; font-size:0.86rem;}
    .lg-report-title {font-size:1.55rem; font-weight:750; color:#142536; margin-bottom:.15rem;}
    .lg-report-subtitle {color:#687887; font-size:.9rem; margin-bottom:1.1rem;}
    .lg-section {font-size:1.05rem; font-weight:700; color:#1E3347; padding-top:.35rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 세션 상태
# ============================================================
def init_state():
    defaults = {
        "serial_conn": None,
        "serial_port": None,
        "samples": deque(maxlen=3600),
        "last_error": "",
        "sample_count": 0,
        "ai_analyzer": None,
        "ai_error": "",
        "latest_ai": {},
        "ai_10m_analyzer": None,
        "ai_10m_error": "",
        "ai_10m_runtime_error": "",
        "latest_ai_10m": {},
        "session_started_at": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_state()


def local_now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def daily_log_path(timestamp: datetime | None = None) -> Path:
    current = timestamp or datetime.now().astimezone()
    return LOG_DIR / f"labguardian_{current:%Y%m%d}.csv"


def append_csv_row(path: Path, row: dict, fieldnames: list[str]) -> None:
    is_new = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def append_log(row: dict) -> None:
    """날짜별 CSV에 측정값을 자동 누적 저장합니다."""
    timestamp = pd.to_datetime(row["received_at"], errors="coerce")
    path = daily_log_path(timestamp.to_pydatetime() if pd.notna(timestamp) else None)
    append_csv_row(path, row, LOG_COLUMNS)


def append_ai_log(sensor: str, prediction: dict) -> None:
    row = {
        "predicted_at": local_now_iso(),
        "sensor": sensor,
        "predicted_label": prediction.get("predicted_label", ""),
        "probabilities": json.dumps(prediction.get("probabilities", {}), ensure_ascii=False),
        "input_points": prediction.get("input_points", ""),
        "warning": prediction.get("warning", ""),
    }
    fields = ["predicted_at", "sensor", "predicted_label", "probabilities", "input_points", "warning"]
    append_csv_row(AI_LOG_FILE, row, fields)


def append_ai_10m_log(sensor: str, prediction: dict) -> None:
    """10분 모델의 구간별 예측 결과를 별도 CSV에 저장합니다."""
    row = {
        "predicted_at": local_now_iso(),
        "sensor": sensor,
        "predicted_label": prediction.get("predicted_label", ""),
        "reason": prediction.get("reason", ""),
        "model_used": prediction.get("model_used", False),
        "probabilities": json.dumps(
            prediction.get("probabilities", {}), ensure_ascii=False
        ),
        "input_points": prediction.get("input_points", ""),
        "window_start": prediction.get("window_start", ""),
        "window_end": prediction.get("window_end", ""),
        "model_name": prediction.get("model_name", ""),
        "warning": prediction.get("warning", ""),
    }
    fields = [
        "predicted_at", "sensor", "predicted_label", "reason",
        "model_used", "probabilities", "input_points",
        "window_start", "window_end", "model_name", "warning",
    ]
    append_csv_row(AI_10M_LOG_FILE, row, fields)


def load_measurement_history() -> pd.DataFrame:
    """신규 날짜별 파일과 과거 세션별 파일을 모두 읽습니다."""
    files = sorted(LOG_DIR.glob("*.csv"))
    frames = []
    for file in files:
        if file.name in {AI_LOG_FILE.name, AI_10M_LOG_FILE.name}:
            continue
        try:
            frame = pd.read_csv(file, encoding="utf-8-sig")
            if not set(LOG_COLUMNS).issubset(frame.columns):
                continue
            frames.append(frame[LOG_COLUMNS].copy())
        except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError):
            continue

    if not frames:
        return pd.DataFrame(columns=[*LOG_COLUMNS, "_time"])

    data = pd.concat(frames, ignore_index=True)
    data["_time"] = pd.to_datetime(data["received_at"], errors="coerce", utc=True)
    data = data.dropna(subset=["_time"])
    for col in SENSOR_COLUMNS + ["arduino_ms"]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=SENSOR_COLUMNS)
    local_tz = datetime.now().astimezone().tzinfo
    data["_time"] = data["_time"].dt.tz_convert(local_tz)
    data = data.drop_duplicates(subset=["received_at", "arduino_ms", *SENSOR_COLUMNS])
    return data.sort_values("_time").reset_index(drop=True)


def load_ai_history() -> pd.DataFrame:
    """24시간·10분 모델의 예측 로그를 하나의 이력 데이터프레임으로 합칩니다."""
    frames = []

    for path, model_window in (
        (AI_LOG_FILE, "24시간"),
        (AI_10M_LOG_FILE, "10분"),
    ):
        if not path.exists():
            continue
        try:
            data = pd.read_csv(path, encoding="utf-8-sig")
            if "predicted_at" not in data.columns:
                continue
            if "sensor" not in data.columns or "predicted_label" not in data.columns:
                continue
            data["model_window"] = model_window
            data["_time"] = pd.to_datetime(
                data["predicted_at"], errors="coerce", utc=True
            )
            data = data.dropna(subset=["_time"])
            data["_time"] = data["_time"].dt.tz_convert(
                datetime.now().astimezone().tzinfo
            )
            frames.append(data)
        except (
            OSError, pd.errors.EmptyDataError,
            pd.errors.ParserError, UnicodeDecodeError,
        ):
            continue

    if not frames:
        return pd.DataFrame(
            columns=[
                "predicted_at", "sensor", "predicted_label",
                "probabilities", "input_points", "warning",
                "model_window", "_time",
            ]
        )

    return pd.concat(frames, ignore_index=True, sort=False).sort_values(
        "_time"
    ).reset_index(drop=True)


def close_serial() -> None:
    conn = st.session_state.serial_conn
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    st.session_state.serial_conn = None
    st.session_state.serial_port = None

    # 연결이 끊긴 상태의 일부 데이터와 재연결 후 데이터를 섞지 않습니다.
    for key in ("ai_analyzer", "ai_10m_analyzer"):
        analyzer = st.session_state.get(key)
        if analyzer is not None:
            try:
                analyzer.reset()
            except Exception:
                pass


def available_ports() -> list[str]:
    return [port.device for port in list_ports.comports()]


def parse_line(raw: bytes):
    try:
        parts = raw.decode("utf-8", errors="ignore").strip().split(",")
        if len(parts) != 4:
            return None
        arduino_ms, mq3, mq9, mq135 = map(int, parts)
        if not all(0 <= value <= 1023 for value in (mq3, mq9, mq135)):
            return None
        return arduino_ms, mq3, mq9, mq135
    except (ValueError, TypeError):
        return None


def initialize_ai() -> None:
    """24시간 모델과 10분 모델을 각각 초기화합니다. 한쪽 실패가 다른 쪽을 막지 않습니다."""
    # 기존 24시간 모델
    try:
        from live_inference import LiveAnalyzer

        st.session_state.ai_analyzer = LiveAnalyzer(
            predict_every_seconds=60
        )
        st.session_state.ai_error = ""
    except Exception as exc:
        st.session_state.ai_analyzer = None
        st.session_state.ai_error = str(exc)

    # 신규 10분 모델 어댑터
    try:
        from ten_min_inference import TenMinuteLiveAnalyzer

        st.session_state.ai_10m_analyzer = TenMinuteLiveAnalyzer()
        st.session_state.ai_10m_error = ""
    except Exception as exc:
        st.session_state.ai_10m_analyzer = None
        st.session_state.ai_10m_error = str(exc)


if (
    (st.session_state.ai_analyzer is None and not st.session_state.ai_error)
    or (
        st.session_state.ai_10m_analyzer is None
        and not st.session_state.ai_10m_error
    )
):
    initialize_ai()


# ============================================================
# 보고서 계산 함수
# ============================================================
def filter_period(data: pd.DataFrame, start_date: date, end_date: date) -> pd.DataFrame:
    if data.empty:
        return data.copy()
    start = pd.Timestamp(start_date).tz_localize(datetime.now().astimezone().tzinfo)
    end = (pd.Timestamp(end_date) + pd.Timedelta(days=1)).tz_localize(datetime.now().astimezone().tzinfo)
    return data[(data["_time"] >= start) & (data["_time"] < end)].copy()


def summarize_measurements(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sensor in SENSOR_COLUMNS:
        values = pd.to_numeric(data[sensor], errors="coerce").dropna()
        if values.empty:
            continue
        rows.append({
            "센서": SENSOR_LABELS[sensor],
            "측정 수": f"{len(values):,}",
            "평균 ADC": round(float(values.mean()), 2),
            "최솟값": int(values.min()),
            "최댓값": int(values.max()),
            "표준편차": round(float(values.std(ddof=0)), 2),
        })
    return pd.DataFrame(rows)


def coverage_summary(data: pd.DataFrame) -> tuple[str, str, float | None]:
    if data.empty:
        return "-", "-", None
    first = data["_time"].min()
    last = data["_time"].max()
    duration = max(0.0, (last - first).total_seconds())
    expected = max(1, int(duration) + 1)
    coverage = min(100.0, len(data) / expected * 100.0)
    return first.strftime("%Y-%m-%d %H:%M:%S"), last.strftime("%Y-%m-%d %H:%M:%S"), coverage


def hourly_summary(data: pd.DataFrame) -> pd.DataFrame:
    if data.empty:
        return pd.DataFrame()
    indexed = data.set_index("_time")
    hourly = indexed[SENSOR_COLUMNS].resample("1h").agg(["mean", "min", "max"])
    hourly.columns = [f"{sensor}_{stat}" for sensor, stat in hourly.columns]
    return hourly.reset_index()


def render_sensor_chart(data: pd.DataFrame, height: int = 340, show_date: bool = False):
    """실제 수신 시각을 시간축으로 사용하고 초 단위 툴팁을 제공합니다."""
    if data.empty:
        st.info("표시할 측정 데이터가 없습니다.")
        return
    frame = data[["_time", *SENSOR_COLUMNS]].copy() if "_time" in data.columns else data.copy()
    if "_time" not in frame.columns:
        frame["_time"] = pd.to_datetime(frame["received_at"], errors="coerce")
    frame = frame.dropna(subset=["_time"])
    long = frame.melt(id_vars="_time", value_vars=SENSOR_COLUMNS, var_name="sensor", value_name="ADC")
    long["센서"] = long["sensor"].map(SENSOR_LABELS)
    axis_format = "%m/%d %H:%M:%S" if show_date else "%H:%M:%S"
    chart = alt.Chart(long).mark_line(clip=True).encode(
        x=alt.X("_time:T", title="측정 시각", axis=alt.Axis(format=axis_format, labelAngle=-35, tickCount=8)),
        y=alt.Y("ADC:Q", title="ADC", scale=alt.Scale(domain=[0, 1023])),
        color=alt.Color("센서:N", title="센서"),
        tooltip=[alt.Tooltip("_time:T", title="측정 시각", format="%Y-%m-%d %H:%M:%S"), alt.Tooltip("센서:N"), alt.Tooltip("ADC:Q", format=".0f")],
    ).properties(height=height).interactive()
    st.altair_chart(chart, use_container_width=True)


def detect_adc_patterns(data: pd.DataFrame) -> pd.DataFrame:
    """센서별 기준선 대비 상승 구간을 찾아 시간대별 관찰 패턴으로 요약합니다.

    이 통계적 탐지 결과는 가스 농도/노출 판정이 아니라 ADC 상승 구간 후보입니다.
    """
    columns = ["센서", "시작", "종료", "지속 시간", "패턴", "기준 ADC", "구간 최고 ADC"]
    if data.empty:
        return pd.DataFrame(columns=columns)
    events = []
    for sensor in SENSOR_COLUMNS:
        part = data[["_time", sensor]].dropna().sort_values("_time").copy()
        if len(part) < 5:
            continue
        vals = part[sensor].astype(float)
        baseline = float(vals.median())
        mad = float((vals - baseline).abs().median())
        threshold = baseline + max(8.0, 3.0 * 1.4826 * mad)
        active = vals > threshold
        # 짧은 센서 잡음은 제외하고, 2초 이하의 짧은 공백은 하나의 구간으로 연결
        active_arr = active.to_numpy()
        times = part["_time"].to_numpy()
        idx = [i for i, flag in enumerate(active_arr) if flag]
        if not idx:
            continue
        groups = [[idx[0]]]
        for i in idx[1:]:
            gap = (pd.Timestamp(times[i]) - pd.Timestamp(times[groups[-1][-1]])).total_seconds()
            if gap <= 3:
                groups[-1].append(i)
            else:
                groups.append([i])
        for group in groups:
            start_t = pd.Timestamp(times[group[0]])
            end_t = pd.Timestamp(times[group[-1]])
            duration = max(1.0, (end_t - start_t).total_seconds())
            if len(group) < 3 and duration < 2:
                continue
            peak = float(vals.iloc[group].max())
            events.append({
                "센서": SENSOR_LABELS[sensor],
                "시작": start_t.strftime("%H:%M:%S"),
                "종료": end_t.strftime("%H:%M:%S"),
                "지속 시간": f"{duration:.0f}초",
                "패턴": "지속 상승 구간" if duration >= 30 else "일시적 상승 구간",
                "기준 ADC": round(baseline, 1),
                "구간 최고 ADC": round(peak, 1),
                "_start": start_t,
                "_duration_s": duration,
            })
    if not events:
        return pd.DataFrame(columns=columns)
    result = pd.DataFrame(events).sort_values("_start")
    # 같은 센서에서 하루/주간 중 3회 이상 분리된 상승 구간이 나오면 반복 패턴으로 표시
    repeated_sensors = set(result.groupby("센서").size().loc[lambda counts: counts >= 3].index)
    if repeated_sensors:
        result.loc[result["센서"].isin(repeated_sensors), "패턴"] = "반복 상승 구간"
    return result


def pattern_recommendations(events: pd.DataFrame) -> list[str]:
    if events.empty:
        return ["이번 측정 구간에서 설정된 기준선 대비 뚜렷한 ADC 상승 구간은 확인되지 않았습니다.",
                "센서 영점·기준선 변화와 환기 상태를 정기적으로 확인하고, 측정을 지속해 장기 패턴을 비교하세요."]
    advice = ["상승 구간의 시작·종료 시각에 수행한 실험과 사용 장비를 실험일지와 대조하세요.",
              "해당 시간대의 환기 설비 작동 및 센서 주변 환경 변화를 확인하세요."]
    if len(events) >= 3:
        advice.append("비슷한 상승 구간이 반복되는지 확인하고, 반복된다면 발생 시간과 실험 조건을 기록하세요.")
    if (events["_duration_s"] >= 30).any():
        advice.append("상대적으로 오래 지속된 상승 구간은 원인을 확인하고, 필요 시 기관의 가스 안전 절차에 따라 점검하세요.")
    return advice


def build_report_pdf(title: str, period_label: str, data: pd.DataFrame, events: pd.DataFrame,
                     ai_data: pd.DataFrame, weekly: bool = False) -> bytes:
    """요약·패턴 중심의 PDF 보고서를 메모리에서 생성합니다."""
    from io import BytesIO
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import mm
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, KeepTogether
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont

    # Windows의 맑은 고딕이 있으면 한글 폰트로 사용
    font_candidates = [Path("C:/Windows/Fonts/malgun.ttf"), Path("C:/Windows/Fonts/malgunbd.ttf")]
    regular = next((f for f in font_candidates if f.exists()), None)
    if regular:
        try:
            pdfmetrics.registerFont(TTFont("LGKorean", str(regular)))
            font_name = "LGKorean"
        except Exception:
            font_name = "Helvetica"
    else:
        font_name = "Helvetica"

    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=17*mm, leftMargin=17*mm, topMargin=16*mm, bottomMargin=16*mm)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="LGTitle", parent=styles["Title"], fontName=font_name, fontSize=17, leading=22, textColor=colors.HexColor("#17324A"), alignment=TA_LEFT, spaceAfter=5))
    styles.add(ParagraphStyle(name="LGBody", parent=styles["BodyText"], fontName=font_name, fontSize=9, leading=14, spaceAfter=4))
    styles.add(ParagraphStyle(name="LGHead", parent=styles["Heading2"], fontName=font_name, fontSize=11, leading=15, textColor=colors.HexColor("#24445F"), spaceBefore=9, spaceAfter=5))
    styles.add(ParagraphStyle(name="LGSmall", parent=styles["BodyText"], fontName=font_name, fontSize=7.5, leading=11, textColor=colors.HexColor("#586675")))
    story = [Paragraph("LabGuardian™ | " + title, styles["LGTitle"]),
             Paragraph("보고 기간: " + period_label, styles["LGBody"])]
    if data.empty:
        story.append(Paragraph("해당 기간에 저장된 측정 데이터가 없습니다.", styles["LGBody"]))
    else:
        start_text, end_text, coverage = coverage_summary(data)
        story += [Paragraph("1. 측정 개요", styles["LGHead"]),
                  Paragraph(f"실제 측정 범위: {start_text} ~ {end_text}<br/>기록 수: {len(data):,}행 · 측정 일수: {data['_time'].dt.date.nunique()}일 · 1초 기준 커버리지 추정: {coverage:.1f}%" if coverage is not None else f"실제 측정 범위: {start_text} ~ {end_text}", styles["LGBody"]),
                  Paragraph("2. 관찰된 ADC 상승 패턴", styles["LGHead"])]
        if events.empty:
            story.append(Paragraph("설정된 통계 기준선보다 뚜렷하게 높은 ADC 상승 구간이 탐지되지 않았습니다.", styles["LGBody"]))
        else:
            rows = [["센서", "시작", "종료", "지속", "관찰 패턴", "최고 ADC"]]
            for _, row in events.head(25).iterrows():
                rows.append([str(row["센서"]), str(row["시작"]), str(row["종료"]), str(row["지속 시간"]), str(row["패턴"]), str(row["구간 최고 ADC"])])
            tbl = Table(rows, repeatRows=1, colWidths=[22*mm, 20*mm, 20*mm, 17*mm, 35*mm, 22*mm])
            tbl.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#EAF0F5")),("TEXTCOLOR",(0,0),(-1,0),colors.HexColor("#17324A")),("FONTNAME",(0,0),(-1,-1),font_name),("FONTSIZE",(0,0),(-1,-1),7.5),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#D8E0E7")),("VALIGN",(0,0),(-1,-1),"MIDDLE"),("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#F8FAFC")]),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
            story.append(tbl)
            if len(events) > 25:
                story.append(Paragraph(f"그 외 {len(events)-25}개 구간은 PDF 요약에서 생략했습니다. 원본 CSV에서 전체 기록을 확인할 수 있습니다.", styles["LGSmall"]))
        if weekly:
            story.append(Paragraph("3. 일별 패턴 요약", styles["LGHead"]))
            daily_rows = [["날짜", "탐지 구간", "지속 상승"]]
            for day, group in events.groupby(events["_start"].dt.date) if not events.empty else []:
                daily_rows.append([str(day), str(len(group)), str(int((group["_duration_s"] >= 30).sum()))])
            if len(daily_rows) == 1:
                story.append(Paragraph("주간에 탐지된 상승 구간이 없습니다.", styles["LGBody"]))
            else:
                tbl = Table(daily_rows, repeatRows=1, colWidths=[35*mm, 35*mm, 35*mm])
                tbl.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#EAF0F5")),("FONTNAME",(0,0),(-1,-1),font_name),("FONTSIZE",(0,0),(-1,-1),8),("GRID",(0,0),(-1,-1),.35,colors.HexColor("#D8E0E7")),("TOPPADDING",(0,0),(-1,-1),5),("BOTTOMPADDING",(0,0),(-1,-1),5)]))
                story.append(tbl)
        story.append(Paragraph("4. 예방 및 권장 조치", styles["LGHead"]))
        for advice in pattern_recommendations(events):
            story.append(Paragraph("• " + advice, styles["LGBody"]))
        if not ai_data.empty:
            group_columns = ["model_window", "sensor", "predicted_label"]
            if "model_window" not in ai_data.columns:
                ai_data = ai_data.copy()
                ai_data["model_window"] = "24시간"
            counts = ai_data.groupby(group_columns).size().reset_index(name="횟수")
            story.append(Paragraph("5. AI 패턴 분류 참고 기록", styles["LGHead"]))
            for _, row in counts.iterrows():
                sensor_label = SENSOR_LABELS.get(row["sensor"], row["sensor"])
                story.append(Paragraph(
                    f"{row['model_window']} 모델 · {sensor_label}: "
                    f"{row['predicted_label']} — {row['횟수']}회",
                    styles["LGBody"],
                ))
    story += [Spacer(1, 8), Paragraph("해석상 주의: 본 보고서의 패턴은 원시 ADC의 통계적 상승 구간입니다. ADC는 ppm으로 보정된 가스 농도가 아니므로 실제 노출·위험·안전 여부를 확정하지 않습니다. 센서의 기준선과 환경 영향에 따라 오탐 또는 미탐이 발생할 수 있습니다. 현재 AI 모델은 합성 데이터 기반 분류 결과이며 실제 현장 성능이 검증된 안전 판정기가 아닙니다.", styles["LGSmall"])]
    doc.build(story)
    return buffer.getvalue()


def dataframe_to_markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "데이터 없음"
    headers = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        cells = [str(value).replace("|", "\\|").replace("\n", " ") for value in values]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def make_report_markdown(title: str, period_label: str, data: pd.DataFrame, ai_data: pd.DataFrame) -> str:
    if data.empty:
        return f"# {title}\n\n기간: {period_label}\n\n해당 기간에 저장된 측정 데이터가 없습니다."
    start_text, end_text, coverage = coverage_summary(data)
    stats = summarize_measurements(data)
    lines = [
        f"# LabGuardian | {title}",
        f"**측정 기간:** {period_label}",
        f"**실제 기록 범위:** {start_text} ~ {end_text}",
        "",
        "## 1. 측정 개요",
        f"- 총 기록 행 수: {len(data):,}",
        f"- 기록된 측정 시작: {start_text}",
        f"- 기록된 측정 종료: {end_text}",
        f"- 1초 간격 기준 단순 데이터 커버리지 추정: {coverage:.1f}%" if coverage is not None else "- 데이터 커버리지: 계산 불가",
        "",
        "## 2. 센서별 측정 통계 (ADC 원시값)",
        dataframe_to_markdown(stats) if not stats.empty else "측정 통계 없음",
        "",
        "## 3. AI 패턴 분류 기록",
    ]
    if not ai_data.empty:
        columns = ["predicted_at", "model_window", "sensor", "predicted_label"]
        if "model_window" not in ai_data.columns:
            ai_data = ai_data.copy()
            ai_data["model_window"] = "24시간"
        view = ai_data[columns].copy()
        lines.append(dataframe_to_markdown(view))
    else:
        lines.append("해당 기간에 저장된 AI 분류 결과가 없습니다.")
    lines += [
        "",
        "## 4. 해석 및 제한사항",
        "- 본 보고서는 저장된 ADC 원시 측정값의 통계 요약입니다.",
        "- ADC 값은 가스 농도(ppm)로 보정된 값이 아니며, 이 보고서만으로 노출 수준이나 안전 여부를 판정할 수 없습니다.",
        "- 데이터 커버리지는 기록 간격이 정확히 1초였다고 가정한 단순 추정치이며, 장비 검증 결과가 아닙니다.",
        "- AI 분류가 포함된 경우에도 현재 모델은 합성 데이터로 학습되었으므로 실제 가스 검출 성능을 입증하지 않습니다.",
    ]
    return "\n".join(lines)


# ============================================================
# 상단 헤더 및 사이드바
# ============================================================
st.markdown('<div class="lg-eyebrow">LABORATORY MONITORING SYSTEM</div>', unsafe_allow_html=True)
st.title("Arduino_LabGuardian")
st.caption("Arduino Mega 2560 · MQ-3 / MQ-9 / MQ-135 · 1 Hz data acquisition")

with st.sidebar:
    st.markdown("## 장비 연결")
    ports = available_ports()
    selected_port = st.selectbox(
        "Arduino 포트",
        options=ports if ports else ["포트를 찾을 수 없습니다"],
        help="Arduino Mega 2560이 연결된 COM 포트를 선택하세요.",
    )
    baud = st.selectbox("통신 속도", [9600], index=0)
    is_connected = st.session_state.serial_conn is not None

    if not is_connected:
        if st.button("Arduino 연결", type="primary", use_container_width=True, disabled=not ports):
            try:
                conn = serial.Serial(selected_port, baud, timeout=0)
                time.sleep(2)
                conn.reset_input_buffer()
                st.session_state.serial_conn = conn
                st.session_state.serial_port = selected_port
                st.session_state.samples.clear()
                st.session_state.sample_count = 0
                st.session_state.last_error = ""
                st.session_state.session_started_at = local_now_iso()

                # 새 연결 세션에서는 두 모델 모두 새 구간부터 수집합니다.
                for key in ("ai_analyzer", "ai_10m_analyzer"):
                    analyzer = st.session_state.get(key)
                    if analyzer is not None:
                        analyzer.reset()
                st.session_state.latest_ai = {}
                st.session_state.latest_ai_10m = {}
                st.session_state.ai_10m_runtime_error = ""
                st.rerun()
            except Exception as exc:
                st.session_state.last_error = str(exc)
    else:
        st.success(f"연결됨: {st.session_state.serial_port}")
        if st.button("연결 해제", use_container_width=True):
            close_serial()
            st.rerun()

    st.divider()
    st.markdown("**자동 저장 상태**")
    st.caption(f"측정 데이터: `{LOG_DIR}`")
    st.caption("날짜별 CSV 자동 저장 · 기존 CSV 자동 인식")
    st.caption("화면 그래프: 최근 1시간")
    if st.session_state.last_error:
        st.error(f"연결/수집 오류: {st.session_state.last_error}")
    if st.session_state.ai_error:
        st.warning(f"24시간 AI 모델 초기화 오류: {st.session_state.ai_error}")
    if st.session_state.ai_10m_error:
        st.warning(f"10분 AI 모델 초기화 오류: {st.session_state.ai_10m_error}")


# ============================================================
# 탭
# ============================================================
tab_live, tab_history, tab_daily, tab_weekly = st.tabs([
    "실시간 모니터링", "측정 이력", "일일 보고서", "주간 보고서"
])


# ============================================================
# 실시간 모니터링
# ============================================================
with tab_live:
    st.markdown("### 실시간 센서 모니터링")
    st.caption("수신된 ADC 값은 즉시 화면에 반영되며, 날짜별 CSV 파일에 자동 저장됩니다.")

    @st.fragment(run_every="1s")
    def live_panel():
        conn = st.session_state.serial_conn
        if conn is not None:
            try:
                while conn.in_waiting:
                    parsed = parse_line(conn.readline())
                    if parsed is None:
                        continue
                    arduino_ms, mq3, mq9, mq135 = parsed
                    row = {
                        "received_at": local_now_iso(),
                        "arduino_ms": arduino_ms,
                        "mq3": mq3,
                        "mq9": mq9,
                        "mq135": mq135,
                    }
                    st.session_state.samples.append(row)
                    st.session_state.sample_count += 1
                    append_log(row)

                    # 동일한 아두이노 측정값을 두 모델에 전달합니다.
                    # 시리얼 포트는 이 앱에서 한 번만 열고 읽습니다.
                    analyzer_24h = st.session_state.ai_analyzer
                    analyzer_10m = st.session_state.ai_10m_analyzer
                    sample_time = datetime.now().astimezone()

                    for sensor, value in (
                        ("mq3", mq3),
                        ("mq9", mq9),
                        ("mq135", mq135),
                    ):
                        # 24시간 패턴 모델
                        if analyzer_24h is not None:
                            try:
                                prediction_24h = analyzer_24h.update(
                                    sensor, value
                                )
                                if prediction_24h is not None:
                                    st.session_state.latest_ai[sensor] = prediction_24h
                                    append_ai_log(sensor, prediction_24h)
                            except Exception as exc:
                                st.session_state.ai_error = str(exc)

                        # 10분 패턴 모델: 센서별 600개 샘플 단위
                        if analyzer_10m is not None:
                            try:
                                prediction_10m = analyzer_10m.update(
                                    sensor, value, sample_time=sample_time
                                )
                                if prediction_10m is not None:
                                    st.session_state.latest_ai_10m[sensor] = prediction_10m
                                    append_ai_10m_log(sensor, prediction_10m)
                                    st.session_state.ai_10m_runtime_error = ""
                            except Exception as exc:
                                st.session_state.ai_10m_runtime_error = str(exc)
                                # 해당 센서의 실패 구간만 초기화하고 다른 센서의 수집은 유지합니다.
                                try:
                                    analyzer_10m.reset_sensor(sensor)
                                except Exception:
                                    pass
            except Exception as exc:
                st.session_state.last_error = str(exc)
                close_serial()

        connected_now = st.session_state.serial_conn is not None
        st.caption(f"노트북 시스템 시각: {datetime.now().astimezone():%Y-%m-%d %H:%M:%S} · 측정 시각은 각 데이터 수신 시점에 기록됩니다.")
        c1, c2, c3 = st.columns(3)
        c1.metric("연결 상태", "연결됨" if connected_now else "연결 안 됨")
        c2.metric("이번 실행 수신 행", f"{st.session_state.sample_count:,}")
        c3.metric("기록 상태", "자동 저장 중" if connected_now else "대기 중")

        if st.session_state.samples:
            live_df = pd.DataFrame(list(st.session_state.samples))
            live_df["received_at"] = pd.to_datetime(live_df["received_at"], errors="coerce")
            latest = live_df.iloc[-1]
            m1, m2, m3 = st.columns(3)
            m1.metric("MQ-3 · ADC", int(latest["mq3"]))
            m2.metric("MQ-9 · ADC", int(latest["mq9"]))
            m3.metric("MQ-135 · ADC", int(latest["mq135"]))
            live_df["_time"] = live_df["received_at"]
            st.markdown("#### 최근 1시간 ADC 변화 · 실제 측정 시각")
            render_sensor_chart(live_df, height=340)
            with st.expander("최근 수신 데이터 확인"):
                st.dataframe(live_df.tail(30), use_container_width=True, hide_index=True)
        else:
            st.info("Arduino를 연결하면 센서값과 실시간 그래프가 표시됩니다.")

        st.markdown("#### 10분 AI 패턴 분류")
        st.caption(
            "센서별 600개 샘플(약 10분)이 모이면 구간을 분류합니다. "
            "학습 데이터 단위에 맞춰 10분씩 겹치지 않는 구간으로 분석합니다."
        )
        if st.session_state.ai_10m_error:
            st.warning(
                f"10분 AI 모델을 불러오지 못했습니다: "
                f"{st.session_state.ai_10m_error}"
            )
        elif st.session_state.ai_10m_runtime_error:
            st.warning(
                f"10분 AI 실행 오류: {st.session_state.ai_10m_runtime_error}"
            )
        elif st.session_state.ai_10m_analyzer is None:
            st.info("10분 AI 모델을 초기화하지 못했습니다.")
        else:
            ten_cols = st.columns(3)
            for col, sensor in zip(ten_cols, SENSOR_COLUMNS):
                result = st.session_state.latest_ai_10m.get(sensor)
                collected = st.session_state.ai_10m_analyzer.buffer_length(sensor)
                with col:
                    st.markdown(f"**{SENSOR_LABELS[sensor]}**")
                    if result is not None:
                        st.metric(
                            "최근 10분 분류",
                            result.get("predicted_label", "-"),
                        )
                        st.caption(
                            f"판별 사유: {result.get('reason', '-')}"
                        )
                        st.caption(
                            "AI 모델 사용: "
                            + ("예" if result.get("model_used") else "아니요 · 기준 게이트")
                        )
                        probabilities = result.get("probabilities", {})
                        if probabilities:
                            with st.expander("분류 확률"):
                                st.json(probabilities)
                        st.progress(min(collected / 600, 1.0))
                        st.caption(f"다음 구간 수집: {collected}/600")
                    else:
                        st.metric("10분 구간 수집", f"{collected}/600")
                        st.progress(min(collected / 600, 1.0))
                        st.caption("첫 10분 분류 결과 대기 중")

        st.markdown("#### 24시간 AI 패턴 분류")
        st.caption("센서별 86,400개 입력이 확보된 뒤 첫 분류가 수행됩니다. 이 모델은 합성 데이터 기반이며 실제 가스 농도나 안전 판정을 제공하지 않습니다.")
        if st.session_state.ai_error:
            st.warning(f"24시간 AI 모델 오류: {st.session_state.ai_error}")
        elif not st.session_state.latest_ai:
            st.info("센서별 24시간 데이터가 모이면 첫 AI 분류 결과가 표시됩니다.")
        else:
            ai_cols = st.columns(3)
            for col, sensor in zip(ai_cols, SENSOR_COLUMNS):
                result = st.session_state.latest_ai.get(sensor)
                with col:
                    st.markdown(f"**{SENSOR_LABELS[sensor]}**")
                    if result:
                        st.metric("분류 결과", result.get("predicted_label", "-"))
                        probs = result.get("probabilities", {})
                        if probs:
                            st.json(probs)
                    else:
                        st.caption("24시간 입력 대기 중")

        st.caption("주의: ADC는 원시 센서 출력값이며 ppm으로 보정된 값이 아닙니다. 본 화면과 AI 결과를 안전 판정 또는 대피 판단의 단독 근거로 사용하지 마세요.")

    live_panel()


# ============================================================
# 측정 이력 및 보고서 데이터 로드
# ============================================================
history_data = load_measurement_history()
ai_history = load_ai_history()

with tab_history:
    st.markdown("### 저장된 측정 이력")
    st.caption("앱을 다시 실행해도 live_logs 폴더의 기존 CSV를 자동으로 읽어옵니다. 신규 측정은 날짜별 파일에 계속 누적됩니다.")
    if history_data.empty:
        st.info("아직 저장된 측정 기록이 없습니다. Arduino를 연결해 데이터를 수집하면 이곳에 자동으로 누적됩니다.")
    else:
        min_day = history_data["_time"].min().date()
        max_day = history_data["_time"].max().date()
        h1, h2, h3 = st.columns(3)
        h1.metric("저장된 측정 행", f"{len(history_data):,}")
        h2.metric("기록 시작", min_day.strftime("%Y-%m-%d"))
        h3.metric("최근 기록", max_day.strftime("%Y-%m-%d"))

        selected_history_date = st.date_input(
            "조회할 날짜", value=max_day, min_value=min_day, max_value=max_day, key="history_date"
        )
        day_data = filter_period(history_data, selected_history_date, selected_history_date)
        if day_data.empty:
            st.warning("선택한 날짜에는 측정 기록이 없습니다.")
        else:
            first, last, coverage = coverage_summary(day_data)
            a, b, c = st.columns(3)
            a.metric("측정 시작", first.split(" ")[-1])
            b.metric("측정 종료", last.split(" ")[-1])
            c.metric("1초 기준 커버리지 추정", f"{coverage:.1f}%" if coverage is not None else "-")
            st.markdown("#### 센서별 ADC 기록")
            render_sensor_chart(day_data, height=360, show_date=False)
            st.markdown("#### 측정 통계")
            st.dataframe(summarize_measurements(day_data), use_container_width=True, hide_index=True)
            st.download_button(
                "선택 날짜 CSV 다운로드",
                data=day_data[LOG_COLUMNS].to_csv(index=False).encode("utf-8-sig"),
                file_name=f"LabGuardian_measurements_{selected_history_date:%Y%m%d}.csv",
                mime="text/csv",
            )
            with st.expander("원시 기록 보기"):
                st.dataframe(day_data[LOG_COLUMNS], use_container_width=True, hide_index=True)


# ============================================================
# 일일 보고서
# ============================================================
with tab_daily:
    st.markdown('<div class="lg-report-title">Daily Monitoring Report</div>', unsafe_allow_html=True)
    st.markdown('<div class="lg-report-subtitle">측정 행 나열 대신 시간대별 ADC 상승 패턴과 권장 조치를 요약합니다.</div>', unsafe_allow_html=True)
    if history_data.empty:
        st.info("보고서를 작성할 측정 데이터가 없습니다. 센서 측정을 시작하면 자동으로 보고서 데이터가 축적됩니다.")
    else:
        available_min = history_data["_time"].min().date()
        available_max = history_data["_time"].max().date()
        report_date = st.date_input("보고서 날짜", value=available_max, min_value=available_min, max_value=available_max, key="daily_report_date")
        report_data = filter_period(history_data, report_date, report_date)
        report_ai = ai_history[ai_history["_time"].dt.date == report_date].copy() if not ai_history.empty else ai_history.copy()
        if report_data.empty:
            st.warning("선택한 날짜에 저장된 측정 데이터가 없습니다.")
        else:
            events = detect_adc_patterns(report_data)
            start_text, end_text, coverage = coverage_summary(report_data)
            st.markdown("#### 01 · 측정 개요")
            r1, r2, r3 = st.columns(3)
            r1.metric("측정 시간", f"{start_text.split(' ')[-1]} ~ {end_text.split(' ')[-1]}")
            r2.metric("측정 데이터", f"{len(report_data):,}행")
            r3.metric("탐지된 상승 구간", f"{len(events)}건")
            st.caption(f"데이터 커버리지 단순 추정: {coverage:.1f}% · 실제 시각 기준 분석")

            st.markdown("#### 02 · 시간대별 ADC 상승 패턴")
            if events.empty:
                st.success("설정된 통계 기준선 대비 뚜렷한 ADC 상승 구간이 탐지되지 않았습니다.")
            else:
                display_events = events.drop(columns=["_start", "_duration_s"], errors="ignore")
                st.dataframe(display_events, use_container_width=True, hide_index=True)
            st.markdown("#### 03 · 센서 변화 추이")
            render_sensor_chart(report_data, height=300)

            st.markdown("#### 04 · 예방 및 권장 조치")
            for advice in pattern_recommendations(events):
                st.markdown(f"- {advice}")
            if not report_ai.empty:
                st.markdown("#### 05 · AI 분류 참고")
                if "model_window" not in report_ai.columns:
                    report_ai["model_window"] = "24시간"
                ai_counts = report_ai.groupby(
                    ["model_window", "sensor", "predicted_label"]
                ).size().reset_index(name="분류 횟수")
                ai_counts["센서"] = ai_counts["sensor"].map(SENSOR_LABELS).fillna(ai_counts["sensor"])
                st.dataframe(
                    ai_counts[["model_window", "센서", "predicted_label", "분류 횟수"]],
                    use_container_width=True, hide_index=True
                )
            st.warning("상승 구간은 ADC 통계 패턴일 뿐 실제 가스 노출을 의미하지 않습니다. ADC는 ppm으로 보정되지 않았으며, 센서 기준선·주변 환경에 따른 오탐과 미탐이 가능합니다.")

            pdf_bytes = build_report_pdf("일일 안전 분석 리포트", str(report_date), report_data, events, report_ai, weekly=False)
            st.download_button(
                "일일 리포트 PDF 다운로드",
                data=pdf_bytes,
                file_name=f"LabGuardian_Daily_Report_{report_date:%Y%m%d}.pdf",
                mime="application/pdf",
                type="primary",
            )


# ============================================================
# 주간 보고서
# ============================================================
with tab_weekly:
    st.markdown('<div class="lg-report-title">Weekly Monitoring Report</div>', unsafe_allow_html=True)
    st.markdown('<div class="lg-report-subtitle">일주일 동안 반복된 상승 패턴과 발생 시간대, 관리 권장사항을 요약합니다.</div>', unsafe_allow_html=True)
    if history_data.empty:
        st.info("주간 보고서를 작성할 측정 데이터가 없습니다.")
    else:
        available_min = history_data["_time"].min().date()
        available_max = history_data["_time"].max().date()
        anchor_date = st.date_input("기준 날짜 (해당 날짜가 포함된 주)", value=available_max, min_value=available_min, max_value=available_max, key="weekly_anchor_date")
        week_start = anchor_date - timedelta(days=anchor_date.weekday())
        week_end = week_start + timedelta(days=6)
        weekly_data = filter_period(history_data, week_start, week_end)
        weekly_ai = ai_history[(ai_history["_time"].dt.date >= week_start) & (ai_history["_time"].dt.date <= week_end)].copy() if not ai_history.empty else ai_history.copy()
        st.caption(f"보고 기간: {week_start:%Y-%m-%d} (월) ~ {week_end:%Y-%m-%d} (일)")
        if weekly_data.empty:
            st.warning("선택한 주간에 저장된 측정 데이터가 없습니다.")
        else:
            events = detect_adc_patterns(weekly_data)
            start_text, end_text, coverage = coverage_summary(weekly_data)
            w1, w2, w3 = st.columns(3)
            w1.metric("측정 일수", f"{weekly_data['_time'].dt.date.nunique()}일")
            w2.metric("탐지된 상승 구간", f"{len(events)}건")
            w3.metric("측정 범위", f"{start_text.split(' ')[0]} ~ {end_text.split(' ')[0]}")

            st.markdown("#### 01 · 주요 상승 패턴")
            if events.empty:
                st.success("해당 주간에 설정된 통계 기준선 대비 뚜렷한 ADC 상승 구간이 탐지되지 않았습니다.")
            else:
                display_events = events.drop(columns=["_start", "_duration_s"], errors="ignore").copy()
                # 주간 표에는 날짜를 추가해 서로 다른 날짜의 같은 시각을 구분
                display_events.insert(1, "날짜", events["_start"].dt.strftime("%Y-%m-%d"))
                st.dataframe(display_events, use_container_width=True, hide_index=True)
            st.markdown("#### 02 · 날짜별 패턴 발생 현황")
            if events.empty:
                st.caption("집계할 상승 패턴이 없습니다.")
            else:
                daily_counts = events.assign(날짜=events["_start"].dt.strftime("%Y-%m-%d")).groupby("날짜").agg(상승_구간수=("센서", "size"), 지속_상승수=("_duration_s", lambda x: int((x >= 30).sum()))).reset_index()
                st.dataframe(daily_counts, use_container_width=True, hide_index=True)
            st.markdown("#### 03 · 주간 센서 추이")
            render_sensor_chart(weekly_data, height=320, show_date=True)
            st.markdown("#### 04 · 예방 및 권장 조치")
            for advice in pattern_recommendations(events):
                st.markdown(f"- {advice}")
            if not weekly_ai.empty:
                st.markdown("#### 05 · AI 분류 참고")
                if "model_window" not in weekly_ai.columns:
                    weekly_ai["model_window"] = "24시간"
                ai_counts = weekly_ai.groupby(
                    ["model_window", "sensor", "predicted_label"]
                ).size().reset_index(name="분류 횟수")
                ai_counts["센서"] = ai_counts["sensor"].map(SENSOR_LABELS).fillna(ai_counts["sensor"])
                st.dataframe(
                    ai_counts[["model_window", "센서", "predicted_label", "분류 횟수"]],
                    use_container_width=True, hide_index=True
                )
            st.warning("주간 패턴은 원시 ADC의 통계적 상승 구간입니다. 실제 가스 농도나 안전 상태를 판정하지 않습니다. 데이터가 없는 날짜는 미측정 또는 저장 누락일 수 있습니다.")

            pdf_bytes = build_report_pdf("주간 안전 분석 리포트", f"{week_start} ~ {week_end}", weekly_data, events, weekly_ai, weekly=True)
            st.download_button(
                "주간 리포트 PDF 다운로드",
                data=pdf_bytes,
                file_name=f"LabGuardian_Weekly_Report_{week_start:%Y%m%d}_{week_end:%Y%m%d}.pdf",
                mime="application/pdf",
                type="primary",
            )

st.divider()
st.caption("LabGuardian · Raw ADC monitoring and historical reporting. Sensor ADC values are not calibrated gas concentrations.")
