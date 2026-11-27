from __future__ import annotations

import csv
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st
import serial
from serial.tools import list_ports

BASE_DIR = Path(__file__).resolve().parent
LOG_DIR = BASE_DIR / "live_logs"
LOG_DIR.mkdir(exist_ok=True)
LOG_FILE = LOG_DIR / f"labguardian_{datetime.now():%Y%m%d_%H%M%S}.csv"

st.set_page_config(page_title="LabGuardian", page_icon="🧪", layout="wide")
st.title("🧪 LabGuardian | 실시간 가스 센서 모니터링")
st.caption("Arduino Mega · MQ-3 / MQ-9 / MQ-135 · 1초 간격 수집")

# Session state
if "serial_conn" not in st.session_state:
    st.session_state.serial_conn = None
if "serial_port" not in st.session_state:
    st.session_state.serial_port = None
if "samples" not in st.session_state:
    st.session_state.samples = deque(maxlen=3600)  # 화면에는 최근 1시간 표시
if "last_error" not in st.session_state:
    st.session_state.last_error = ""
if "sample_count" not in st.session_state:
    st.session_state.sample_count = 0
if "ai_analyzer" not in st.session_state:
    st.session_state.ai_analyzer = None
if "ai_error" not in st.session_state:
    st.session_state.ai_error = ""
if "latest_ai" not in st.session_state:
    st.session_state.latest_ai = {}

def available_ports():
    return [p.device for p in list_ports.comports()]

def close_serial():
    conn = st.session_state.serial_conn
    if conn is not None:
        try:
            conn.close()
        except Exception:
            pass
    st.session_state.serial_conn = None
    st.session_state.serial_port = None

def append_log(row):
    is_new = not LOG_FILE.exists()
    with LOG_FILE.open("a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["received_at", "arduino_ms", "mq3", "mq9", "mq135"]
        )
        if is_new:
            writer.writeheader()
        writer.writerow(row)

def parse_line(raw):
    try:
        parts = raw.decode("utf-8", errors="ignore").strip().split(",")
        if len(parts) != 4:
            return None
        arduino_ms, mq3, mq9, mq135 = map(int, parts)
        vals = [mq3, mq9, mq135]
        if not all(0 <= x <= 1023 for x in vals):
            return None
        return arduino_ms, mq3, mq9, mq135
    except (ValueError, TypeError):
        return None

def initialize_ai():
    try:
        from live_inference import LiveAnalyzer
        st.session_state.ai_analyzer = LiveAnalyzer(
            predict_every_seconds=60
        )
        st.session_state.ai_error = ""
    except Exception as exc:
        st.session_state.ai_analyzer = None
        st.session_state.ai_error = str(exc)

with st.sidebar:
    st.header("연결 설정")
    ports = available_ports()
    selected_port = st.selectbox(
        "Arduino 포트",
        options=ports if ports else ["포트를 찾을 수 없습니다"],
        help="Arduino Mega가 연결된 COM 포트를 선택하세요."
    )
    baud = st.selectbox("통신 속도", [9600], index=0)
    connected = st.session_state.serial_conn is not None

    if not connected:
        if st.button("Arduino 연결", type="primary", disabled=not ports):
            try:
                conn = serial.Serial(selected_port, baud, timeout=0)
                time.sleep(2)  # Mega reset after opening serial
                conn.reset_input_buffer()
                st.session_state.serial_conn = conn
                st.session_state.serial_port = selected_port
                st.session_state.samples.clear()
                st.session_state.sample_count = 0
                st.session_state.last_error = ""
                initialize_ai()
                st.rerun()
            except Exception as exc:
                st.session_state.last_error = str(exc)
    else:
        st.success(f"연결됨: {st.session_state.serial_port}")
        if st.button("연결 해제"):
            close_serial()
            st.rerun()

    st.divider()
    st.caption(f"CSV 저장 위치\n{LOG_FILE}")
    st.caption("화면 그래프: 최근 1시간")
    st.caption("CSV: 연결 후 수신한 전체 데이터")

if st.session_state.last_error:
    st.error(f"시리얼 연결 오류: {st.session_state.last_error}")

@st.fragment(run_every="1s")
def live_panel():
    conn = st.session_state.serial_conn
    new_rows = []

    if conn is not None:
        try:
            # Drain all currently available serial lines without blocking.
            while conn.in_waiting:
                raw = conn.readline()
                parsed = parse_line(raw)
                if parsed is None:
                    continue
                arduino_ms, mq3, mq9, mq135 = parsed
                received_at = datetime.now().astimezone().isoformat(timespec="seconds")
                row = {
                    "received_at": received_at,
                    "arduino_ms": arduino_ms,
                    "mq3": mq3,
                    "mq9": mq9,
                    "mq135": mq135,
                }
                new_rows.append(row)
                st.session_state.samples.append(row)
                st.session_state.sample_count += 1
                append_log(row)

                analyzer = st.session_state.ai_analyzer
                if analyzer is not None:
                    for sensor_key, value in (
                        ("mq3", mq3), ("mq9", mq9), ("mq135", mq135)
                    ):
                        prediction = analyzer.update(sensor_key, value)
                        if prediction is not None:
                            st.session_state.latest_ai[sensor_key] = prediction
        except Exception as exc:
            st.session_state.last_error = str(exc)
            close_serial()

    is_connected = st.session_state.serial_conn is not None
    c1, c2, c3 = st.columns(3)
    c1.metric("연결 상태", "연결됨" if is_connected else "연결 안 됨")
    c2.metric("누적 수신 행", f"{st.session_state.sample_count:,}")
    c3.metric("현재 기록", "저장 중" if is_connected else "대기 중")

    if st.session_state.samples:
        df = pd.DataFrame(list(st.session_state.samples))
        df["received_at"] = pd.to_datetime(df["received_at"])
        latest = df.iloc[-1]
        m1, m2, m3 = st.columns(3)
        m1.metric("MQ-3 ADC", int(latest["mq3"]))
        m2.metric("MQ-9 ADC", int(latest["mq9"]))
        m3.metric("MQ-135 ADC", int(latest["mq135"]))

        chart_df = df.set_index("received_at")[["mq3", "mq9", "mq135"]]
        st.subheader("실시간 ADC 변화")
        st.line_chart(chart_df, height=320)

        with st.expander("최근 수신 데이터"):
            st.dataframe(df.tail(20), use_container_width=True, hide_index=True)
    else:
        st.info("Arduino를 연결하면 센서값과 그래프가 여기에 표시됩니다.")

    st.subheader("AI 패턴 분류")
    st.caption(
        "현재 AI는 센서별 24시간(86,400개) 입력을 요구합니다. "
        "그 전까지는 분류 결과가 표시되지 않습니다."
    )
    if st.session_state.ai_error:
        st.warning(
            "AI 모델을 불러오지 못했습니다. 실시간 수집·CSV 저장·그래프는 "
            "계속 사용할 수 있습니다.\n\n"
            f"오류: {st.session_state.ai_error}"
        )
    elif st.session_state.ai_analyzer is None:
        st.info("AI 분석기가 초기화되지 않았습니다. 모델 파일과 설정 파일 위치를 확인하세요.")
    else:
        ai_results = st.session_state.latest_ai
        if not ai_results:
            st.info("센서별 24시간 데이터가 모이면 첫 AI 분류 결과가 표시됩니다.")
        else:
            cols = st.columns(3)
            for col, sensor in zip(cols, ("mq3", "mq9", "mq135")):
                result = ai_results.get(sensor)
                with col:
                    st.markdown(f"**{sensor.upper()}**")
                    if result:
                        st.write(f"분류: `{result['predicted_label']}`")
                        if result.get("probabilities"):
                            st.json(result["probabilities"])
                    else:
                        st.write("아직 24시간 입력이 완성되지 않았습니다.")

    st.caption(
        "주의: ADC는 원시 센서 출력값입니다. ppm 또는 안전/위험 농도로 "
        "검증된 값이 아니며, 이 화면을 안전 판정이나 대피 판단의 단독 근거로 "
        "사용하지 마세요."
    )

live_panel()
