"""Streamlit entry point for HW#6."""

import csv
from io import BytesIO, StringIO
from pathlib import Path
import sys

import altair as alt
import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps

# The script can be launched from another working directory.
app_directory = str(Path(__file__).resolve().parent)
if app_directory not in sys.path:
    sys.path.insert(0, app_directory)

from counting import (
    ANALYSIS_SIZES, CIRCLES, COUNT_MODES, DEFAULT_MIN_AREA, MARKER_WATERSHED, MAX_SIDE, MORPH_MODES,
    NO_MORPH, OPEN_CLOSE, RODS, count_objects,
)
from segmentation import (
    AUTO, AUTO_CHANNEL, BLUR_MODES, CHANNELS, DARK_FOREGROUND, DARK_SURFACE_MARKS,
    FIXED_CHANNEL_MODES, GRAY, HW5,
    LEAVES, LIGHT_FOREGROUND, LOCAL, MANUAL, MEDIAN, MODES, NO_BLUR, POLARITIES, ROAD_LEAVES,
    SMALL_LEAVES, TOPHAT,
    default_leaf_window,
)


def read_image(uploaded, max_side=MAX_SIDE):
    """Read the upload in the same orientation and size used for processing."""
    with Image.open(uploaded) as source:
        resampling = (
            Image.Resampling.BILINEAR if source.mode.startswith("I;16") else Image.Resampling.BICUBIC
        )
        source.thumbnail((max_side, max_side), resampling)
        image = ImageOps.exif_transpose(source)
        if image.mode.startswith("I;16"):
            gray = (np.asarray(image, dtype=np.uint16) // 257).astype(np.uint8)
            return Image.fromarray(gray).convert("RGB")
        if "A" in image.getbands() or "transparency" in image.info:
            rgba = image.convert("RGBA")
            background = Image.new("RGB", rgba.size, "white")
            background.paste(rgba, mask=rgba.getchannel("A"))
            return background
        return image.convert("RGB")


def show_settings(image):
    options = {}
    with st.sidebar:
        with st.expander("전처리와 이진화", expanded=True):
            mode = st.selectbox("이진화 방식", MODES)
            options["mode"] = mode
            if mode not in FIXED_CHANNEL_MODES:
                options["channel"] = st.selectbox(
                    "사용 채널", CHANNELS,
                    help="채널을 직접 고르면 해당 채널로 이진화합니다. 낙엽 모드는 밝기와 Lab 색 차이를 함께 봅니다.",
                )
            else:
                options["channel"] = AUTO_CHANNEL

            blur = st.selectbox("노이즈 필터", BLUR_MODES)
            options["blur"] = blur
            if blur != NO_BLUR:
                options["filter_size"] = st.select_slider(
                    "필터 크기", options=(3, 5, 7, 9, 11, 13, 15), value=5,
                    format_func=lambda n: f"{n} × {n}",
                    help="도로 낙엽을 처리할 때는 잎 끝이 흐려지는 것을 줄이기 위해 기본 5×5 대신 3×3을 적용합니다.",
                )

            if mode == MANUAL:
                options["fixed_threshold"] = st.slider("임계값", 0, 255, 110)
                options["polarity"] = st.selectbox(
                    "전경 밝기", (LIGHT_FOREGROUND, DARK_FOREGROUND)
                )
            elif mode == LOCAL:
                options["polarity"] = st.selectbox("전경 밝기", POLARITIES)
                window = min(121, max(15, 2 * round(min(image.size) / 16) + 1))
                options["local_size"] = st.slider("주변 비교 범위", 15, 121, window, step=2)
                options["local_offset"] = st.slider("주변과의 최소 밝기 차이", 2, 35, 8)
            elif mode in (LEAVES, TOPHAT):
                window = default_leaf_window(image.size) if mode == LEAVES else 31
                options["local_size"] = st.slider("Top-hat 커널 크기", 9, 61, window, step=2)

            if mode not in (MANUAL, HW5, LOCAL):
                options["sensitivity"] = st.slider(
                    "검출 민감도", -20, 20, 0,
                    help="높이면 배경과 차이가 작은 픽셀도 후보에 포함됩니다.",
                )

        with st.expander("형태학과 계수", expanded=True):
            morphology = st.selectbox("형태학 연산", MORPH_MODES)
            options["morphology"] = morphology
            if morphology != NO_MORPH:
                options["morph_size"] = st.select_slider(
                    "형태학 커널 크기", options=(3, 5, 7, 9, 11), value=3,
                    format_func=lambda n: f"{n} × {n}",
                )
            options["count_method"] = st.selectbox("물체 분리와 계수", COUNT_MODES)
            if options["count_method"] == MARKER_WATERSHED or (
                mode == ROAD_LEAVES and options["count_method"] == AUTO
            ):
                options["marker_prominence"] = st.slider(
                    "마커 높이 기준", 0.6, 2.2, 1.0, step=0.1,
                    help="값을 낮추면 높이 차이가 작은 거리 변환 봉우리도 물체 중심 후보로 사용합니다.",
                )
            options["connectivity"] = st.radio(
                "연결 성분의 이웃 규칙", (4, 8), horizontal=True,
                format_func=lambda n: f"{n}방향",
                help="4방향은 상하좌우를, 8방향은 대각선까지 이웃으로 봅니다. 연결 성분과 Watershed에 적용됩니다.",
            )
            options["min_area"] = st.number_input(
                "최소 물체 면적 (px²)", min_value=1, max_value=10000, value=DEFAULT_MIN_AREA, step=5,
                help="처리 영상에서 지정한 픽셀 수보다 작은 영역은 제외합니다.",
            )
    return options


def png_bytes(pixels):
    buffer = BytesIO()
    Image.fromarray(pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def label_colors(labels):
    colors = np.stack(
        [50 + (labels * multiplier) % 185 for multiplier in (71, 113, 157)], axis=-1,
    ).astype(np.uint8)
    colors[labels == 0] = 0
    return colors


def histogram_chart(series, value_title, cutoff=None):
    rows = []
    for stage, pixels in series.items():
        counts = np.bincount(pixels.ravel(), minlength=256)
        rows.extend(
            {"value": value, "count": int(count), "stage": stage}
            for value, count in enumerate(counts)
        )
    value_axis = alt.X(
        "value:Q", title=value_title, scale=alt.Scale(domain=[0, 255], nice=False),
        axis=alt.Axis(values=[0, 32, 64, 96, 128, 160, 192, 224, 255]),
    )
    chart = alt.Chart(alt.InlineData(values=rows)).mark_line(interpolate="step").encode(
        x=value_axis,
        y=alt.Y("count:Q", title="픽셀 수"),
        color=alt.Color(
            "stage:N", title=None, sort=list(series),
            scale=alt.Scale(range=["#2563eb", "#0f766e"]),
            legend=alt.Legend(orient="top") if len(series) > 1 else None,
        ),
        tooltip=[
            alt.Tooltip("stage:N", title="처리 단계"),
            alt.Tooltip("value:Q", title="값"),
            alt.Tooltip("count:Q", title="픽셀 수", format=","),
        ],
    )
    if cutoff is not None:
        rule = alt.Chart(alt.InlineData(values=[{"value": cutoff}])).mark_rule(
            color="#dc2626", strokeDash=[5, 3], strokeWidth=2,
        ).encode(x=value_axis, tooltip=alt.Tooltip("value:Q", title="임계값"))
        chart = chart + rule
    st.altair_chart(chart.properties(height=225), theme=None)


def show_histograms(result):
    cutoff_on_score = (
        result.score is not None
        and result.threshold is not None
        and result.method != DARK_SURFACE_MARKS
    )
    value_title = "밝기 (0–255)" if result.channel_name == GRAY else f"{result.channel_name} 값 (0–255)"
    cutoff = None if cutoff_on_score else result.threshold
    with st.expander("히스토그램", expanded=True):
        histogram_chart({"필터 적용 전": result.channel, "필터 적용 후": result.filtered},
                        value_title, cutoff)
        if cutoff is not None:
            purpose = "어두운 바탕을 나눈 임계값" if result.method == DARK_SURFACE_MARKS else "이진화 임계값"
            st.caption(f"빨간 점선 · {purpose} {cutoff}")
        if cutoff_on_score:
            histogram_chart({"이진화 입력": result.score}, f"{result.score_name} (0–255)", result.threshold)
            st.caption(f"빨간 점선 · 점수 임계값 {result.threshold}")


def show_process(result):
    show_histograms(result)
    stages = [
        (f"입력 채널 · {result.channel_name}", result.channel),
        ("노이즈 필터 후", result.filtered),
    ]
    if result.background is not None:
        stages.append(("추정한 배경의 밝기와 색", result.background))
    if result.score is not None:
        stages.append((result.score_name, result.score))
    binary_caption = "이진 마스크"
    if result.threshold is not None and result.recovered is None and result.method != DARK_SURFACE_MARKS:
        binary_caption += f" · 임계값 {result.threshold}"
    label_caption = (
        "형상 검출 전 연결 성분" if result.counting_method in (CIRCLES, RODS) else "최종 라벨"
    )
    stages.extend(((binary_caption, result.binary), ("형태학 연산 후", result.cleaned)))
    if result.recovered is not None:
        stages.append(("배경 보정으로 추가한 물체 후보", result.recovered))
    if result.fine_details is not None:
        stages.append(("추가로 검출한 얇은 낙엽과 작은 조각", result.fine_details))
    if result.watershed is not None:
        trace = result.watershed
        distance = (255 * trace.distance / trace.distance.max()).astype(np.uint8)
        seeds = cv2.dilate((trace.markers > 0).astype(np.uint8), np.ones((5, 5), np.uint8))
        marker_image = np.repeat((result.grayscale // 2)[:, :, None], 3, axis=2)
        marker_image[seeds > 0] = (255, 196, 64)
        stages.extend((("분리한 영역의 거리 변환", distance), ("Watershed 마커 위치", marker_image)))
    if result.edge_refinement is not None:
        stages.extend((
            ("Canny 경계", result.edge_refinement.edges),
            ("추가하거나 합친 경계 영역", result.edge_refinement.accepted),
        ))
    stages.append((label_caption, label_colors(result.labels)))
    for start in range(0, len(stages), 3):
        row = stages[start:start + 3]
        for column, (caption, stage) in zip(st.columns(3), row):
            column.image(stage, caption=caption, width="stretch")


def show_measurements(result):
    if not result.measurements:
        st.info("검출된 물체가 없습니다.")
        return

    rows = []
    for obj in result.measurements:
        row = {
            "번호": obj.number,
            "중심 x (px)": round(obj.center_x, 1),
            "중심 y (px)": round(obj.center_y, 1),
        }
        if obj.area is not None:
            row["면적 (px²)"] = obj.area
        if obj.radius is not None:
            row["반지름 (px)"] = obj.radius
        if obj.length is not None:
            row["길이 (px)"] = round(obj.length, 1)
        rows.append(row)

    st.caption("처리 영상의 왼쪽 위가 좌표 (0, 0)입니다.")
    st.dataframe(rows, hide_index=True, width="stretch")
    buffer = StringIO()
    writer = csv.DictWriter(buffer, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)
    st.download_button("측정 CSV 저장", buffer.getvalue().encode("utf-8-sig"),
                       file_name="object_measurements.csv", mime="text/csv")


st.set_page_config(page_title="HW#6 Object Counting", layout="wide")
st.title("HW#6 Object Counting")
st.caption("전자공학과 4학년 박형진")

uploaded = st.file_uploader("물체를 셀 사진을 올려주세요",
                            type=["jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"])

if uploaded is not None:
    with st.sidebar:
        st.header("검출 설정")
        max_side = st.selectbox(
            "처리 해상도", ANALYSIS_SIZES, format_func=lambda n: f"긴 변 최대 {n} px",
            help="큰 사진의 작은 물체를 볼 때 해상도를 높일 수 있습니다. 면적은 처리 영상의 픽셀 기준입니다.",
        )
    try:
        image = read_image(uploaded, max_side)
    except (OSError, ValueError, Image.DecompressionBombError):
        st.error("사진을 열 수 없습니다. 이미지 파일을 확인하고 다시 올려주세요.")
        st.stop()

    options = show_settings(image)
    with st.spinner("물체를 분석하는 중…"):
        result = count_objects(np.asarray(image), max_side=max_side, **options)
    st.metric("검출된 물체", f"{result.count}개")
    st.caption(f"이진화 · {result.method}  |  계수 · {result.counting_method}")
    if result.method == SMALL_LEAVES:
        settings = [f"적용된 최소 면적 {result.effective_min_area} px²"]
        if options["blur"] == MEDIAN and options.get("filter_size") == 5:
            settings.append("중간값 필터 3×3")
        if options["morphology"] == OPEN_CLOSE and options.get("morph_size") == 3:
            settings.append("열기·닫기 생략")
        st.caption(" · ".join(settings))
    if result.edge_refinement is not None:
        refinement = result.edge_refinement
        st.caption(f"경계로 추가 {refinement.added}개 · 같은 윤곽의 중복 {refinement.merged}개 통합")
    if result.count == 0:
        st.info("검출 설정에서 이진화 방식이나 최소 물체 면적을 조정해 보세요.")

    overview, process, measurements = st.tabs(("계수 결과", "처리 단계", "물체별 측정"))
    with overview:
        original_col, mask_col, result_col = st.columns((1, 0.85, 1.6))
        with original_col:
            st.image(image, caption="처리용 입력 사진", width="stretch")
        with mask_col:
            st.image(result.mask, caption="분할 마스크", width="stretch")
        with result_col:
            st.image(result.annotated, caption="번호 표시 결과", width="stretch")
        st.download_button("번호 표시 이미지 저장", png_bytes(result.annotated),
                           file_name="object_count_result.png", mime="image/png")
    with process:
        show_process(result)
    with measurements:
        show_measurements(result)
