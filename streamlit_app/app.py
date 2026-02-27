import io
import os
import time
from collections import Counter

import streamlit as st
from PIL import Image

from utils import (
    call_batch_predict_api,
    call_predict_api,
    check_health,
    draw_bboxes,
    fetch_metrics,
)

FASTAPI_URL = os.environ.get("FASTAPI_URL", "http://localhost:8080")

st.set_page_config(
    page_title="Upjao Agrotech | AI Inference",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State Init ────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state.history = []
if "total_objects" not in st.session_state:
    st.session_state.total_objects = 0
if "session_requests" not in st.session_state:
    st.session_state.session_requests = 0
if "session_errors" not in st.session_state:
    st.session_state.session_errors = 0
if "all_classes" not in st.session_state:
    st.session_state.all_classes = []
if "all_latencies" not in st.session_state:
    st.session_state.all_latencies = []

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }

    /* Gradient metric cards */
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #667eea0d, #764ba20d);
        border: 1px solid #e8e8e8;
        border-radius: 14px;
        padding: 18px 16px;
        transition: transform 0.2s;
    }
    div[data-testid="stMetric"]:hover { transform: translateY(-2px); box-shadow: 0 4px 20px #00000008; }
    div[data-testid="stMetric"] label { font-size: 0.82rem !important; color: #888 !important; text-transform: uppercase; letter-spacing: 0.5px; }
    div[data-testid="stMetric"] [data-testid="stMetricValue"] { font-size: 1.6rem !important; font-weight: 700 !important; }

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] { gap: 4px; }
    .stTabs [data-baseweb="tab"] { padding: 10px 20px; border-radius: 10px 10px 0 0; font-weight: 600; }

    /* Expander styling */
    details { border: 1px solid #e8e8e8 !important; border-radius: 12px !important; }
    details summary { font-weight: 600 !important; }

    /* Hide default Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}

    .glass-card {
        background: rgba(255,255,255,0.7);
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255,255,255,0.3);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 4px 30px rgba(0,0,0,0.04);
    }
</style>
""", unsafe_allow_html=True)


def _parse_metrics(raw: str) -> dict[str, float]:
    result = {}
    for line in raw.split("\n"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.rsplit(" ", 1)
        if len(parts) == 2:
            try:
                result[parts[0]] = float(parts[1])
            except ValueError:
                pass
    return result


def _gradient_card(value, label, gradient, text_color):
    return f"""
    <div style="background:linear-gradient(135deg,{gradient}); border-radius:16px; padding:24px 20px; text-align:center; min-height:110px; display:flex; flex-direction:column; justify-content:center; box-shadow:0 2px 16px rgba(0,0,0,0.04);">
        <p style="font-size:38px; font-weight:800; color:{text_color}; margin:0; line-height:1;">{value}</p>
        <p style="font-size:12px; color:#777; margin:6px 0 0; text-transform:uppercase; letter-spacing:1.2px;">{label}</p>
    </div>"""


def _record_prediction(result: dict, is_batch: bool = False):
    """Record a successful prediction to session metrics."""
    st.session_state.session_requests += 1
    if "error" in result:
        st.session_state.session_errors += 1
        return

    if is_batch:
        for r in result.get("results", []):
            dets = r.get("detections", [])
            st.session_state.total_objects += len(dets)
            st.session_state.all_classes.extend(d["class_name"] for d in dets)
            st.session_state.all_latencies.append(r.get("total_time_ms", 0))
    else:
        dets = result.get("detections", [])
        st.session_state.total_objects += len(dets)
        st.session_state.all_classes.extend(d["class_name"] for d in dets)
        st.session_state.all_latencies.append(result.get("total_time_ms", 0))

    st.session_state.history.append({
        "time": time.strftime("%H:%M:%S"),
        "type": "batch" if is_batch else "single",
        "objects": sum(len(r.get("detections", [])) for r in result.get("results", [])) if is_batch else len(result.get("detections", [])),
        "latency": result.get("total_time_ms", 0),
    })


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding:8px 0 4px;">
        <span style="font-size:40px;">🌾</span>
        <h2 style="margin:4px 0 0; font-size:1.3rem;">Upjao Agrotech</h2>
        <p style="color:#888; font-size:0.78rem; margin:0;">AI-Powered Object Detection</p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("")

    page = st.radio(
        "Navigate",
        ["🏠 About", "🔍 Single Predict", "📦 Batch Predict", "📊 Session Metrics", "💚 Health Dashboard"],
        label_visibility="collapsed",
    )

    st.divider()

    conf_threshold = st.slider("Confidence Threshold", 0.0, 1.0, 0.5, 0.05)

    st.divider()

    # Mini session stats
    st.caption("SESSION STATS")
    sc1, sc2 = st.columns(2)
    sc1.metric("Requests", st.session_state.session_requests)
    sc2.metric("Objects", st.session_state.total_objects)

    st.divider()

    health = check_health(FASTAPI_URL)
    if health and health.get("status") == "healthy":
        st.success("System Online", icon="✅")
    elif health:
        st.warning("Degraded", icon="⚠️")
    else:
        st.error("Offline", icon="🔴")


# ══════════════════════════════════════════════════════════════════════════════
#  ABOUT
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 About":
    # Hero
    st.markdown("""
    <div style="background:linear-gradient(135deg,#0f0c29,#302b63,#24243e); padding:48px 40px; border-radius:20px; margin-bottom:28px;">
        <h1 style="color:white; margin:0; font-size:2.4rem;">🌾 Upjao Agrotech</h1>
        <h3 style="color:#a8a4ce; margin:8px 0 16px; font-weight:400;">AI-Powered Image Inference Platform</h3>
        <p style="color:#9994c4; max-width:600px; line-height:1.7;">
            Production-ready, containerized object detection pipeline using YOLOv8 + NVIDIA Triton.
            Built with SOLID principles, async processing, and full observability.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Feature cards
    features = [
        ("🧠", "YOLOv8n Model", "3.2M params, 80 COCO classes, ONNX format, ~200ms per image on CPU"),
        ("⚡", "High Concurrency", "10+ simultaneous requests via async FastAPI + thread-pool inference dispatch"),
        ("🐳", "Containerized", "3-service Docker Compose: API gateway, inference engine, interactive UI"),
        ("📊", "Observable", "Prometheus metrics, structured JSON logging, health checks, latency tracking"),
        ("🔄", "Graceful Degradation", "Auto-fallback from Triton to local ONNX Runtime if server unavailable"),
        ("📦", "Batch Processing", "Process up to 8 images in a single inference call for higher throughput"),
    ]
    cols = st.columns(3)
    for i, (icon, title, desc) in enumerate(features):
        with cols[i % 3]:
            st.markdown(f"""
            <div style="border:1px solid #eee; border-radius:16px; padding:24px; margin-bottom:16px; min-height:160px;">
                <span style="font-size:32px;">{icon}</span>
                <h4 style="margin:10px 0 6px;">{title}</h4>
                <p style="color:#777; font-size:0.88rem; line-height:1.6;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")

    # Architecture
    st.markdown("### System Architecture")
    st.markdown("""
    <div style="background:#f8f9fb; border-radius:16px; padding:28px; font-family:monospace; font-size:0.85rem; line-height:2; overflow-x:auto;">
        <span style="color:#667eea;">Browser :8501</span> ──▶ <span style="color:#e67e22; font-weight:700;">FastAPI :8080</span> ──▶ <span style="color:#27ae60; font-weight:700;">Triton / ONNX RT</span> ──▶ <span style="color:#8e44ad;">YOLOv8n ONNX</span><br/>
        <span style="color:#999;">Streamlit UI</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style="color:#999;">/predict &nbsp;/batch</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style="color:#999;">CPU inference</span>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style="color:#999;">80-class detection</span><br/>
        &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<span style="color:#999;">/health &nbsp;/metrics</span>&nbsp;&nbsp;&nbsp;&nbsp;<span style="color:#999;">2 instances</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    # SOLID
    st.markdown("### Design Principles (SOLID + DRY)")
    solid = [
        ("S", "Single Responsibility", "Each service class does exactly one thing", "#e74c3c"),
        ("O", "Open/Closed", "Swap models by changing only Postprocessor + config", "#e67e22"),
        ("L", "Liskov Substitution", "TritonClient ↔ OnnxLocalClient are interchangeable", "#f1c40f"),
        ("I", "Interface Segregation", "Routers depend only on what they need via Depends()", "#27ae60"),
        ("D", "Dependency Inversion", "Services injected at startup, not hardcoded", "#3498db"),
        ("DRY", "Don't Repeat", "Batch reuses single-image methods; shared validation", "#9b59b6"),
    ]
    solid_cols = st.columns(6)
    for col, (letter, name, desc, color) in zip(solid_cols, solid):
        with col:
            st.markdown(f"""
            <div style="text-align:center; padding:16px 8px; border-radius:14px; border:2px solid {color}33; min-height:160px;">
                <div style="width:42px; height:42px; border-radius:50%; background:{color}; color:white; font-weight:800; font-size:18px; line-height:42px; margin:0 auto 8px;">{letter}</div>
                <p style="font-weight:700; font-size:0.82rem; margin:4px 0;">{name}</p>
                <p style="color:#888; font-size:0.72rem; line-height:1.4;">{desc}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("---")
    st.caption("Built by Arnav Raj | Upjao Agrotech Pvt Ltd Assignment")


# ══════════════════════════════════════════════════════════════════════════════
#  SINGLE PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 Single Predict":
    st.markdown("""
    <div style="background:linear-gradient(135deg,#667eea18,#764ba218); padding:24px 32px; border-radius:16px; margin-bottom:20px;">
        <h2 style="margin:0;">🔍 Single Image Detection</h2>
        <p style="color:#666; margin:4px 0 0;">Upload one image for real-time YOLOv8 object detection</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Drop an image here", type=["jpg", "jpeg", "png"],
        help="JPEG or PNG, max 10MB", key="single_upload",
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        original_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        if st.button("🚀 Run Detection", type="primary", use_container_width=True):
            t_start = time.time()
            with st.spinner("Analyzing..."):
                result = call_predict_api(FASTAPI_URL, image_bytes, uploaded_file.name)
            client_time = (time.time() - t_start) * 1000

            _record_prediction(result)

            if "error" in result:
                st.error(f"**{result['error']}**: {result.get('message', '')}")
            else:
                detections = result.get("detections", [])
                filtered = [d for d in detections if d["confidence"] >= conf_threshold]

                # Success banner
                st.markdown(f"""
                <div style="background:linear-gradient(135deg,#00b09b15,#96c93d15); border-left:5px solid #27ae60; padding:16px 24px; border-radius:0 12px 12px 0; margin:12px 0 20px;">
                    <span style="font-size:20px;">✅</span>
                    <strong>Detection Complete</strong> — Found <strong>{len(filtered)}</strong> object(s) in <strong>{result.get('total_time_ms', 0):.0f}ms</strong>
                </div>
                """, unsafe_allow_html=True)

                # Metrics row
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Objects Found", len(filtered))
                m2.metric("Inference", f"{result.get('inference_time_ms', 0):.0f} ms")
                m3.metric("Server Total", f"{result.get('total_time_ms', 0):.0f} ms")
                m4.metric("Round Trip", f"{client_time:.0f} ms")

                # Images
                annotated_image = draw_bboxes(original_image.copy(), filtered)

                tab1, tab2, tab3 = st.tabs(["📊 Side by Side", "🖼️ Original Only", "🎯 Annotated Only"])
                with tab1:
                    c1, c2 = st.columns(2)
                    c1.image(original_image, caption="Original", use_container_width=True)
                    c2.image(annotated_image, caption=f"{len(filtered)} detection(s)", use_container_width=True)
                with tab2:
                    st.image(original_image, use_container_width=True)
                with tab3:
                    st.image(annotated_image, use_container_width=True)

                if filtered:
                    st.markdown("---")

                    # Charts row
                    chart_col1, chart_col2 = st.columns(2)

                    with chart_col1:
                        st.markdown("##### Class Distribution")
                        class_counts = Counter(d["class_name"] for d in filtered)
                        st.bar_chart(dict(class_counts.most_common()), horizontal=True, color="#667eea")

                    with chart_col2:
                        st.markdown("##### Confidence Scores")
                        conf_data = {f"{d['class_name']}#{i}": d["confidence"] for i, d in enumerate(filtered)}
                        st.bar_chart(conf_data, color="#27ae60")

                    st.markdown("")

                    # Table
                    st.markdown("##### Detection Details")
                    table_data = []
                    for i, d in enumerate(filtered, 1):
                        bbox = d["bbox"]
                        conf_pct = d["confidence"] * 100
                        bar = "█" * int(conf_pct / 5) + "░" * (20 - int(conf_pct / 5))
                        table_data.append({
                            "#": i,
                            "Class": d["class_name"].title(),
                            "Confidence": f"{conf_pct:.1f}%  {bar}",
                            "Location": f"({bbox['x1']:.0f},{bbox['y1']:.0f}) → ({bbox['x2']:.0f},{bbox['y2']:.0f})",
                        })
                    st.dataframe(table_data, use_container_width=True, hide_index=True)
                else:
                    st.info("No objects above the confidence threshold. Try lowering it in the sidebar.")

                buf = io.BytesIO()
                annotated_image.save(buf, format="PNG")
                st.download_button("📥 Download Annotated Image", buf.getvalue(),
                                   f"detected_{uploaded_file.name.rsplit('.', 1)[0]}.png", "image/png",
                                   use_container_width=True)
    else:
        st.markdown("""
        <div style="text-align:center; padding:80px 20px; border:2px dashed #d0d0d0; border-radius:20px; margin:10px 0; background:#fafafa;">
            <p style="font-size:56px; margin:0;">📷</p>
            <p style="font-size:18px; color:#555; margin:12px 0 4px; font-weight:600;">Drop an image here</p>
            <p style="font-size:13px; color:#aaa;">JPEG or PNG &bull; Max 10MB &bull; 80 detectable classes</p>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  BATCH PREDICT
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📦 Batch Predict":
    st.markdown("""
    <div style="background:linear-gradient(135deg,#11998e18,#38ef7d18); padding:24px 32px; border-radius:16px; margin-bottom:20px;">
        <h2 style="margin:0;">📦 Batch Image Detection</h2>
        <p style="color:#666; margin:4px 0 0;">Upload multiple images — processed in a single inference call for efficiency</p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Drop images here", type=["jpg", "jpeg", "png"],
        accept_multiple_files=True, help="Up to 8 images", key="batch_upload",
    )

    if uploaded_files:
        preview_cols = st.columns(min(len(uploaded_files), 4))
        images_data = []
        for i, f in enumerate(uploaded_files):
            img_bytes = f.getvalue()
            img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
            images_data.append((f.name, img_bytes, img))
            with preview_cols[i % len(preview_cols)]:
                st.image(img, caption=f.name, use_container_width=True)

        if len(uploaded_files) > 8:
            st.warning("Max batch size is 8. Only first 8 will be processed.")
            images_data = images_data[:8]

        st.markdown(f"**{len(images_data)} image(s) ready**")

        if st.button("🚀 Run Batch Detection", type="primary", use_container_width=True):
            t_start = time.time()
            with st.spinner(f"Analyzing {len(images_data)} images..."):
                result = call_batch_predict_api(FASTAPI_URL, [(n, d) for n, d, _ in images_data])
            client_time = (time.time() - t_start) * 1000

            _record_prediction(result, is_batch=True)

            if "error" in result:
                st.error(f"**{result['error']}**: {result.get('message', '')}")
            else:
                results_list = result.get("results", [])
                total_dets = sum(len(r.get("detections", [])) for r in results_list)

                st.markdown(f"""
                <div style="background:linear-gradient(135deg,#11998e15,#38ef7d15); border-left:5px solid #11998e; padding:16px 24px; border-radius:0 12px 12px 0; margin:12px 0 20px;">
                    <span style="font-size:20px;">✅</span>
                    <strong>Batch Complete</strong> — <strong>{len(results_list)}</strong> images, <strong>{total_dets}</strong> objects, <strong>{result.get('total_time_ms', 0):.0f}ms</strong> total
                </div>
                """, unsafe_allow_html=True)

                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Images", result.get("total_images", 0))
                m2.metric("Total Objects", total_dets)
                m3.metric("Server", f"{result.get('total_time_ms', 0):.0f} ms")
                m4.metric("Round Trip", f"{client_time:.0f} ms")

                st.markdown("---")

                for i, (img_result, (name, _, orig)) in enumerate(zip(results_list, images_data)):
                    dets = img_result.get("detections", [])
                    filtered = [d for d in dets if d["confidence"] >= conf_threshold]

                    with st.expander(f"🖼️ **{name}** — {len(filtered)} detection(s)", expanded=(i == 0)):
                        annotated = draw_bboxes(orig.copy(), filtered)
                        c1, c2 = st.columns(2)
                        c1.image(orig, caption="Original", use_container_width=True)
                        c2.image(annotated, caption="Detected", use_container_width=True)

                        if filtered:
                            tbl = [{
                                "#": j,
                                "Class": d["class_name"].title(),
                                "Confidence": f"{d['confidence']:.1%}",
                                "Box": f"({d['bbox']['x1']:.0f},{d['bbox']['y1']:.0f}) → ({d['bbox']['x2']:.0f},{d['bbox']['y2']:.0f})",
                            } for j, d in enumerate(filtered, 1)]
                            st.dataframe(tbl, use_container_width=True, hide_index=True)

                        buf = io.BytesIO()
                        annotated.save(buf, format="PNG")
                        st.download_button(f"📥 Download {name}", buf.getvalue(),
                                           f"detected_{name.rsplit('.', 1)[0]}.png", "image/png", key=f"dl_{i}")
    else:
        st.markdown("""
        <div style="text-align:center; padding:80px 20px; border:2px dashed #d0d0d0; border-radius:20px; margin:10px 0; background:#fafafa;">
            <p style="font-size:56px; margin:0;">📦</p>
            <p style="font-size:18px; color:#555; margin:12px 0 4px; font-weight:600;">Drop multiple images here</p>
            <p style="font-size:13px; color:#aaa;">Up to 8 images &bull; JPEG or PNG &bull; Single inference call</p>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SESSION METRICS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Session Metrics":
    st.markdown("""
    <div style="background:linear-gradient(135deg,#a18cd1,#fbc2eb); padding:32px 40px; border-radius:20px; margin-bottom:24px;">
        <h2 style="color:white; margin:0;">📊 Session Metrics</h2>
        <p style="color:rgba(255,255,255,0.8); margin:4px 0 0;">Interactive dashboard tracking your predictions this session</p>
    </div>
    """, unsafe_allow_html=True)

    ss = st.session_state

    if ss.session_requests == 0:
        st.markdown("""
        <div style="text-align:center; padding:60px; border:2px dashed #ddd; border-radius:20px;">
            <p style="font-size:48px; margin:0;">📈</p>
            <h3 style="color:#666; margin:12px 0 4px;">No predictions yet</h3>
            <p style="color:#aaa;">Go to <strong>Single Predict</strong> or <strong>Batch Predict</strong> to get started.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Top KPI cards
        avg_latency = sum(ss.all_latencies) / len(ss.all_latencies) if ss.all_latencies else 0
        success_rate = ((ss.session_requests - ss.session_errors) / ss.session_requests * 100) if ss.session_requests else 0

        k1, k2, k3, k4, k5 = st.columns(5)
        with k1:
            st.markdown(_gradient_card(ss.session_requests, "Total Requests", "#667eea20,#764ba220", "#667eea"), unsafe_allow_html=True)
        with k2:
            st.markdown(_gradient_card(ss.total_objects, "Objects Detected", "#11998e20,#38ef7d20", "#11998e"), unsafe_allow_html=True)
        with k3:
            st.markdown(_gradient_card(f"{avg_latency:.0f}ms", "Avg Latency", "#f093fb20,#f5576c20", "#e84393"), unsafe_allow_html=True)
        with k4:
            sr_color = "#27ae60" if success_rate >= 95 else "#e67e22" if success_rate >= 80 else "#e74c3c"
            st.markdown(_gradient_card(f"{success_rate:.0f}%", "Success Rate", f"{sr_color}18,{sr_color}08", sr_color), unsafe_allow_html=True)
        with k5:
            st.markdown(_gradient_card(ss.session_errors, "Errors", "#e74c3c18,#c0392b08", "#e74c3c" if ss.session_errors else "#27ae60"), unsafe_allow_html=True)

        st.markdown("---")

        # Charts
        ch1, ch2 = st.columns(2)

        with ch1:
            st.markdown("##### 🏷️ Object Class Distribution")
            if ss.all_classes:
                class_dist = Counter(ss.all_classes)
                st.bar_chart(dict(class_dist.most_common(10)), color="#667eea", horizontal=True)
            else:
                st.info("No detections recorded yet")

        with ch2:
            st.markdown("##### ⏱️ Latency per Request (ms)")
            if ss.all_latencies:
                latency_chart = {f"Req {i+1}": v for i, v in enumerate(ss.all_latencies)}
                st.bar_chart(latency_chart, color="#e84393")
            else:
                st.info("No latency data yet")

        st.markdown("---")

        # Prediction history
        st.markdown("##### 📜 Prediction History")

        if ss.history:
            for entry in reversed(ss.history[-20:]):
                type_badge_color = "#667eea" if entry["type"] == "single" else "#11998e"
                type_label = "SINGLE" if entry["type"] == "single" else "BATCH"
                st.markdown(f"""
                <div style="display:flex; align-items:center; padding:10px 16px; margin:4px 0; background:#f8f9fa; border-radius:10px; gap:12px;">
                    <code style="background:{type_badge_color}22; color:{type_badge_color}; padding:3px 10px; border-radius:6px; font-weight:700; font-size:11px;">{type_label}</code>
                    <span style="color:#888; font-size:13px; min-width:60px;">{entry['time']}</span>
                    <span style="font-weight:600;">{entry['objects']} objects</span>
                    <span style="color:#aaa; margin-left:auto;">{entry['latency']:.0f}ms</span>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.caption("No history yet")

        st.markdown("")
        if st.button("🗑️ Clear Session Metrics", use_container_width=True):
            for key in ["history", "total_objects", "session_requests", "session_errors", "all_classes", "all_latencies"]:
                if key in st.session_state:
                    del st.session_state[key]
            st.rerun()


# ══════════════════════════════════════════════════════════════════════════════
#  HEALTH DASHBOARD
# ══════════════════════════════════════════════════════════════════════════════
elif page == "💚 Health Dashboard":
    st.markdown("""
    <div style="background:linear-gradient(135deg,#00b09b,#96c93d); padding:32px 40px; border-radius:20px; margin-bottom:24px;">
        <h2 style="color:white; margin:0;">💚 System Health</h2>
        <p style="color:rgba(255,255,255,0.85); margin:4px 0 0;">Real-time health status of all pipeline components</p>
    </div>
    """, unsafe_allow_html=True)

    rc1, rc2 = st.columns([1, 4])
    with rc1:
        if st.button("🔄 Refresh"):
            st.rerun()
    with rc2:
        auto = st.toggle("Auto-refresh (5s)")
        if auto:
            time.sleep(5)
            st.rerun()

    health_data = check_health(FASTAPI_URL)
    metrics_text = fetch_metrics(FASTAPI_URL)

    if not health_data:
        st.markdown("""
        <div style="text-align:center; padding:60px; background:#fdecea; border-radius:16px;">
            <p style="font-size:56px; margin:0;">🔴</p>
            <h3 style="color:#c0392b;">API Unreachable</h3>
            <p style="color:#666;">Check if Docker containers are running.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        overall = health_data.get("status", "unknown")
        triton_status = health_data.get("triton_status", "unknown")
        model_status = health_data.get("model_status", "unknown")
        uptime = health_data.get("uptime_seconds", 0)
        h, rem = divmod(int(uptime), 3600)
        m, s = divmod(rem, 60)

        # Status cards
        def _health_card(icon, title, status, sub, ok):
            color = "#27ae60" if ok else "#e67e22"
            return f"""
            <div style="background:{'#f0faf4' if ok else '#fff8f0'}; border:1px solid {color}33; border-radius:16px; padding:20px; text-align:center; min-height:150px; display:flex; flex-direction:column; justify-content:center;">
                <p style="font-size:32px; margin:0;">{icon}</p>
                <p style="font-size:11px; color:#aaa; text-transform:uppercase; letter-spacing:1px; margin:6px 0 2px;">{title}</p>
                <p style="font-size:20px; font-weight:700; color:{color}; margin:0;">{status}</p>
                <p style="font-size:11px; color:#bbb; margin:4px 0 0;">{sub}</p>
            </div>"""

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(_health_card("🟢", "API Gateway", "Online", "FastAPI :8080", True), unsafe_allow_html=True)
        c2.markdown(_health_card("🟢" if triton_status == "ready" else "🟡", "Inference", triton_status.title(), "Triton / ONNX RT", triton_status == "ready"), unsafe_allow_html=True)
        c3.markdown(_health_card("🧠" if model_status == "loaded" else "❌", "Model", model_status.replace("_", " ").title(), "YOLOv8n · 80 classes", model_status == "loaded"), unsafe_allow_html=True)
        c4.markdown(_health_card("⏱️", "Uptime", f"{h}h {m}m {s}s", "Since restart", True), unsafe_allow_html=True)

        st.markdown("---")

        # Prometheus section
        if metrics_text:
            parsed = _parse_metrics(metrics_text)

            st.markdown("### 📈 Server Metrics")

            total_success = parsed.get('predict_requests_total{endpoint="/predict",status="success"}', 0)
            total_batch = parsed.get('predict_requests_total{endpoint="/predict/batch",status="success"}', 0)
            total_errors = sum(v for k, v in parsed.items() if 'status="error"' in k and "predict_requests_total" in k)
            active = parsed.get("predict_active_requests", 0)

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.markdown(_gradient_card(int(total_success), "Single Predictions", "#667eea18,#764ba218", "#667eea"), unsafe_allow_html=True)
            mc2.markdown(_gradient_card(int(total_batch), "Batch Requests", "#11998e18,#38ef7d18", "#11998e"), unsafe_allow_html=True)
            mc3.markdown(_gradient_card(int(total_errors), "Errors", "#e74c3c18,#c0392b08", "#e74c3c" if total_errors else "#27ae60"), unsafe_allow_html=True)
            mc4.markdown(_gradient_card(int(active), "Active Now", "#f39c1218,#f1c40f08", "#f39c12" if active else "#95a5a6"), unsafe_allow_html=True)

            st.markdown("")

            # Latency buckets
            latency_buckets = {}
            for k, v in parsed.items():
                if "predict_latency_seconds_bucket" in k and 'endpoint="/predict"' in k:
                    le = k.split('le="')[1].split('"')[0] if 'le="' in k else None
                    if le and le != "+Inf":
                        latency_buckets[f"≤ {le}s"] = int(v)

            if latency_buckets:
                st.markdown("##### Latency Distribution")
                prev = 0
                bar_data = {}
                for label, cum in latency_buckets.items():
                    bar_data[label] = cum - prev
                    prev = cum
                st.bar_chart(bar_data, horizontal=True, color="#e84393")
                st.caption("Requests per latency bucket")

            with st.expander("📄 Raw Prometheus Output"):
                st.code(metrics_text, language=None)

        st.markdown("---")

        # Endpoints
        st.markdown("### 🔗 API Endpoints")
        endpoints = [
            ("POST", "/predict", "Single image detection", "🔍"),
            ("POST", "/predict/batch", "Batch detection (up to 8)", "📦"),
            ("GET", "/health", "Health check", "💚"),
            ("GET", "/metrics", "Prometheus metrics", "📊"),
            ("GET", "/docs", "Swagger UI", "📖"),
        ]
        for method, path, desc, icon in endpoints:
            mc = "#27ae60" if method == "GET" else "#3498db"
            st.markdown(f"""
            <div style="display:flex; align-items:center; padding:10px 16px; margin:5px 0; background:#f8f9fa; border-radius:10px; border-left:4px solid {mc};">
                <span style="font-size:18px; margin-right:10px;">{icon}</span>
                <code style="background:{mc}18; color:{mc}; padding:2px 8px; border-radius:5px; font-weight:700; font-size:11px; margin-right:10px;">{method}</code>
                <code style="font-size:13px; margin-right:10px;">localhost:8080{path}</code>
                <span style="color:#888; font-size:12px;">{desc}</span>
            </div>
            """, unsafe_allow_html=True)

        with st.expander("📡 Raw Health JSON"):
            st.json(health_data)
