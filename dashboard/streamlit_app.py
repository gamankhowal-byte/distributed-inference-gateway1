from __future__ import annotations

import os
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from app.database import recent_logs
from app.kv_cache import estimate_kv_cache
from app.scheduler import ScheduledRequest, SchedulingPolicy, SmartScheduler


API_URL = os.getenv("GATEWAY_API_URL", "http://localhost:8000").rstrip("/")


st.set_page_config(page_title="LLM Inference Gateway", layout="wide")
st.title("Distributed LLM Inference Gateway")

tab_generate, tab_scheduler, tab_cache, tab_logs = st.tabs(
    ["Generate", "Scheduler", "KV Cache", "Logs"]
)

with tab_generate:
    st.subheader("Request Gateway")
    prompt = st.text_area("Prompt", value="Explain KV cache in one sentence.")
    col_a, col_b, col_c = st.columns(3)
    max_tokens = col_a.slider("Max tokens", 1, 64, 16)
    priority = col_b.slider("Priority", 0, 10, 5)
    policy = col_c.selectbox("Policy", ["fifo", "priority"], index=0)
    if st.button("Generate", type="primary"):
        try:
            response = requests.post(
                f"{API_URL}/generate",
                json={
                    "prompt": prompt,
                    "max_tokens": max_tokens,
                    "priority": priority,
                    "policy": policy,
                },
                timeout=120,
            )
            response.raise_for_status()
            data = response.json()
            st.write(data["generated_text"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("TTFT", f"{data['ttft_ms']:.1f} ms")
            m2.metric("ITL", f"{data['itl_ms']:.1f} ms")
            m3.metric("Tokens/sec", f"{data['tokens_per_sec']:.2f}")
            m4.metric("KV cache", f"{data['estimated_kv_cache_mb']:.3f} MB")
        except Exception as exc:
            st.error(f"Request failed: {exc}")

with tab_scheduler:
    st.subheader("FIFO vs Priority Scheduling")
    sample = [
        ScheduledRequest(prompt="short", max_tokens=8, priority=8, created_at=1.0),
        ScheduledRequest(prompt="urgent", max_tokens=8, priority=1, created_at=2.0),
        ScheduledRequest(prompt="normal", max_tokens=8, priority=5, created_at=3.0),
        ScheduledRequest(prompt="bulk", max_tokens=8, priority=9, created_at=4.0),
    ]
    max_batch = st.slider("Max batch size", 1, 4, 3, key="sched_batch")
    rows = []
    for policy_name in [SchedulingPolicy.FIFO, SchedulingPolicy.PRIORITY]:
        scheduler = SmartScheduler(policy=policy_name, max_batch_size=max_batch)
        planned = scheduler.plan_batch_now(list(sample))
        for position, req in enumerate(planned, start=1):
            rows.append(
                {
                    "policy": policy_name.value,
                    "position": position,
                    "prompt": req.prompt,
                    "priority": req.priority,
                    "arrival": req.created_at,
                }
            )
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab_cache:
    st.subheader("KV Cache Growth")
    col1, col2, col3, col4 = st.columns(4)
    layers = col1.number_input("Layers", min_value=1, max_value=96, value=2)
    heads = col2.number_input("Heads", min_value=1, max_value=128, value=2)
    head_dim = col3.number_input("Head dim", min_value=1, max_value=256, value=1)
    dtype = col4.selectbox("dtype", ["float32", "float16", "bfloat16"], index=0)
    rows = []
    for batch in [1, 2, 4, 8, 16]:
        for seq_len in [16, 64, 128, 256, 512, 1024]:
            estimate = estimate_kv_cache(batch, int(layers), int(heads), seq_len, int(head_dim), dtype)
            rows.append({"batch": batch, "seq_len": seq_len, "kv_cache_mb": estimate.mb})
    df = pd.DataFrame(rows)
    chart = (
        alt.Chart(df)
        .mark_line(point=True)
        .encode(
            x="seq_len:Q",
            y="kv_cache_mb:Q",
            color="batch:N",
            tooltip=["batch", "seq_len", "kv_cache_mb"],
        )
    )
    st.altair_chart(chart, use_container_width=True)
    st.caption("The curve is linear in batch size and sequence length, which is why long contexts quickly become memory-bandwidth sensitive.")

with tab_logs:
    st.subheader("Recent SQLite Request Logs")
    try:
        logs = pd.DataFrame(recent_logs(limit=100))
        if logs.empty:
            st.info("No requests logged yet.")
        else:
            st.dataframe(logs, use_container_width=True, hide_index=True)
            metric_cols = ["ttft_ms", "itl_ms", "kv_cache_mb", "tokens_per_sec"]
            available = [c for c in metric_cols if c in logs.columns]
            if available:
                melted = logs[available].tail(25).reset_index().melt("index")
                st.altair_chart(
                    alt.Chart(melted).mark_bar().encode(x="index:O", y="value:Q", color="variable:N"),
                    use_container_width=True,
                )
    except Exception as exc:
        st.error(f"Could not load logs: {exc}")
