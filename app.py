import os
import re
import time
import streamlit as st
from models import (
    generate_gru,
    generate_mt5,
    generate_transformer,
    load_fast_models,
    load_mt5_model,
)

MODEL_REPO_ID = os.environ.get("MODEL_REPO_ID", "Elixir1/multilingual-dialogue-models")

MODEL_OPTIONS = [
    "Model 1: GRU + Bahdanau Attention",
    "Model 2: Transformer From Scratch",
    "Model 3: Fine-Tuned mT5-small",
]

BENCHMARK_ROWS = [
    {"Model": "Model 1: GRU + Attn", "Params (M)": 12.16, "Test Loss": 4.5444, "Perplexity": 94.11, "BLEU": 0.31, "chrF": 9.82, "Distinct-1": 0.4117, "Distinct-2": 0.8111},
    {"Model": "Model 2: Scratch Transformer", "Params (M)": 8.79, "Test Loss": 4.4567, "Perplexity": 86.20, "BLEU": 0.33, "chrF": 9.29, "Distinct-1": 0.3180, "Distinct-2": 0.6853},
    {"Model": "Model 3: mT5-small", "Params (M)": 300.18, "Test Loss": 2.9027, "Perplexity": 18.22, "BLEU": 0.25, "chrF": 9.62, "Distinct-1": 0.3062, "Distinct-2": 0.7179},
]


def detect_language(text):
    return "ar" if re.search(r"[\u0600-\u06FF]", text) else "en"


@st.cache_resource(show_spinner=False)
def get_fast_bundle(repo_id):
    return load_fast_models(repo_id)


@st.cache_resource(show_spinner=False)
def get_mt5_bundle(repo_id):
    return load_mt5_model(repo_id)


def run_model(fast_bundle, model_name, prompt, use_sampling, temperature):
    t0 = time.time()
    if model_name == MODEL_OPTIONS[0]:
        out = generate_gru(fast_bundle["gru"], fast_bundle["bpe"], prompt, fast_bundle["device"], use_sampling=use_sampling, temperature=temperature)
    elif model_name == MODEL_OPTIONS[1]:
        out = generate_transformer(fast_bundle["tf"], fast_bundle["bpe"], prompt, fast_bundle["device"], use_sampling=use_sampling, temperature=temperature)
    else:
        mt5_bundle = get_mt5_bundle(MODEL_REPO_ID)
        out = generate_mt5(mt5_bundle["mt5"], mt5_bundle["mt5_tok"], prompt, mt5_bundle["device"], use_sampling=use_sampling, temperature=temperature)
    return out, round(time.time() - t0, 2)


st.set_page_config(page_title="Multilingual Dialogue Generator", page_icon="💬", layout="wide")

st.title("💬 Multilingual Neural Dialogue Generation (EN & AR)")
st.caption(
    "Live inference with our **actual trained models** on DailyDialog (English + NLLB-200 Arabic). "
    "Pick a single model or compare all three side by side."
)

if "feedback_log" not in st.session_state:
    st.session_state.feedback_log = []
if "last_results" not in st.session_state:
    st.session_state.last_results = None

# Fast startup: loads tokenizer + GRU + Scratch Transformer (~80 MB) right away
with st.spinner("Loading Model 1 (GRU) & Model 2 (Scratch Transformer) from Hugging Face Hub..."):
    try:
        fast_bundle = get_fast_bundle(MODEL_REPO_ID)
    except Exception as e:
        st.error(f"Could not load models from `{MODEL_REPO_ID}`: {e}")
        st.stop()

# Sidebar controls
with st.sidebar:
    st.header("Settings")
    mode = st.radio("Mode", ["Single Model", "Compare All 3 Models"], index=1)
    selected_model = st.selectbox("Choose Model", MODEL_OPTIONS, disabled=(mode == "Compare All 3 Models"))
    lang_choice = st.selectbox("Language", ["Auto-detect", "English ([en])", "Arabic ([ar])"])
    decoding = st.radio("Decoding Strategy", ["Greedy / Beam Search", "Top-p Sampling"])
    use_sampling = decoding == "Top-p Sampling"
    temperature = st.slider("Sampling Temperature", 0.3, 1.2, 0.7, 0.05, disabled=not use_sampling)
    st.divider()
    st.caption(f"Model repo: `{MODEL_REPO_ID}`")
    st.caption(f"Running on: `{fast_bundle['device']}`")
    st.caption("Model 3 (`mT5-small`, ~1.15 GB) is lazy-loaded the first time you run it.")

# Input area: text box OR .txt upload
tab_text, tab_file = st.tabs(["✍️ Enter Message", "📄 Upload .txt File"])

prompts_to_run = []
with tab_text:
    examples = [
        "What do you usually do on weekends?",
        "How are you doing today?",
        "ماذا تفعل عادة في عطلة نهاية الأسبوع؟",
        "كيف حالك اليوم؟",
    ]
    ex_col = st.columns(4)
    for col, ex in zip(ex_col, examples):
        if col.button(ex, use_container_width=True):
            st.session_state["user_msg"] = ex

    user_msg = st.text_area(
        "Type a message in English or Arabic:",
        key="user_msg",
        height=90,
        placeholder="e.g. What do you usually do on weekends?  or  كيف حالك اليوم؟",
    )
    if st.button("Generate Reply", type="primary"):
        if not user_msg.strip():
            st.warning("Please enter a message before clicking Generate Reply.")
        else:
            prompts_to_run = [user_msg.strip()]

with tab_file:
    uploaded = st.file_uploader("Upload a UTF-8 `.txt` file (one message per line, max 10 lines processed):", type=["txt"])
    if st.button("Process Uploaded File", type="primary"):
        if uploaded is None:
            st.warning("Please upload a `.txt` file first.")
        else:
            try:
                lines = [ln.strip() for ln in uploaded.read().decode("utf-8").splitlines() if ln.strip()]
            except UnicodeDecodeError:
                st.error("File must be UTF-8 encoded text.")
                lines = []
            if not lines:
                st.warning("The uploaded file contains no non-empty lines.")
            else:
                if len(lines) > 10:
                    st.info("Showing the first 10 lines to keep CPU inference responsive.")
                prompts_to_run = lines[:10]

# Run selected model(s) on the actual weights
if prompts_to_run:
    models_to_run = MODEL_OPTIONS if mode == "Compare All 3 Models" else [selected_model]
    all_out = []
    try:
        if MODEL_OPTIONS[2] in models_to_run:
            with st.spinner("Ensuring Model 3 (`mT5-small`) is loaded (first time downloads ~1.15 GB)..."):
                get_mt5_bundle(MODEL_REPO_ID)
        with st.spinner("Generating responses..."):
            for msg in prompts_to_run:
                if lang_choice == "Auto-detect":
                    lang = detect_language(msg)
                elif "English" in lang_choice:
                    lang = "en"
                else:
                    lang = "ar"
                tagged = f"[{lang}] {msg}"
                row = {"message": msg, "lang": lang, "replies": []}
                for m in models_to_run:
                    reply, elapsed = run_model(fast_bundle, m, tagged, use_sampling, temperature)
                    row["replies"].append({"model": m, "reply": reply, "time": elapsed})
                all_out.append(row)
        st.session_state.last_results = all_out
    except Exception as e:
        st.error(f"Error while running model inference: {e}")

# Display results + feedback
if st.session_state.last_results:
    st.divider()
    st.subheader("Generated Responses")
    for idx, item in enumerate(st.session_state.last_results):
        st.markdown(f"**Input (`[{item['lang']}]`):** {item['message']}")
        cols = st.columns(len(item["replies"]))
        for c, r in zip(cols, item["replies"]):
            with c:
                with st.container(border=True):
                    st.markdown(f"**{r['model']}**")
                    st.write(r["reply"] if r["reply"] else "*(empty output)*")
                    st.caption(f"Latency: {r['time']}s | Strategy: {decoding}")
                    fb_col1, fb_col2 = st.columns(2)
                    if fb_col1.button("👍 Helpful", key=f"up_{idx}_{r['model']}"):
                        st.session_state.feedback_log.append((r["model"], item["lang"], "Helpful"))
                        st.toast(f"Recorded 👍 for {r['model']}")
                    if fb_col2.button("👎 Off", key=f"dn_{idx}_{r['model']}"):
                        st.session_state.feedback_log.append((r["model"], item["lang"], "Off"))
                        st.toast(f"Recorded 👎 for {r['model']}")

# Expandable benchmark summary + feedback history
with st.expander("📊 Benchmark Results & Loss Curves (500 Shared Test Examples)"):
    st.dataframe(BENCHMARK_ROWS, use_container_width=True, hide_index=True)
    if fast_bundle["loss_plot"] and os.path.exists(fast_bundle["loss_plot"]):
        st.image(fast_bundle["loss_plot"], caption="Training & Validation Loss Curves (GRU, Scratch Transformer, mT5-small)")

if st.session_state.feedback_log:
    with st.expander(f"📝 Session Feedback ({len(st.session_state.feedback_log)} ratings)"):
        st.table([{"Model": m, "Lang": l, "Rating": r} for m, l, r in st.session_state.feedback_log])
