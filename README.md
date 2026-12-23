# Multilingual Neural Dialogue Generation — Streamlit App

Interactive web demo comparing three real trained encoder-decoder models (English & Arabic) hosted on Hugging Face Hub:

- **Model repo:** https://huggingface.co/Elixir1/multilingual-dialogue-models
- **Model 1:** GRU Seq2Seq + Bahdanau Attention (`12.16M` params)
- **Model 2:** Transformer From Scratch in PyTorch (`8.79M` params — no `nn.Transformer` / `nn.MultiheadAttention`)
- **Model 3:** Fine-tuned `google/mt5-small` (`300.18M` params)

## Features
- Type a message **or** upload a UTF-8 `.txt` file (batch mode, up to 10 lines)
- Auto language detection or manual `[en]` / `[ar]` tag selection
- Single-model mode **or** side-by-side comparison of all 3 models
- Greedy/Beam Search vs. Top-p Sampling with temperature slider
- Live `👍 / 👎` feedback log, latency readout, and benchmark results + loss curves
- Fast startup & low-RAM friendly: Models 1 & 2 load immediately (~80 MB); Model 3 (`mT5-small`) is lazy-loaded only when needed

## Deploy Free on Streamlit Community Cloud (No Docker)
1. Push the contents of this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **New app**, pick your repo, set **Main file path** to `app.py`, and click **Deploy**.

*(Optional: you can override the Hugging Face model repo by setting the `MODEL_REPO_ID` environment variable / secret.)*

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
