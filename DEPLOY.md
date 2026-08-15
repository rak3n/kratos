# Deploying kratos as a free web app

The web UI is [`app.py`](app.py) — a [Streamlit](https://streamlit.io) front-end over the
same engine the CLI uses. Two **free** hosting options below; Streamlit Community Cloud is
the simplest.

## Run it locally first

```bash
cd /home/raken/Developer/kratos
.venv/bin/python -m pip install -r requirements.txt   # adds streamlit
.venv/bin/streamlit run app.py                        # opens http://localhost:8501
```

(With the venv activated, just `streamlit run app.py`.)

---

## Option A — Streamlit Community Cloud (recommended, 100% free)

Free tier: public apps, ~1 GB RAM, sleeps when idle and wakes on visit. Needs a **public
GitHub repo**.

1. **Put the project on GitHub.** This folder isn't a git repo yet:
   ```bash
   cd /home/raken/Developer/kratos
   git init && git add . && git commit -m "kratos web app"
   gh repo create kratos --public --source=. --push      # or create the repo in the GitHub UI
   ```
   `.gitignore` already excludes `.venv/` and `.cache/`, so only source ships (the app
   fetches fresh data on the cloud).

2. Go to **https://share.streamlit.io** → sign in with GitHub → **New app**.

3. Pick your repo, branch `main` (or `master`), main file **`app.py`** → **Deploy**.
   It installs `requirements.txt` automatically. First build ~2–3 min; you get a public URL
   like `https://<you>-kratos.streamlit.app`.

That's it — pushes to the branch auto-redeploy.

---

## Option B — Hugging Face Spaces (also free)

Free tier: 2 vCPU / 16 GB, public Space.

1. Create a Space at **https://huggingface.co/new-space** → SDK **Streamlit**.
2. Add this one-line `README.md` header so HF knows the entrypoint (or set it in the UI):
   ```yaml
   ---
   title: kratos
   sdk: streamlit
   app_file: app.py
   ---
   ```
3. Push the repo (HF gives you a git URL) or upload the files. Same `requirements.txt` is used.

---

## Notes / gotchas

- **Data:** yfinance pulls from Yahoo, which rate-limits and occasionally fails. The app
  caches per session (`@st.cache_data`, 1 h TTL) and skips bad symbols gracefully. The disk
  `.cache/` is **not** deployed (gitignored), so the first cloud run downloads fresh.
- **Cold starts:** free tiers sleep when idle; the first visit after a nap takes ~30 s to wake.
- **Honesty stays loud on purpose.** The app shows the negative-edge result up front and
  labels itself "not investment advice." Keep that — it's the responsible default for anything
  public, and this strategy has no demonstrated edge.
- **Secrets/keys:** none needed for Yahoo data. But if you want the watchlist in Supabase
  (see README), set `SUPABASE_DB_HOST`, `SUPABASE_DB_PORT`, `SUPABASE_DB_NAME`,
  `SUPABASE_DB_USER`, `SUPABASE_DB_PASSWORD` (and optionally `SUPABASE_DB_SSLMODE`) in
  Streamlit Cloud **Secrets** (⚙️ → Settings → Secrets) or HF Space env vars. `.env` works
  locally and is gitignored.
- **Cost knobs:** all rates live in [`config.py`](config.py); edit there and redeploy.
