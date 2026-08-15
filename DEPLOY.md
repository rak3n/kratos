# Deploying kratos as a free web app

The web UI is [`app.py`](app.py) — a [Streamlit](https://streamlit.io) front-end over the
same engine the CLI uses. Three **free** hosting options below; Streamlit Community Cloud is
the simplest, Railway the current live deployment.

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

## Option C — Railway (current live deployment)

Live at **https://kratos-production-e26e.up.railway.app**. Free tier: ~500 MB RAM, 1 GB disk,
500 hours/month — enough for a personal app. Uses [nixpacks](https://nixpacks.dev) to build
from [`requirements.txt`](requirements.txt); the root [`railway.json`](railway.json) sets the
start command and healthcheck.

1. **Install the CLI and log in:**
   ```bash
   npm i -g @railway/cli
   railway login          # opens a one-click browser activation code
   ```
2. **Create the project and deploy from this folder:**
   ```bash
   railway init --name kratos
   railway up             # builds with nixpacks, creates the service, deploys
   ```
   First build takes a few minutes (`pip install`); subsequent deploys are faster.
3. **Set the Supabase secrets** (only if you want the watchlist/cache in Postgres — see
   README). Values come from your local `.env`, which is gitignored; paste them into the
   Railway dashboard (project → service → Variables) or via the CLI:
   ```bash
   railway variable set SUPABASE_DB_HOST=... --stdin
   ```
   Keys: `SUPABASE_DB_HOST`, `SUPABASE_DB_PORT`, `SUPABASE_DB_NAME`, `SUPABASE_DB_USER`,
   `SUPABASE_DB_PASSWORD` (optionally `SUPABASE_DB_SSLMODE`).
4. **Verify:** the healthcheck hits Streamlit's built-in `/_stcore/health` (returns 200 when
   up), and Railway marks the service **Online**. Pushes to `main` auto-redeploy.

Note: the DB cache warm-up was pushed into the `signal_cache` table before deploying, so the
first visit renders instantly from cached rows instead of hitting Yahoo. If you redeploy
against a fresh database, the first load refreshes in the background instead.

---

## Notes / gotchas

- **Data:** yfinance pulls from Yahoo, which rate-limits and occasionally fails. The app
  caches per session (`@st.cache_data`, 1 h TTL) and skips bad symbols gracefully. On Railway
  the cache lives in the Supabase `signal_cache` table (with a `.cache/` file mirror locally);
  the disk `.cache/` is **not** deployed (gitignored), so a cold Railway DB means the first
  run refreshes in the background.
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
