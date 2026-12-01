# Site Inspector AI

A Streamlit app for properties under construction. Upload a site photo and it:

1. **Classifies building parts** with a Roboflow object detection model (`real-structure-v2`, version 2).
2. **Estimates measurements** (width, height, face area) for every detected part. The scale comes from
   either a part whose real size you enter, or standard sizes of common parts (doors are 80 in tall,
   garage doors 84 in, and so on). All sizes are estimates from one photo.
3. **Flags defects** (cracks, exposed rebar, moisture, framing problems, safety hazards and more)
   using Claude's vision, with severity, location, related parts and a recommended action.
4. **Exports** a printable HTML report (save as PDF from the browser) and a CSV.

## Run it locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then fill in your keys
streamlit run app.py
```

You can also put the keys in a `.env` file instead (`ROBOFLOW_API_KEY=...`, `ANTHROPIC_API_KEY=...`).

## Keys

| Secret | Where to get it | Required |
| --- | --- | --- |
| `ROBOFLOW_API_KEY` | roboflow.com > Settings > API Keys | Yes |
| `ANTHROPIC_API_KEY` | console.anthropic.com > API Keys | For defect review |
| `APP_PASSWORD` | Any code you choose | Optional; asks visitors for it before they can use the app |

Never commit real keys. `.env` and `.streamlit/secrets.toml` are ignored by git.

## Deploy (Streamlit Community Cloud, free)

1. Push this repository to GitHub.
2. Go to share.streamlit.io, sign in with GitHub, and click **Create app**.
3. Pick this repository, branch `main`, and main file `app.py`.
4. Under **Advanced settings > Secrets**, paste the contents of `.streamlit/secrets.toml.example` with your real keys.
5. Deploy, then send the app's URL. Setting `APP_PASSWORD` is recommended so only people you give the code to
   can run (and spend credits on) the AI.

## Files

- `app.py` - the Streamlit interface
- `ai_backend.py` - part detection via Roboflow
- `measurements.py` - scale and size estimates
- `defects.py` - defect review via the Claude API
