# Site Inspector AI

A Streamlit app for properties under construction. Upload a site photo and it:

1. **Finds doors and windows** with Claude's vision (replaces the old Roboflow model). Claude returns
   the four corners of each opening.
2. **Measures them** (width x height). Scale comes from a **printed marker sheet** taped on the
   same wall (download it in the app, print at 100%). OpenCV finds the marker's corners exactly; the
   camera tilt is taken from the opening's own edges, so angled photos still measure well. If the
   marker was forgotten, enter one known size and everything is scaled from it (rougher).
   Every size is labeled an estimate, with how it was scaled.
3. **Optionally flags defects** with Claude (sidebar checkbox).
4. **Exports** a printable HTML report (save as PDF from the browser) and a CSV.

## Run it locally

```bash
python -m venv venv
venv\Scripts\activate          # Windows  (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
copy .streamlit\secrets.toml.example .streamlit\secrets.toml   # then fill in your keys
streamlit run app.py
```

You can also put the key in a `.env` file instead (`ANTHROPIC_API_KEY=...`).

Run the tests with `pip install pytest` then `python -m pytest tests`.

## Keys

| Secret | Where to get it | Required |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | console.anthropic.com > API Keys | Yes |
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
- `ai_backend.py` - finds doors and windows with Claude (model is set at the top)
- `measurements.py` - marker detection and size estimates
- `marker.py` - the printable marker sheet
- `defects.py` - optional defect review with Claude
- `tests/` - checks the measuring math on generated photos with known answers
