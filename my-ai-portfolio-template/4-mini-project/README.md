# Guest Review Insights

A Streamlit dashboard for hotel guest reviews. It computes rating summaries and
filters with pandas, uses Groq's API to extract evidence-backed complaints and
draft management replies, and exports complaint details as CSV.

## Problem and dataset source

Hotel teams need to spot recurring service issues across branches without
mistaking generated summaries for measured data. This app keeps numeric
calculations in pandas and uses the language model only for review-level text
tasks.

`data/sample_reviews.csv` is a small, synthetic demonstration dataset created
for this project. It is not a real customer dataset and has no external source.
For another CSV, provide these required columns:

| Column | Expected value |
| --- | --- |
| `date` | A date pandas can parse |
| `branch` | Non-empty branch name |
| `rating` | Numeric rating from 1 through 5 |
| `review` | Non-empty review text |

Headers are case-insensitive and surrounding spaces are trimmed. Rows with
missing or invalid required values are rejected with a row-specific UI error.
Extra columns may be present in the file but are not used by the app or sent to
the model.

## AI workflow and prompts

1. The user uploads a CSV. The app previews the file and validates its required
   columns and values.
2. Pandas computes average rating per branch and month, branch comparisons,
   filters, complaint counts, and severity counts.
3. On request, the app sends each filtered review as an individual prompt to
   Groq. It sends only the review text needed for the task, never the full CSV.
4. Complaint extraction returns JSON with `issue`, `department`, `severity`,
   and `evidence` for each complaint. The app checks department and severity
   against allowed values and requires each evidence quote to occur exactly in
   its source review. Unsupported or malformed output is surfaced to the user.
   Reviews without complaints return an empty array.
5. A selected review can be sent separately to draft a management response.
   The reply is an unverified draft and must be reviewed by staff before use.

All system and task prompts are in [`prompts/`](prompts/).

## Model

Groq API model ID: `openai/gpt-oss-120b` (OpenAI gpt-oss 120B). This is the
Groq-hosted model identifier; no OpenAI API is used.

## Setup and run

Python 3.10 or later is recommended.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` in `.env` for local use, replacing the example value. Do not
commit `.env`. For deployment, add `GROQ_API_KEY` under the Streamlit app's
**Settings → Secrets**. Then start the app with:

```powershell
streamlit run app.py
```

Without a key, CSV preview and pandas summaries remain available; AI controls
are disabled.

## Testing and improvement

The app was not run or tested as requested. No pass/fail claims are made.

| Check | Result |
| --- | --- |
| Sample CSV loads and required columns validate | Not run |
| Empty, malformed, or wrong-schema CSV displays a clear error | Not run |
| Branch/month averages and branch comparison use pandas | Not run |
| Complaint JSON schema, department, severity, and evidence validation | Not run |
| Groq API error and empty/invalid AI output UI handling | Not run |
| Complaint counts, severity breakdown, filters, and CSV export | Not run |
| Management response generation | Not run |

Improvement and re-test: after deployment, run the checks above with the sample
CSV, a wrong-schema file, and a deliberately invalid AI/API response. Compare
extracted complaint categories and supporting quotes with human-labelled
examples; adjust the prompts in `prompts/` and repeat those same checks. Record
actual outcomes here before submission.

## Responsible AI checks

- The model is not used to calculate counts, totals, averages, or filters.
- Each extraction request contains one review only; unrelated CSV columns and
  other customers' reviews are not sent.
- The app checks that department and severity use the allowed labels and that
  evidence is an exact substring of the submitted review.
- Model output can still misclassify or omit complaints. Staff should verify
  issues, severity, and quotes before acting.
- Management responses are drafts, not automatically sent, and should be
  reviewed and personalized by staff.
- Use only review data that you are authorized to process. Do not upload
  sensitive personal data.

## Submission and deployment

- GitHub repository: create a repository for these files and push the project.
- Streamlit Community Cloud: deploy the repository with `app.py` as the entry
  point and add `GROQ_API_KEY` in app Secrets.
- Live app link: **Not deployed yet.** Add the Streamlit Community Cloud URL
  after deployment.


  LINK == https://my-ai-portfolio-e4dne2vriev3bmu3rbnsvj.streamlit.app/
