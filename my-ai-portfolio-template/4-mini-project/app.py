import hashlib
import json
import os
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from groq import APIError, Groq
from streamlit.errors import StreamlitSecretNotFoundError


ROOT = Path(__file__).resolve().parent
REQUIRED_COLUMNS = ["date", "branch", "rating", "review"]
DEPARTMENTS = ["Housekeeping", "Front Desk", "Food", "Maintenance", "Billing"]
SEVERITIES = ["Low", "Medium", "High"]
MODEL_NAME = "openai/gpt-oss-120b"


class InvalidAIResponse(ValueError):
    pass


def get_api_key():
    load_dotenv(ROOT / ".env")
    try:
        secret_key = st.secrets.get("GROQ_API_KEY", "")
    except StreamlitSecretNotFoundError:
        secret_key = ""
    return str(secret_key or os.getenv("GROQ_API_KEY", "")).strip()


def validate_csv(frame):
    if frame.empty:
        raise ValueError("The CSV has headers but no data rows.")

    frame = frame.copy()
    frame.columns = [str(column).strip().lower() for column in frame.columns]
    if frame.columns.duplicated().any():
        raise ValueError("The CSV contains duplicate column names after trimming spaces.")

    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): "
            + ", ".join(missing)
            + ". Required columns are date, branch, rating, and review."
        )

    frame = frame[REQUIRED_COLUMNS].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")
    frame["branch"] = frame["branch"].fillna("").astype(str).str.strip()
    frame["review"] = frame["review"].fillna("").astype(str).str.strip()

    invalid_date = frame["date"].isna()
    invalid_rating = frame["rating"].isna() | ~frame["rating"].between(1, 5)
    invalid_branch = frame["branch"].eq("")
    invalid_review = frame["review"].eq("")
    invalid_rows = invalid_date | invalid_rating | invalid_branch | invalid_review
    if invalid_rows.any():
        row_numbers = (frame.index[invalid_rows] + 2).astype(str).tolist()
        issues = []
        if invalid_date.any():
            issues.append("invalid or missing date")
        if invalid_rating.any():
            issues.append("rating that is missing or outside 1 to 5")
        if invalid_branch.any():
            issues.append("empty branch")
        if invalid_review.any():
            issues.append("empty review")
        raise ValueError(
            f"Invalid data in CSV row(s) {', '.join(row_numbers)}: "
            + "; ".join(issues)
            + ". Correct these rows and upload the CSV again."
        )

    frame["_record_id"] = range(1, len(frame) + 1)
    frame["month"] = frame["date"].dt.to_period("M").astype(str)
    return frame


def request_completion(client, system_prompt, user_prompt, json_mode=False):
    parameters = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_completion_tokens": 1400,
    }
    if json_mode:
        parameters["response_format"] = {"type": "json_object"}
    completion = client.chat.completions.create(**parameters)
    if not completion.choices:
        raise InvalidAIResponse("The AI returned no response choices.")
    content = completion.choices[0].message.content
    if not isinstance(content, str) or not content.strip():
        raise InvalidAIResponse("The AI returned an empty response.")
    return content.strip()


def extract_complaints(client, review, system_prompt, user_prompt_template):
    content = request_completion(
        client,
        system_prompt,
        user_prompt_template.format(review=review),
        json_mode=True,
    )
    try:
        result = json.loads(content)
    except json.JSONDecodeError as error:
        raise InvalidAIResponse("The AI response was not valid JSON.") from error

    if not isinstance(result, dict) or not isinstance(result.get("complaints"), list):
        raise InvalidAIResponse(
            'Expected a JSON object with a "complaints" array.'
        )

    complaints = result["complaints"]
    for index, complaint in enumerate(complaints, start=1):
        if not isinstance(complaint, dict):
            raise InvalidAIResponse(f"Complaint {index} must be a JSON object.")
        for field in ("issue", "department", "severity", "evidence"):
            if not isinstance(complaint.get(field), str) or not complaint[field].strip():
                raise InvalidAIResponse(
                    f"Complaint {index} is missing a non-empty {field} string."
                )
        if complaint["department"] not in DEPARTMENTS:
            raise InvalidAIResponse(
                f'Complaint {index} has an unsupported department: {complaint["department"]}.'
            )
        if complaint["severity"] not in SEVERITIES:
            raise InvalidAIResponse(
                f'Complaint {index} has an unsupported severity: {complaint["severity"]}.'
            )
        if complaint["evidence"] not in review:
            raise InvalidAIResponse(
                f"Complaint {index} evidence is not an exact quote from the review."
            )
    return complaints


def get_prompt(filename):
    return (ROOT / "prompts" / filename).read_text(encoding="utf-8")


def show_api_error(error):
    st.error(f"Groq API request failed: {error}")


st.set_page_config(page_title="Guest Review Insights", layout="wide")
st.title("Guest Review Insights")
st.write(
    "Explore review ratings with pandas, extract evidence-backed complaints, "
    "and draft a response to a selected review."
)
st.caption(
    "AI output is a draft for staff review. Ratings, averages, filters, and counts "
    "are calculated from the uploaded CSV with pandas."
)

uploaded_file = st.file_uploader("Upload a reviews CSV", type=["csv"])
if uploaded_file is None:
    st.info("Upload a CSV with date, branch, rating, and review columns to begin.")
    st.stop()

raw_bytes = uploaded_file.getvalue()
try:
    uploaded_frame = pd.read_csv(BytesIO(raw_bytes))
except pd.errors.EmptyDataError:
    st.error("The uploaded file is empty or has no readable CSV headers.")
    st.stop()
except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
    st.error(f"Could not read this file as a valid CSV: {error}")
    st.stop()

if uploaded_frame.empty:
    st.error("The uploaded CSV contains no data rows.")
    st.stop()

st.subheader("CSV preview")
st.dataframe(uploaded_frame.head(10), use_container_width=True)
try:
    reviews = validate_csv(uploaded_frame)
except ValueError as error:
    st.error(str(error))
    st.stop()

upload_id = hashlib.sha256(raw_bytes).hexdigest()
results_key = f"complaint_results_{upload_id}"
errors_key = f"complaint_errors_{upload_id}"
if results_key not in st.session_state:
    st.session_state[results_key] = {}
if errors_key not in st.session_state:
    st.session_state[errors_key] = []

available_months = sorted(reviews["month"].unique(), reverse=True)
available_branches = sorted(reviews["branch"].unique())
with st.sidebar:
    st.header("Filters")
    selected_month = st.selectbox("Month", ["All months"] + available_months)
    selected_branch = st.selectbox("Branch", ["All branches"] + available_branches)

filtered_reviews = reviews.copy()
if selected_month != "All months":
    filtered_reviews = filtered_reviews[filtered_reviews["month"] == selected_month]
if selected_branch != "All branches":
    filtered_reviews = filtered_reviews[filtered_reviews["branch"] == selected_branch]

st.subheader("Ratings")
if filtered_reviews.empty:
    st.info("No reviews match the selected filters.")
else:
    average_by_branch_month = (
        filtered_reviews.groupby(["branch", "month"], as_index=False)["rating"]
        .mean()
        .rename(columns={"rating": "average_rating"})
        .sort_values(["month", "branch"])
    )
    st.dataframe(
        average_by_branch_month.style.format({"average_rating": "{:.2f}"}),
        use_container_width=True,
        hide_index=True,
    )

    comparison_reviews = reviews
    if selected_month != "All months":
        comparison_reviews = comparison_reviews[
            comparison_reviews["month"] == selected_month
        ]
    branch_comparison = (
        comparison_reviews.groupby("branch", as_index=False)["rating"]
        .mean()
        .rename(columns={"rating": "average_rating"})
        .sort_values("branch")
    )
    st.subheader("Branch comparison")
    st.caption("Comparison uses all branches for the selected month, if any.")
    st.bar_chart(branch_comparison.set_index("branch")["average_rating"])

st.subheader("Complaint extraction")
api_key = get_api_key()
if not api_key:
    st.warning(
        "Set GROQ_API_KEY in Streamlit secrets or a local .env file to enable AI features."
    )
client = Groq(api_key=api_key) if api_key else None

if st.button(
    "Extract complaints from filtered reviews",
    disabled=client is None or filtered_reviews.empty,
):
    extraction_system_prompt = get_prompt("complaint_extraction_system.txt")
    extraction_user_template = get_prompt("complaint_extraction_user.txt")
    extracted = {}
    extraction_errors = []
    progress = st.progress(0)
    rows = list(filtered_reviews.iterrows())
    for position, (_, row) in enumerate(rows, start=1):
        record_id = int(row["_record_id"])
        try:
            extracted[record_id] = extract_complaints(
                client,
                row["review"],
                extraction_system_prompt,
                extraction_user_template,
            )
        except APIError as error:
            extraction_errors.append((record_id, f"Groq API request failed: {error}"))
        except InvalidAIResponse as error:
            extraction_errors.append((record_id, f"Invalid AI output: {error}"))
        progress.progress(position / len(rows))
    st.session_state[results_key] = extracted
    st.session_state[errors_key] = extraction_errors
    st.rerun()

if st.session_state[errors_key]:
    with st.expander("Review extraction errors"):
        for record_id, message in st.session_state[errors_key]:
            st.error(f"Review {record_id}: {message}")

complaint_rows = []
for record_id, complaints in st.session_state[results_key].items():
    review_row = reviews.loc[reviews["_record_id"] == int(record_id)].iloc[0]
    for complaint in complaints:
        complaint_rows.append(
            {
                "record_id": int(record_id),
                "date": review_row["date"],
                "branch": review_row["branch"],
                "rating": review_row["rating"],
                "issue": complaint["issue"],
                "department": complaint["department"],
                "severity": complaint["severity"],
                "evidence": complaint["evidence"],
            }
        )

complaints_frame = pd.DataFrame(
    complaint_rows,
    columns=[
        "record_id",
        "date",
        "branch",
        "rating",
        "issue",
        "department",
        "severity",
        "evidence",
    ],
)
visible_ids = filtered_reviews["_record_id"].tolist()
visible_complaints = complaints_frame[
    complaints_frame["record_id"].isin(visible_ids)
]

if not st.session_state[results_key]:
    st.info("Run complaint extraction to populate the department-wise complaint list.")
elif not complaint_rows:
    st.info("No complaints were identified in the reviews analyzed so far.")
else:
    st.subheader("Department-wise complaints")
    severity_counts = pd.crosstab(
        visible_complaints["department"], visible_complaints["severity"]
    ).reindex(index=DEPARTMENTS, columns=SEVERITIES, fill_value=0)
    severity_counts["Total"] = severity_counts.sum(axis=1)
    st.dataframe(severity_counts, use_container_width=True)

    department_filter = st.selectbox(
        "Department", ["All departments"] + DEPARTMENTS
    )
    department_complaints = visible_complaints
    if department_filter != "All departments":
        department_complaints = department_complaints[
            department_complaints["department"] == department_filter
        ]
    st.dataframe(department_complaints, use_container_width=True, hide_index=True)
    st.download_button(
        "Download complaints as CSV",
        data=department_complaints.to_csv(index=False).encode("utf-8"),
        file_name="complaints.csv",
        mime="text/csv",
    )

st.subheader("Draft a management response")
if filtered_reviews.empty:
    st.info("Select filters that include at least one review to draft a response.")
else:
    review_labels = {
        int(row["_record_id"]): (
            f'Review {int(row["_record_id"])} | {row["branch"]} | '
            f'{row["date"].date()} | rating {row["rating"]:g}'
        )
        for _, row in filtered_reviews.iterrows()
    }
    selected_record = st.selectbox(
        "Select a review",
        list(review_labels),
        format_func=lambda record_id: review_labels[record_id],
    )
    selected_review = filtered_reviews.loc[
        filtered_reviews["_record_id"] == selected_record, "review"
    ].iloc[0]
    st.text_area("Selected review", selected_review, disabled=True)
    if st.button("Draft management response", disabled=client is None):
        try:
            response = request_completion(
                client,
                get_prompt("management_response_system.txt"),
                get_prompt("management_response_user.txt").format(
                    review=selected_review
                ),
            )
            st.session_state[f"response_{upload_id}_{selected_record}"] = response
        except APIError as error:
            show_api_error(error)
        except InvalidAIResponse as error:
            st.error(f"Could not use the AI response: {error}")
    saved_response = st.session_state.get(
        f"response_{upload_id}_{selected_record}"
    )
    if saved_response:
        st.text_area("Draft response (review before sending)", saved_response, height=160)
