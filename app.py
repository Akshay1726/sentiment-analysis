import re
import io
import sqlite3
from pathlib import Path
from datetime import datetime

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Samsung Review Intelligence",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "sentiment_model.joblib"
DB_PATH = BASE_DIR / "sentiment_history.db"
SENTIMENT_ORDER = ["Positive", "Neutral", "Negative"]
SENTIMENT_COLORS = {
    "Positive": "#16a34a",
    "Neutral": "#d97706",
    "Negative": "#dc2626",
}


# ----------------------------- Database ---------------------------------
def get_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT NOT NULL,
            review_text TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            source TEXT NOT NULL,
            batch_name TEXT
        )
    """)
    conn.commit()
    return conn


def save_predictions(records):
    if not records:
        return
    conn = get_connection()
    conn.executemany(
        """INSERT INTO predictions
           (created_at, review_text, sentiment, source, batch_name)
           VALUES (?, ?, ?, ?, ?)""",
        records,
    )
    conn.commit()
    conn.close()


def read_history():
    conn = get_connection()
    frame = pd.read_sql_query(
        """SELECT id, created_at, review_text, sentiment, source, batch_name
           FROM predictions ORDER BY id DESC""",
        conn,
    )
    conn.close()
    if not frame.empty:
        frame["created_at"] = pd.to_datetime(frame["created_at"], errors="coerce")
    return frame


def clear_history():
    conn = get_connection()
    conn.execute("DELETE FROM predictions")
    conn.commit()
    conn.close()


# ----------------------------- Model ------------------------------------
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "sentiment_model.joblib is missing. Keep it in the same folder as app.py."
        )
    return joblib.load(MODEL_PATH)


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<.*?>|https?://\S+|www\.\S+", " ", text)
    text = text.replace("can't", "can not").replace("n't", " not")
    text = re.sub(r"[^a-z\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def get_review_column(frame):
    if "review" in frame.columns:
        return frame["review"].fillna("").astype(str)
    if {"title", "body"}.issubset(frame.columns):
        return frame["title"].fillna("").astype(str) + " " + frame["body"].fillna("").astype(str)
    return None


def make_distribution(frame, column="sentiment"):
    if frame.empty or column not in frame.columns:
        return pd.DataFrame(columns=["sentiment", "count", "percentage"])
    counts = frame[column].value_counts().reindex(SENTIMENT_ORDER, fill_value=0)
    total = int(counts.sum())
    percentages = (counts / total * 100).round(2) if total else counts.astype(float)
    return pd.DataFrame({
        "sentiment": SENTIMENT_ORDER,
        "count": counts.values,
        "percentage": percentages.values,
    })


def build_pdf_report(history, distribution, start_date=None, end_date=None):
    # ReportLab is listed in requirements.txt.
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=36, leftMargin=36)
    styles = getSampleStyleSheet()
    story = [
        Paragraph("Samsung Customer Review Sentiment Report", styles["Title"]),
        Spacer(1, 8),
        Paragraph(f"Generated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}", styles["Normal"]),
        Paragraph(f"Records included: {len(history)}", styles["Normal"]),
        Spacer(1, 14),
    ]
    if start_date or end_date:
        story.append(Paragraph(f"Date filter: {start_date or 'All'} to {end_date or 'All'}", styles["Normal"]))
        story.append(Spacer(1, 8))

    table_data = [["Sentiment", "Reviews", "Percentage"]]
    for row in distribution.itertuples(index=False):
        table_data.append([row.sentiment, str(row.count), f"{row.percentage:.2f}%"])
    table = Table(table_data, colWidths=[190, 100, 100])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243b53")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
        ("BACKGROUND", (0, 1), (-1, -1), colors.whitesmoke),
    ]))
    story.extend([Paragraph("Sentiment distribution", styles["Heading2"]), table, Spacer(1, 14)])
    story.append(Paragraph("Recent prediction records", styles["Heading2"]))
    recent = [["Date", "Sentiment", "Source", "Review"]]
    for row in history.head(30).itertuples(index=False):
        date_text = row.created_at.strftime("%Y-%m-%d %H:%M") if pd.notna(row.created_at) else ""
        review = str(row.review_text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        recent.append([date_text, row.sentiment, row.source, Paragraph(review[:350], styles["BodyText"])])
    recent_table = Table(recent, colWidths=[82, 65, 55, 250], repeatRows=1)
    recent_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#243b53")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.grey),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTSIZE", (0, 0), (-1, -1), 7),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(recent_table)
    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()


# ----------------------------- Header/sidebar ---------------------------
st.title("💬 Samsung Customer Review Intelligence")
st.caption("Three-class sentiment prediction, persistent history, analytics and downloadable reports.")

with st.sidebar:
    st.header("Project controls")
    st.write("**Model:** TF-IDF word + character n-grams with class-balanced Linear SVM")
    st.write("**Classes:** Positive · Neutral · Negative")
    st.divider()
    st.info("Prediction history is stored in a local SQLite database named `sentiment_history.db`.")
    st.caption("For Streamlit Cloud, local files may not be permanent across app restarts. Use an external database for durable production history.")

try:
    model = load_model()
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

history_all = read_history()

# ----------------------------- Main navigation -------------------------
tab_dashboard, tab_single, tab_batch, tab_history, tab_reports, tab_about = st.tabs([
    "📊 Dashboard", "✍️ Single Review", "📁 Batch Analysis",
    "🕘 History", "📄 Reports", "ℹ️ Model Details"
])

with tab_dashboard:
    st.subheader("Overall sentiment dashboard")
    hist = read_history()
    dist = make_distribution(hist)
    total = len(hist)
    positive_pct = float(dist.loc[dist.sentiment == "Positive", "percentage"].iloc[0]) if total else 0
    neutral_pct = float(dist.loc[dist.sentiment == "Neutral", "percentage"].iloc[0]) if total else 0
    negative_pct = float(dist.loc[dist.sentiment == "Negative", "percentage"].iloc[0]) if total else 0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total predictions", f"{total:,}")
    c2.metric("Positive", f"{positive_pct:.1f}%")
    c3.metric("Neutral", f"{neutral_pct:.1f}%")
    c4.metric("Negative", f"{negative_pct:.1f}%")

    if total:
        left, right = st.columns(2)
        with left:
            st.markdown("**Sentiment share (%)**")
            fig = px.pie(
                dist, names="sentiment", values="count", hole=0.48,
                color="sentiment", color_discrete_map=SENTIMENT_COLORS,
            )
            fig.update_traces(textposition="inside", texttemplate="%{label}<br>%{percent}")
            fig.update_layout(margin=dict(t=15, b=10, l=10, r=10), legend_title_text="")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("**Sentiment count and percentage**")
            fig = px.bar(
                dist, x="sentiment", y="percentage", text="percentage",
                color="sentiment", color_discrete_map=SENTIMENT_COLORS,
                category_orders={"sentiment": SENTIMENT_ORDER},
            )
            fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
            fig.update_layout(yaxis_title="Reviews (%)", xaxis_title="", showlegend=False,
                              yaxis_range=[0, max(100, float(dist["percentage"].max()) + 10)])
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Prediction activity over time**")
        daily = hist.dropna(subset=["created_at"]).copy()
        if not daily.empty:
            daily["date"] = daily["created_at"].dt.date.astype(str)
            trend = daily.groupby(["date", "sentiment"]).size().reset_index(name="reviews")
            fig = px.line(
                trend, x="date", y="reviews", color="sentiment", markers=True,
                color_discrete_map=SENTIMENT_COLORS,
            )
            fig.update_layout(xaxis_title="Date", yaxis_title="Number of predictions")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No dated prediction activity is available yet.")
        st.markdown("**Latest predictions**")
        st.dataframe(hist.head(10), use_container_width=True, hide_index=True)
    else:
        st.info("No prediction history yet. Run a single review or batch CSV prediction to populate this dashboard.")

with tab_single:
    st.subheader("Analyze one customer review")
    title = st.text_input("Review title (optional)", key="single_title", placeholder="Example: Battery life")
    body = st.text_area("Customer review", key="single_body", height=150,
                        placeholder="Type or paste the customer review here...")
    if st.button("Predict sentiment", type="primary", key="single_predict"):
        full_review = (title + " " + body).strip()
        cleaned = clean_text(full_review)
        if not cleaned:
            st.warning("Please enter review text.")
        else:
            prediction = str(model.predict([cleaned])[0])
            timestamp = datetime.now().isoformat(timespec="seconds")
            save_predictions([(timestamp, full_review, prediction, "Single", None)])
            st.session_state["last_prediction"] = (prediction, full_review)
            if prediction == "Positive":
                st.success(f"Predicted sentiment: **{prediction}** 😊")
            elif prediction == "Negative":
                st.error(f"Predicted sentiment: **{prediction}** ☹️")
            else:
                st.info(f"Predicted sentiment: **{prediction}** 😐")
            st.caption("This prediction has been saved to history.")
    if "last_prediction" in st.session_state:
        label, review = st.session_state["last_prediction"]
        st.write("**Most recent result:**", label)
        st.write(review)

with tab_batch:
    st.subheader("Upload and analyze multiple reviews")
    st.write("CSV must contain a `review` column, or both `title` and `body` columns.")
    uploaded = st.file_uploader("Upload review CSV", type=["csv"], key="batch_upload")
    if uploaded is not None:
        try:
            batch = pd.read_csv(uploaded)
            texts = get_review_column(batch)
            if texts is None:
                st.error("CSV needs a `review` column or both `title` and `body` columns.")
            else:
                cleaned = texts.map(clean_text)
                valid = cleaned.str.len() > 0
                batch["predicted_sentiment"] = "Invalid / Empty"
                if valid.any():
                    batch.loc[valid, "predicted_sentiment"] = model.predict(cleaned[valid].tolist())
                st.dataframe(batch, use_container_width=True, hide_index=True)

                batch_name = uploaded.name
                if st.button("Save batch results to history", type="primary"):
                    now = datetime.now().isoformat(timespec="seconds")
                    records = [
                        (now, str(text), str(label), "Batch", batch_name)
                        for text, label in zip(texts[valid], batch.loc[valid, "predicted_sentiment"])
                    ]
                    save_predictions(records)
                    st.success(f"Saved {len(records):,} predictions to history.")
                    st.rerun()

                csv_bytes = batch.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "Download batch prediction CSV", csv_bytes,
                    file_name="samsung_sentiment_predictions.csv", mime="text/csv",
                )
                batch_dist = make_distribution(
                    batch.loc[valid].rename(columns={"predicted_sentiment": "sentiment"}),
                    column="sentiment",
                )
                if not batch_dist.empty:
                    st.markdown("**Batch sentiment percentages**")
                    fig = px.bar(batch_dist, x="sentiment", y="percentage", text="percentage",
                                 color="sentiment", color_discrete_map=SENTIMENT_COLORS,
                                 category_orders={"sentiment": SENTIMENT_ORDER})
                    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                    fig.update_layout(yaxis_title="Reviews (%)", xaxis_title="", showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
        except Exception as exc:
            st.error(f"Could not process CSV: {exc}")

with tab_history:
    st.subheader("Saved prediction history")
    hist = read_history()
    if hist.empty:
        st.info("History is empty. Predictions will appear here after analysis.")
    else:
        f1, f2, f3 = st.columns(3)
        selected_sentiment = f1.multiselect("Filter sentiment", SENTIMENT_ORDER, default=SENTIMENT_ORDER)
        selected_source = f2.multiselect("Filter source", sorted(hist["source"].dropna().unique().tolist()),
                                         default=sorted(hist["source"].dropna().unique().tolist()))
        search_text = f3.text_input("Search review text")
        filtered = hist[
            hist["sentiment"].isin(selected_sentiment) & hist["source"].isin(selected_source)
        ]
        if search_text.strip():
            filtered = filtered[filtered["review_text"].str.contains(search_text, case=False, na=False)]
        st.caption(f"Showing {len(filtered):,} of {len(hist):,} records")
        st.dataframe(filtered, use_container_width=True, hide_index=True)
        st.download_button(
            "Export filtered history CSV",
            filtered.to_csv(index=False).encode("utf-8-sig"),
            file_name="sentiment_history.csv", mime="text/csv",
        )
        with st.expander("Delete history"):
            st.warning("This permanently deletes all saved prediction records from the local SQLite database.")
            confirm = st.checkbox("I understand and want to delete all history.")
            if st.button("Delete all history", disabled=not confirm):
                clear_history()
                st.success("History deleted.")
                st.rerun()

with tab_reports:
    st.subheader("Generate sentiment reports")
    hist = read_history()
    if hist.empty:
        st.info("Run predictions first. Reports are generated from saved prediction history.")
    else:
        min_date = hist["created_at"].min().date()
        max_date = hist["created_at"].max().date()
        date_range = st.date_input("Report date range", value=(min_date, max_date),
                                   min_value=min_date, max_value=max_date)
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_date, end_date = date_range
            report_data = hist[
                hist["created_at"].dt.date.between(start_date, end_date)
            ].copy()
        else:
            start_date, end_date = min_date, max_date
            report_data = hist.copy()

        report_dist = make_distribution(report_data)
        total_report = len(report_data)
        st.metric("Records in selected report", f"{total_report:,}")
        st.dataframe(report_dist, use_container_width=True, hide_index=True)

        if total_report:
            fig = px.bar(report_dist, x="sentiment", y="percentage", text="percentage",
                         color="sentiment", color_discrete_map=SENTIMENT_COLORS,
                         category_orders={"sentiment": SENTIMENT_ORDER})
            fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig.update_layout(yaxis_title="Percentage of reviews", xaxis_title="", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

            csv_data = report_data.to_csv(index=False).encode("utf-8-sig")
            st.download_button("Download detailed report (CSV)", csv_data,
                               "sentiment_detailed_report.csv", "text/csv")

            excel_buffer = io.BytesIO()
            with pd.ExcelWriter(excel_buffer, engine="openpyxl") as writer:
                report_data.to_excel(writer, sheet_name="Prediction History", index=False)
                report_dist.to_excel(writer, sheet_name="Sentiment Summary", index=False)
            st.download_button("Download complete report (Excel)", excel_buffer.getvalue(),
                               "sentiment_analysis_report.xlsx",
                               "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

            try:
                pdf_data = build_pdf_report(report_data, report_dist, start_date, end_date)
                st.download_button("Download summary report (PDF)", pdf_data,
                                   "sentiment_analysis_report.pdf", "application/pdf")
            except Exception as exc:
                st.warning(f"PDF report unavailable: {exc}")

with tab_about:
    st.subheader("Model details")
    st.markdown("""
    - **Text features:** Word-level TF-IDF (unigrams + bigrams) and character-level TF-IDF (3–5 character n-grams).
    - **Classifier:** Linear Support Vector Classifier (LinearSVC).
    - **Class handling:** `class_weight='balanced'` gives additional influence to less frequent sentiment classes, including Neutral.
    - **Labels:** Positive, Neutral and Negative.
    """)
    st.info("LinearSVC does not provide calibrated probabilities by default. This application displays predicted classes and observed history percentages, not fabricated per-review confidence scores.")
    st.warning("This is an educational/demo project. Predictions may be uncertain, especially for short or mixed-opinion reviews.")
