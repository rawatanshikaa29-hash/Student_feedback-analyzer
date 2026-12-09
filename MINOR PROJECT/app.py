"""
Student Feedback Analyzer (Advanced Sentiment Analysis)
BCA P31 - Minor Project
Run:  streamlit run app.py
"""
import re
import sqlite3
import random
from datetime import datetime, timedelta

import pandas as pd
import plotly.express as px
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from collections import Counter

DB_PATH = "feedback.db"

# ---------------------------------------------------------------
# 1. ASPECT KEYWORDS (simple dictionary - easy to extend)
# ---------------------------------------------------------------
ASPECTS = {
    "Teaching": ["teacher", "teachers", "faculty", "professor", "teaching", "lecture",
                 "lectures", "class", "classes", "syllabus", "sir", "madam", "mam", "doubt"],
    "Fees": ["fee", "fees", "fund", "scholarship", "expensive", "costly", "payment", "charges"],
    "Hostel": ["hostel", "room", "rooms", "warden", "mess", "laundry", "wifi"],
    "Placement": ["placement", "placements", "job", "jobs", "recruiter", "recruiters",
                  "internship", "internships", "company", "companies", "package", "drive"],
    "Canteen": ["canteen", "food", "cafeteria", "lunch", "snacks", "tea", "coffee"],
    "Infrastructure": ["library", "lab", "labs", "campus", "classroom", "building", "ac",
                       "projector", "computer", "computers", "washroom", "internet", "parking"],
    "Exams": ["exam", "exams", "paper", "papers", "result", "results", "marks", "evaluation", "assignment"],
    "Administration": ["office", "admin", "administration", "staff", "management", "notice",
                       "attendance", "certificate", "documents"],
}

# ---------------------------------------------------------------
# 2. SENTIMENT (VADER + a few Hinglish words)
# ---------------------------------------------------------------
analyzer = SentimentIntensityAnalyzer()
analyzer.lexicon.update({
    "bekar": -2.5, "bakwas": -2.8, "kharab": -2.5, "ghatiya": -3.0, "faltu": -2.0,
    "accha": 1.8, "acha": 1.8, "badhiya": 2.5, "mast": 2.2, "zabardast": 3.0,
    "shandar": 3.0, "behtareen": 3.0, "dikkat": -1.8, "problem": -1.8, "slow": -1.5,
})


def label_from_score(score: float) -> str:
    if score >= 0.05:
        return "Positive"
    if score <= -0.05:
        return "Negative"
    return "Neutral"


def analyze_text(text: str):
    """Returns (overall_score, overall_label, [(aspect, score, label), ...])"""
    text = str(text).strip()
    overall = analyzer.polarity_scores(text)["compound"]

    # split into small parts so "teaching is good but hostel is bad" is handled correctly
    clauses = re.split(r"[.!?;\n]|\bbut\b|\bhowever\b|\bwhereas\b|\bthough\b", text, flags=re.I)
    found = {}
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        words = set(re.findall(r"[a-zA-Z']+", clause.lower()))
        clause_score = analyzer.polarity_scores(clause)["compound"]
        for aspect, keywords in ASPECTS.items():
            if words.intersection(keywords):
                found.setdefault(aspect, []).append(clause_score)

    aspect_results = []
    for aspect, scores in found.items():
        avg = sum(scores) / len(scores)
        aspect_results.append((aspect, avg, label_from_score(avg)))
    if not aspect_results:
        aspect_results.append(("General", overall, label_from_score(overall)))
    return overall, label_from_score(overall), aspect_results


# ---------------------------------------------------------------
# 3. DATABASE (SQLite)
# ---------------------------------------------------------------
def get_conn():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    with get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            student_name TEXT,
            feedback_text TEXT NOT NULL,
            score REAL,
            sentiment TEXT,
            created_at TEXT
        );
        CREATE TABLE IF NOT EXISTS aspects (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            feedback_id INTEGER,
            aspect TEXT,
            score REAL,
            sentiment TEXT,
            FOREIGN KEY (feedback_id) REFERENCES feedback(id) ON DELETE CASCADE
        );
        """)


def save_feedback(name, text, created_at=None):
    score, label, aspect_results = analyze_text(text)
    created_at = created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_conn() as conn:
        cur = conn.execute(
            "INSERT INTO feedback (student_name, feedback_text, score, sentiment, created_at) VALUES (?,?,?,?,?)",
            (name or "Anonymous", text, score, label, created_at),
        )
        fid = cur.lastrowid
        conn.executemany(
            "INSERT INTO aspects (feedback_id, aspect, score, sentiment) VALUES (?,?,?,?)",
            [(fid, a, s, l) for a, s, l in aspect_results],
        )
    return score, label, aspect_results


def load_feedback():
    with get_conn() as conn:
        return pd.read_sql("SELECT * FROM feedback ORDER BY created_at DESC", conn)


def load_aspects():
    with get_conn() as conn:
        return pd.read_sql(
            "SELECT a.*, f.created_at FROM aspects a JOIN feedback f ON f.id = a.feedback_id", conn
        )


def delete_feedback(fid):
    with get_conn() as conn:
        conn.execute("DELETE FROM feedback WHERE id = ?", (fid,))


def clear_all():
    with get_conn() as conn:
        conn.execute("DELETE FROM aspects")
        conn.execute("DELETE FROM feedback")


# ---------------------------------------------------------------
# 4. SAMPLE DATA (for demo)
# ---------------------------------------------------------------
SAMPLE_FEEDBACK = [
    "The teaching is excellent and faculty is very supportive.",
    "Hostel food is terrible and rooms are dirty.",
    "Placement drives are great, many companies visit every year.",
    "Fees are too high but the teaching quality is good.",
    "The library is well stocked and the labs are modern.",
    "Canteen food is tasty and affordable.",
    "Exam results are always delayed, very disappointing.",
    "Hostel wifi is very slow and the warden is rude.",
    "Placement support is poor, only a few companies came this year.",
    "Teachers explain concepts clearly and clear all doubts.",
    "Admin office staff is helpful and quick with certificates.",
    "Classrooms are too hot, AC is not working.",
    "Internship opportunities are amazing, I got a great offer.",
    "Fees are reasonable and scholarship support is nice.",
    "Teaching is boring, lectures are just reading slides.",
    "Canteen is overpriced and food quality is bad.",
    "The campus is beautiful and the library is peaceful.",
    "Exam paper was very tough but evaluation was fair.",
    "Hostel mess food is okay, nothing special.",
    "Attendance system is confusing and the office does not respond.",
    "Placement training sessions are very useful and motivating.",
    "Computer labs have slow internet and old computers.",
    "Faculty is friendly and always ready to help.",
    "Fees keep increasing every year, this is unfair.",
    "Hostel rooms are spacious and clean, I love it.",
    "Teaching bahut accha hai but canteen bekar hai.",
    "Placement mast hai, companies achhi aati hain.",
    "Exam results are on time and marks are fair.",
    "Parking is a big problem and the washroom is dirty.",
    "Overall a wonderful college experience with great teachers.",
]


def load_sample_data():
    random.seed(7)
    now = datetime.now()
    names = ["Riya", "Aman", "Neha", "Karan", "Simran", "Rahul", "Pooja", "Vikas", "Anjali", "Sahil"]
    for i, text in enumerate(SAMPLE_FEEDBACK):
        when = now - timedelta(days=random.randint(0, 25), hours=random.randint(0, 20))
        save_feedback(names[i % len(names)], text, when.strftime("%Y-%m-%d %H:%M:%S"))


# ---------------------------------------------------------------
# 5. INSIGHTS (auto-generated, no API needed)
# ---------------------------------------------------------------
def generate_insights(fb: pd.DataFrame, asp: pd.DataFrame):
    insights = []
    if fb.empty:
        return insights
    pos_pct = (fb["sentiment"] == "Positive").mean() * 100
    neg_pct = (fb["sentiment"] == "Negative").mean() * 100
    insights.append(f"Overall, **{pos_pct:.0f}%** feedback is positive and **{neg_pct:.0f}%** is negative.")

    spec = asp[asp["aspect"] != "General"]
    if not spec.empty:
        grp = spec.groupby("aspect").agg(
            total=("sentiment", "count"),
            neg=("sentiment", lambda s: (s == "Negative").sum()),
            pos=("sentiment", lambda s: (s == "Positive").sum()),
        )
        grp["neg_pct"] = grp["neg"] / grp["total"] * 100
        grp["pos_pct"] = grp["pos"] / grp["total"] * 100
        worst = grp.sort_values(["neg_pct", "total"], ascending=False).iloc[0]
        best = grp.sort_values(["pos_pct", "total"], ascending=False).iloc[0]
        insights.append(
            f"🔴 Biggest problem area: **{grp.sort_values(['neg_pct','total'], ascending=False).index[0]}** "
            f"({worst['neg_pct']:.0f}% negative out of {int(worst['total'])} mentions)."
        )
        insights.append(
            f"🟢 Strongest area: **{grp.sort_values(['pos_pct','total'], ascending=False).index[0]}** "
            f"({best['pos_pct']:.0f}% positive out of {int(best['total'])} mentions)."
        )
        most = grp["total"].idxmax()
        insights.append(f"💬 Most discussed topic: **{most}** ({int(grp.loc[most, 'total'])} mentions).")

        # recommendation
        suggestions = {
            "Hostel": "improve hostel food quality, cleanliness and wifi speed",
            "Teaching": "review teaching methods and add more interactive sessions",
            "Fees": "review the fee structure and promote scholarship options",
            "Placement": "invite more companies and increase placement training",
            "Canteen": "improve canteen food quality and pricing",
            "Infrastructure": "repair classrooms, labs and internet facilities",
            "Exams": "publish results on time and keep evaluation transparent",
            "Administration": "make office response faster and processes simpler",
        }
        top_neg = grp.sort_values(["neg_pct", "total"], ascending=False).index[0]
        if top_neg in suggestions and worst["neg_pct"] > 0:
            insights.append(f"✅ Suggested action: the college should {suggestions[top_neg]}.")

    # trend: last 7 days vs before
    fb = fb.copy()
    fb["date"] = pd.to_datetime(fb["created_at"], errors="coerce")
    recent = fb[fb["date"] >= datetime.now() - timedelta(days=7)]
    older = fb[fb["date"] < datetime.now() - timedelta(days=7)]
    if len(recent) >= 3 and len(older) >= 3:
        diff = recent["score"].mean() - older["score"].mean()
        if diff < -0.1:
            insights.append("⚠️ **Alert:** feedback in the last 7 days is more negative than before.")
        elif diff > 0.1:
            insights.append("📈 Feedback in the last 7 days is improving compared to before.")
    return insights


# ---------------------------------------------------------------
# 6. UI
# ---------------------------------------------------------------
COLORS = {"Positive": "#2ecc71", "Neutral": "#f1c40f", "Negative": "#e74c3c"}


def page_add():
    st.header("📝 Add Feedback")
    with st.form("fb_form", clear_on_submit=True):
        name = st.text_input("Student name (optional)")
        text = st.text_area("Write your feedback", height=130,
                            placeholder="e.g. Teaching is great but hostel food is bad.")
        submitted = st.form_submit_button("Analyze & Save")
    if submitted:
        if not text.strip():
            st.warning("Please write some feedback first.")
            return
        score, label, aspects = save_feedback(name, text)
        icon = {"Positive": "😊", "Neutral": "😐", "Negative": "😞"}[label]
        st.success(f"Saved! Overall sentiment: {icon} **{label}** (score {score:.2f})")
        st.write("**Aspect-wise result:**")
        st.dataframe(
            pd.DataFrame(aspects, columns=["Aspect", "Score", "Sentiment"]).round(2),
            hide_index=True, width="stretch",
        )


def page_dashboard():
    st.header("📊 Dashboard")
    fb, asp = load_feedback(), load_aspects()
    if fb.empty:
        st.info("No data yet. Add feedback, upload a CSV, or click **Load sample data** in the sidebar.")
        return

    # filters
    fb["date"] = pd.to_datetime(fb["created_at"], errors="coerce")
    min_d, max_d = fb["date"].min().date(), fb["date"].max().date()
    c1, c2 = st.columns(2)
    start = c1.date_input("From", min_d, min_value=min_d, max_value=max_d)
    end = c2.date_input("To", max_d, min_value=min_d, max_value=max_d)
    mask = (fb["date"].dt.date >= start) & (fb["date"].dt.date <= end)
    fb = fb[mask]
    asp = asp[asp["feedback_id"].isin(fb["id"])]
    if fb.empty:
        st.warning("No feedback in this date range.")
        return

    # KPI cards
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total feedback", len(fb))
    k2.metric("Positive", f"{(fb['sentiment'] == 'Positive').mean() * 100:.0f}%")
    k3.metric("Negative", f"{(fb['sentiment'] == 'Negative').mean() * 100:.0f}%")
    k4.metric("Avg score", f"{fb['score'].mean():.2f}")

    # insights
    st.subheader("💡 Auto Insights")
    for line in generate_insights(fb, asp):
        st.markdown(f"- {line}")

    # charts
    st.subheader("Charts")
    left, right = st.columns(2)
    counts = fb["sentiment"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]
    left.plotly_chart(
        px.pie(counts, names="Sentiment", values="Count", color="Sentiment",
               color_discrete_map=COLORS, hole=0.4, title="Overall Sentiment"),
        width="stretch",
    )
    asp_counts = asp.groupby(["aspect", "sentiment"]).size().reset_index(name="Count")
    right.plotly_chart(
        px.bar(asp_counts, x="aspect", y="Count", color="sentiment", barmode="stack",
               color_discrete_map=COLORS, title="Aspect-wise Sentiment",
               labels={"aspect": "Aspect", "sentiment": "Sentiment"}),
        width="stretch",
    )

    trend = fb.groupby(fb["date"].dt.date)["score"].mean().reset_index()
    trend.columns = ["Date", "Avg Score"]
    if len(trend) > 1:
        st.plotly_chart(px.line(trend, x="Date", y="Avg Score", markers=True,
                                title="Sentiment Trend Over Time"), width="stretch")

    # most used words (simple replacement for word cloud, no extra library needed)
    st.subheader("🔤 Most Used Words")
    stop = {"is", "are", "the", "and", "a", "an", "to", "of", "in", "it", "this", "that", "very", "also",
            "but", "for", "on", "with", "was", "were", "be", "i", "my", "we", "our", "so", "too", "not",
            "hai", "ka", "ki", "ke", "me", "at", "as", "all", "every", "year", "only", "few", "many",
            "are", "have", "has", "had", "do", "does", "no", "can", "just", "from", "they", "them"}
    words = re.findall(r"[a-zA-Z']{3,}", " ".join(fb["feedback_text"].astype(str)).lower())
    top = Counter(w for w in words if w not in stop).most_common(15)
    if top:
        wdf = pd.DataFrame(top, columns=["Word", "Count"]).sort_values("Count")
        st.plotly_chart(px.bar(wdf, x="Count", y="Word", orientation="h", title="Top 15 words in feedback"),
                        width="stretch")

    # top negative
    st.subheader("🔴 Most Negative Feedback")
    worst = fb.sort_values("score").head(5)[["student_name", "feedback_text", "score"]]
    st.dataframe(worst.rename(columns={"student_name": "Student", "feedback_text": "Feedback",
                                       "score": "Score"}).round(2),
                 hide_index=True, width="stretch")


def page_records():
    st.header("🗂️ All Records")
    fb = load_feedback()
    if fb.empty:
        st.info("No records yet.")
        return
    f1, f2 = st.columns(2)
    sent = f1.multiselect("Sentiment", ["Positive", "Neutral", "Negative"],
                          default=["Positive", "Neutral", "Negative"])
    search = f2.text_input("Search text")
    view = fb[fb["sentiment"].isin(sent)]
    if search:
        view = view[view["feedback_text"].str.contains(search, case=False, na=False)]
    st.dataframe(view, hide_index=True, width="stretch")
    st.download_button("⬇️ Download as CSV", view.to_csv(index=False).encode("utf-8"),
                       "feedback_results.csv", "text/csv")

    st.divider()
    st.subheader("Delete a record")
    if not view.empty:
        del_id = st.selectbox("Select record ID", view["id"].tolist())
        if st.button("Delete"):
            delete_feedback(int(del_id))
            st.success("Deleted.")
            st.rerun()


def page_upload():
    st.header("📁 Bulk Upload (CSV)")
    st.caption("CSV must have a column named **feedback**. Optional columns: **name**, **date**.")
    file = st.file_uploader("Upload CSV", type="csv")
    if file is not None:
        df = pd.read_csv(file)
        df.columns = [c.strip().lower() for c in df.columns]
        if "feedback" not in df.columns:
            st.error("Column 'feedback' not found in your CSV.")
            return
        st.dataframe(df.head(), width="stretch")
        if st.button("Analyze & Save All"):
            progress = st.progress(0)
            for i, row in df.iterrows():
                text = str(row["feedback"]).strip()
                if not text or text.lower() == "nan":
                    continue
                name = str(row["name"]) if "name" in df.columns else "Anonymous"
                when = None
                if "date" in df.columns:
                    parsed = pd.to_datetime(row["date"], errors="coerce")
                    if pd.notna(parsed):
                        when = parsed.strftime("%Y-%m-%d %H:%M:%S")
                save_feedback(name, text, when)
                progress.progress((i + 1) / len(df))
            st.success(f"Done! {len(df)} feedback rows analyzed and saved.")


def page_about():
    st.header("ℹ️ About this Project")
    st.markdown("""
**Student Feedback Analyzer** - BCA P31 Minor Project

**What it does**
- Collects student feedback (single or bulk CSV)
- Finds sentiment using VADER (Positive / Neutral / Negative)
- Aspect-based analysis: Teaching, Fees, Hostel, Placement, Canteen, Infrastructure, Exams, Administration
- Stores everything in an SQLite database
- Dashboard: KPIs, pie chart, aspect chart, trend, top words chart, auto insights

**Tech:** Python, Streamlit, Pandas, SQLite, VADER, Plotly
""")


def main():
    st.set_page_config(page_title="Student Feedback Analyzer", page_icon="🎓", layout="wide")
    init_db()
    st.title("🎓 Student Feedback Analyzer")
    st.caption("Advanced sentiment analysis: aspect-based insights from student feedback")

    page = st.sidebar.radio("Menu", ["Dashboard", "Add Feedback", "Bulk Upload", "All Records", "About"])
    st.sidebar.divider()
    if st.sidebar.button("Load sample data (30 records)"):
        load_sample_data()
        st.sidebar.success("Sample data loaded!")
    if st.sidebar.button("Clear all data"):
        clear_all()
        st.sidebar.warning("All data deleted.")

    {"Dashboard": page_dashboard, "Add Feedback": page_add, "Bulk Upload": page_upload,
     "All Records": page_records, "About": page_about}[page]()


if __name__ == "__main__":
    main()
