
import streamlit as st
import pandas as pd
import hashlib
import io

from datetime import datetime
from pathlib import Path

from src.grading_engine import GradingEngine


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Smart Exam AI",
    page_icon="🎓",
    layout="wide"
)

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)

HISTORY_FILE = RESULTS_DIR / "grading_history.csv"


# ============================================================
# 2. STYLE
# ============================================================

st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    max-width: 1250px;
}

.header-box {
    padding: 25px;
    border-radius: 15px;
    background: linear-gradient(120deg, #dbeafe, #ede9fe);
    margin-bottom: 25px;
}

.header-box h1 {
    color: #1e293b;
    font-size: 35px;
}

.header-box p {
    color: #475569;
    font-size: 16px;
}

.score-box {
    padding: 25px;
    border-radius: 15px;
    background: #ecfdf5;
    text-align: center;
    border: 1px solid #a7f3d0;
}

.score-number {
    font-size: 45px;
    font-weight: bold;
    color: #047857;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. INITIALIZATION
# ============================================================

@st.cache_resource
def get_engine():
    return GradingEngine()


engine = get_engine()


# ============================================================
# 4. HISTORY FUNCTIONS
# ============================================================

HISTORY_COLUMNS = [
    "date",
    "question",
    "reference",
    "student_answer",
    "score",
    "justification",
    "source_batch",
    "source_row"
]


def load_history():

    if HISTORY_FILE.exists():

        history = pd.read_csv(HISTORY_FILE)

        for column in HISTORY_COLUMNS:

            if column not in history.columns:
                history[column] = pd.NA

        history["score"] = pd.to_numeric(
            history["score"],
            errors="coerce"
        )

        return history

    return pd.DataFrame(columns=HISTORY_COLUMNS)


def save_result(question, reference, answer, result):

    history = load_history()

    new_row = pd.DataFrame([{

        "date": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),

        "question": question,

        "reference": reference,

        "student_answer": answer,

        "score": result["score"],

        "justification": result["justification"],

        "source_batch": "",

        "source_row": pd.NA

    }])

    history = pd.concat(
        [history, new_row],
        ignore_index=True
    )

    history.to_csv(
        HISTORY_FILE,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 5. BATCH CHECKPOINT FUNCTIONS
# ============================================================

def get_batch_file(batch_id):

    return RESULTS_DIR / f"batch_{batch_id}_results.csv"


def load_batch_results(batch_file):

    if batch_file.exists():

        results = pd.read_csv(batch_file)

        required = [
            "row_id",
            "student_id",
            "question",
            "reference",
            "student_answer",
            "score",
            "justification",
            "status"
        ]

        if all(column in results.columns for column in required):
            return results

    return pd.DataFrame(columns=[
        "row_id",
        "student_id",
        "question",
        "reference",
        "student_answer",
        "score",
        "justification",
        "status"
    ])


def save_batch_results(results, batch_file):

    results = results.sort_values("row_id")

    results.to_csv(
        batch_file,
        index=False,
        encoding="utf-8-sig"
    )


def synchronize_batch_history(results, batch_id):

    history = load_history()

    successful = results[
        results["status"] == "Success"
    ]

    existing_sources = set()

    for _, row in history.iterrows():

        source_batch = row.get("source_batch")

        source_row = row.get("source_row")

        if pd.notna(source_batch) and pd.notna(source_row):

            existing_sources.add((
                str(source_batch),
                str(int(source_row))
            ))

    new_rows = []

    for _, row in successful.iterrows():

        source_key = (
            str(batch_id),
            str(int(row["row_id"]))
        )

        if source_key in existing_sources:
            continue

        new_rows.append({

            "date": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "question": row["question"],

            "reference": row["reference"],

            "student_answer": row["student_answer"],

            "score": row["score"],

            "justification": row["justification"],

            "source_batch": batch_id,

            "source_row": int(row["row_id"])

        })

    if new_rows:

        history = pd.concat(
            [history, pd.DataFrame(new_rows)],
            ignore_index=True
        )

        history.to_csv(
            HISTORY_FILE,
            index=False,
            encoding="utf-8-sig"
        )


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🎓 Smart Exam AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Accueil",
        "Dashboard",
        "Évaluation",
        "Correction en masse",
        "Historique"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Automatic Short Answer Grading\n\n"
    "Powered by Gemma 3:4b and Ollama."
)


# ============================================================
# 7. HOME
# ============================================================

if page == "Accueil":

    st.markdown("""
    <div class="header-box">
        <h1>Smart Exam AI 🎓</h1>
        <p>Intelligent Automatic Short Answer Grading System</p>
        <p>Evaluate student answers using artificial intelligence.</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Bienvenue sur Smart Exam AI")

    col1, col2, col3 = st.columns(3)

    col1.metric("AI Model", "Gemma 3:4b")
    col2.metric("Scoring Scale", "0 - 2")
    col3.metric("Engine", "Ollama")

    st.markdown("---")

    st.markdown("""
    ### Fonctionnalités

    - Évaluation automatique individuelle.
    - Correction automatique en masse par CSV.
    - Reprise des corrections interrompues.
    - Analyse sémantique avec Gemma.
    - Attribution d'une note entre 0 et 2.
    - Justification des notes.
    - Dashboard analytique.
    - Historique et exportation des résultats.
    """)


# ============================================================
# 8. DASHBOARD
# ============================================================

elif page == "Dashboard":

    st.title("📊 Dashboard analytique")

    history = load_history()

    df = history.dropna(subset=["score"]).copy()

    df["score"] = pd.to_numeric(
        df["score"],
        errors="coerce"
    )

    df = df[df["score"].isin([0, 1, 2])]

    if df.empty:

        st.info(
            "Aucune évaluation disponible. "
            "Commencez par corriger des réponses."
        )

    else:

        total = len(df)

        average = df["score"].mean()

        full_scores = int((df["score"] == 2).sum())

        partial_scores = int((df["score"] == 1).sum())

        zero_scores = int((df["score"] == 0).sum())

        success_rate = full_scores / total * 100

        st.write(
            "Vue globale des performances des étudiants."
        )

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total évaluations", total)

        col2.metric("Note moyenne", f"{average:.2f}/2")

        col3.metric("Réponses complètes", full_scores)

        col4.metric(
            "Taux de réponses complètes",
            f"{success_rate:.1f}%"
        )

        st.divider()

        st.subheader("Distribution des notes")

        distribution = (
            df["score"]
            .value_counts()
            .reindex([0, 1, 2], fill_value=0)
        )

        distribution_df = pd.DataFrame({
            "Note": ["0/2", "1/2", "2/2"],
            "Nombre de réponses": distribution.values
        })

        col1, col2 = st.columns([1.4, 1])

        with col1:

            st.bar_chart(
                distribution_df.set_index("Note")
            )

        with col2:

            st.markdown("### Détail des notes")

            st.write(f"🔴 Note 0 : {zero_scores}")

            st.write(f"🟡 Note 1 : {partial_scores}")

            st.write(f"🟢 Note 2 : {full_scores}")

            st.write(f"**Total : {total} évaluations**")

        st.divider()

        st.subheader("Répartition en pourcentage")

        percentages = pd.DataFrame({

            "Pourcentage": [
                zero_scores / total * 100,
                partial_scores / total * 100,
                full_scores / total * 100
            ]

        }, index=["Note 0", "Note 1", "Note 2"])

        st.bar_chart(percentages)

        st.divider()

        st.subheader("Analyse par question")

        question_stats = (
            df.groupby("question", dropna=False)
            .agg(
                Nombre_reponses=("score", "count"),
                Note_moyenne=("score", "mean"),
                Notes_2=("score", lambda x: (x == 2).sum())
            )
            .reset_index()
        )

        question_stats["Note_moyenne"] = (
            question_stats["Note_moyenne"].round(2)
        )

        st.dataframe(
            question_stats,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("Exporter les statistiques")

        stats_csv = question_stats.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "📥 Télécharger les statistiques CSV",
            data=stats_csv,
            file_name="smart_exam_statistics.csv",
            mime="text/csv"
        )


# ============================================================
# 9. INDIVIDUAL EVALUATION
# ============================================================

elif page == "Évaluation":

    st.title("📝 Évaluation automatique")

    st.write(
        "Saisissez la question, la réponse de référence "
        "et la réponse de l'étudiant."
    )

    with st.form("grading_form"):

        question = st.text_area(
            "Question",
            placeholder="Enter the exam question...",
            height=100
        )

        reference = st.text_area(
            "Réponse de référence",
            placeholder="Enter the expected answer...",
            height=150
        )

        student_answer = st.text_area(
            "Réponse de l'étudiant",
            placeholder="Enter the student's answer...",
            height=150
        )

        submitted = st.form_submit_button(
            "🚀 Évaluer la réponse",
            use_container_width=True
        )

    if submitted:

        if not question.strip():

            st.error("Veuillez saisir une question.")

        elif not reference.strip():

            st.error("Veuillez saisir la réponse de référence.")

        else:

            with st.spinner("Gemma analyse la réponse..."):

                try:

                    result = engine.grade(
                        question,
                        reference,
                        student_answer
                    )

                    save_result(
                        question,
                        reference,
                        student_answer,
                        result
                    )

                    st.session_state["last_result"] = result

                except Exception as e:

                    st.error(
                        f"Erreur pendant l'évaluation : {e}"
                    )

    if "last_result" in st.session_state:

        result = st.session_state["last_result"]

        st.divider()

        st.subheader("📊 Résultat de l'évaluation")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown(
                f"""
                <div class="score-box">
                    <div>Note attribuée</div>
                    <div class="score-number">
                        {result["score"]} / 2
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

        with col2:

            if result["score"] == 2:
                st.success("Réponse correcte et complète.")

            elif result["score"] == 1:
                st.warning("Réponse partiellement correcte.")

            else:
                st.error("Réponse incorrecte ou insuffisante.")

        st.markdown("### Justification")

        st.info(result["justification"])


# ============================================================
# 10. BATCH EVALUATION WITH AUTOMATIC RESUME
# ============================================================

elif page == "Correction en masse":

    st.title("📚 Correction automatique en masse")

    st.write(
        "Importez un CSV pour corriger plusieurs réponses. "
        "Les résultats sont sauvegardés automatiquement."
    )

    # --------------------------------------------------------
    # TEMPLATE
    # --------------------------------------------------------

    st.subheader("1. Télécharger un modèle CSV")

    template = pd.DataFrame({

        "student_id": ["S001", "S002", "S003"],

        "question": [
            "What is the main idea of an SVM?"
        ] * 3,

        "ref_answer": [
            "An SVM finds a hyperplane that maximizes the margin between classes."
        ] * 3,

        "student_answer": [
            "An SVM separates data using a hyperplane and maximizes the margin.",
            "An SVM separates data using a hyperplane.",
            "I don't know."
        ]

    })

    st.download_button(
        "📥 Télécharger le modèle CSV",
        data=template.to_csv(index=False).encode("utf-8-sig"),
        file_name="smart_exam_template.csv",
        mime="text/csv"
    )

    st.divider()

    # --------------------------------------------------------
    # UPLOAD
    # --------------------------------------------------------

    st.subheader("2. Importer les réponses")

    uploaded_file = st.file_uploader(
        "Choisir un fichier CSV",
        type=["csv"],
        key="batch_upload"
    )

    if uploaded_file is not None:

        try:

            file_bytes = uploaded_file.getvalue()

            # Identify the exact content of the uploaded file
            batch_id = hashlib.sha256(
                file_bytes
            ).hexdigest()[:16]

            batch_file = get_batch_file(batch_id)

            batch_df = pd.read_csv(
                io.BytesIO(file_bytes)
            )

            required_columns = [
                "student_id",
                "question",
                "ref_answer",
                "student_answer"
            ]

            missing_columns = [
                col for col in required_columns
                if col not in batch_df.columns
            ]

            if missing_columns:

                st.error(
                    "Colonnes manquantes : "
                    + ", ".join(missing_columns)
                )

            elif batch_df.empty:

                st.error("Le fichier CSV est vide.")

            else:

                st.success(
                    f"{len(batch_df)} réponses chargées."
                )

                st.dataframe(
                    batch_df,
                    use_container_width=True,
                    hide_index=True
                )

                # Load saved checkpoint
                saved_results = load_batch_results(batch_file)

                successful_ids = set(
                    saved_results.loc[
                        saved_results["status"] == "Success",
                        "row_id"
                    ].astype(int)
                )

                completed = len(successful_ids)

                remaining = len(batch_df) - completed

                st.info(
                    f"Déjà corrigées : {completed}/{len(batch_df)} "
                    f"| Restantes : {remaining}"
                )

                st.divider()

                # ------------------------------------------------
                # START / RESUME BUTTON
                # ------------------------------------------------

                if st.button(
                    "🚀 Démarrer / Reprendre la correction",
                    use_container_width=True,
                    type="primary"
                ):

                    results_by_id = {}

                    for _, saved_row in saved_results.iterrows():

                        results_by_id[
                            int(saved_row["row_id"])
                        ] = saved_row.to_dict()

                    progress = st.progress(0)

                    status = st.empty()

                    for index, row in batch_df.iterrows():

                        row_id = int(index)

                        existing = results_by_id.get(row_id)

                        # Do not grade a successfully processed row again
                        if (
                            existing is not None
                            and existing.get("status") == "Success"
                        ):

                            continue

                        student_id = (
                            ""
                            if pd.isna(row["student_id"])
                            else str(row["student_id"])
                        )

                        question = (
                            ""
                            if pd.isna(row["question"])
                            else str(row["question"])
                        )

                        reference = (
                            ""
                            if pd.isna(row["ref_answer"])
                            else str(row["ref_answer"])
                        )

                        answer = (
                            ""
                            if pd.isna(row["student_answer"])
                            else str(row["student_answer"])
                        )

                        status.write(
                            f"Correction de {student_id} "
                            f"({row_id + 1}/{len(batch_df)})..."
                        )

                        try:

                            result = engine.grade(
                                question,
                                reference,
                                answer
                            )

                            score = int(result["score"])

                            if score not in [0, 1, 2]:

                                raise ValueError(
                                    f"Score invalide : {score}"
                                )

                            results_by_id[row_id] = {

                                "row_id": row_id,

                                "student_id": student_id,

                                "question": question,

                                "reference": reference,

                                "student_answer": answer,

                                "score": score,

                                "justification": str(
                                    result["justification"]
                                ),

                                "status": "Success"

                            }

                        except Exception as e:

                            results_by_id[row_id] = {

                                "row_id": row_id,

                                "student_id": student_id,

                                "question": question,

                                "reference": reference,

                                "student_answer": answer,

                                "score": None,

                                "justification": str(e),

                                "status": "Error"

                            }

                        # Save immediately after every response
                        current_results = pd.DataFrame(
                            list(results_by_id.values())
                        )

                        save_batch_results(
                            current_results,
                            batch_file
                        )

                        successful_count = sum(
                            r.get("status") == "Success"
                            for r in results_by_id.values()
                        )

                        progress.progress(
                            min(
                                successful_count / len(batch_df),
                                1.0
                            )
                        )

                    # ------------------------------------------------
                    # FINALIZE
                    # ------------------------------------------------

                    final_results = pd.DataFrame(
                        list(results_by_id.values())
                    ).sort_values("row_id")

                    save_batch_results(
                        final_results,
                        batch_file
                    )

                    successful = final_results[
                        final_results["status"] == "Success"
                    ]

                    failed = final_results[
                        final_results["status"] != "Success"
                    ]

                    # Add only missing successful rows to history
                    synchronize_batch_history(
                        final_results,
                        batch_id
                    )

                    if failed.empty:

                        status.success(
                            "Toutes les réponses ont été corrigées !"
                        )

                    else:

                        status.warning(
                            f"{len(failed)} réponse(s) en erreur. "
                            "Relance le bouton pour réessayer."
                        )

                    st.rerun()

                # ------------------------------------------------
                # DISPLAY CHECKPOINT RESULTS
                # ------------------------------------------------

                if not saved_results.empty:

                    results = load_batch_results(batch_file)

                    st.divider()

                    st.subheader("📊 Résultats de la correction")

                    successful = results[
                        results["status"] == "Success"
                    ]

                    failed_count = (
                        len(batch_df) - len(successful)
                    )

                    col1, col2, col3 = st.columns(3)

                    col1.metric(
                        "Total réponses",
                        len(batch_df)
                    )

                    col2.metric(
                        "Corrigées",
                        len(successful)
                    )

                    col3.metric(
                        "Restantes / erreurs",
                        failed_count
                    )

                    if not successful.empty:

                        average = pd.to_numeric(
                            successful["score"],
                            errors="coerce"
                        ).mean()

                        st.metric(
                            "Note moyenne",
                            f"{average:.2f}/2"
                        )

                    st.dataframe(
                        results.drop(
                            columns=["row_id"],
                            errors="ignore"
                        ),
                        use_container_width=True,
                        hide_index=True
                    )

                    csv_data = results.to_csv(
                        index=False
                    ).encode("utf-8-sig")

                    st.download_button(
                        "📥 Télécharger les corrections CSV",
                        data=csv_data,
                        file_name="smart_exam_batch_results.csv",
                        mime="text/csv"
                    )

        except Exception as e:

            st.error(
                f"Erreur pendant le traitement du fichier : {e}"
            )


# ============================================================
# 11. HISTORY
# ============================================================

elif page == "Historique":

    st.title("📚 Historique des évaluations")

    history = load_history()

    valid_history = history.dropna(
        subset=["score"]
    ).copy()

    if valid_history.empty:

        st.info("Aucune évaluation enregistrée.")

    else:

        valid_history["score"] = pd.to_numeric(
            valid_history["score"],
            errors="coerce"
        )

        valid_history = valid_history.dropna(
            subset=["score"]
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total évaluations",
            len(valid_history)
        )

        col2.metric(
            "Note moyenne",
            f"{valid_history['score'].mean():.2f}/2"
        )

        col3.metric(
            "Réponses notées 2",
            int((valid_history["score"] == 2).sum())
        )

        st.divider()

        display_columns = [
            "date",
            "question",
            "reference",
            "student_answer",
            "score",
            "justification"
        ]

        st.dataframe(
            valid_history[display_columns],
            use_container_width=True,
            hide_index=True
        )

        csv_data = valid_history[display_columns].to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "📥 Télécharger les résultats CSV",
            data=csv_data,
            file_name="smart_exam_results.csv",
            mime="text/csv"
        )
