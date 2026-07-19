# ruff: noqa: E501
"""Presentation helpers for the four-view Emotion Lab Streamlit application."""

from __future__ import annotations

import html
from pathlib import Path

import pandas as pd
import streamlit as st

from .app_support import (
    MODEL_BY_KEY,
    MODEL_LABEL_TO_KEY,
    MODEL_SPECS,
    ModelKey,
    dataset_report,
    is_artifact_available,
    labels_sentence,
    metrics_rows,
    model_details,
    predict,
    project_root,
    split_summary,
)
from .inference import Prediction
from .labels import EMOTION_LABELS

DEFAULT_EXAMPLE = (
    "I can't believe how supportive my teammates were during such a challenging project. "
    "It really means a lot to me."
)
EXAMPLES = (
    "I feel genuinely proud of the progress I made today!",
    "The sudden noise made me jump out of my chair.",
    "I am frustrated that the deadline moved again.",
)
EXAMPLE_INPUTS = {
    "Joy": EXAMPLES[0],
    "Surprise": EXAMPLES[1],
    "Anger": EXAMPLES[2],
}


def initialise_state() -> None:
    """Set stable, per-user defaults once at application start."""

    st.session_state.setdefault("selected_model", "bilstm_attention")
    st.session_state.setdefault("prediction_input", DEFAULT_EXAMPLE)
    st.session_state.setdefault("last_prediction", None)
    st.session_state.setdefault("last_prediction_model", None)
    st.session_state.setdefault("last_prediction_text", None)
    st.session_state.setdefault("applied_example", None)


def inject_reference_styles() -> None:
    """Apply the explicitly approved visual reference as a small scoped design layer."""

    st.html(
        """
        <style>
          :root {
            --ink: #0b173f;
            --muted: #56618c;
            --line: #d5dcef;
            --rail: #edf0ff;
            --soft: #f8f9ff;
            --primary: #3429da;
            --primary-2: #5162f2;
            --joy: #e55178;
          }
          [data-testid="stHeader"] { display: none; }
          [data-testid="stAppViewContainer"], .stApp { background: #ffffff; color: var(--ink); }
          .stApp, [data-testid="stAppViewContainer"] { font-family: Inter, "Segoe UI", sans-serif; }
          [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #fcfcff 0%, #f8f9ff 100%);
            border-right: 1px solid #bec9e5;
          }
          [data-testid="stSidebar"] > div:first-child { width: 15.2rem; }
          [data-testid="stSidebar"] [data-testid="stSidebarContent"] {
            padding: 1.65rem .72rem 1.5rem;
            position: relative;
          }
          [data-testid="stSidebarHeader"] { display: none; }
          /* The product name occupies the sidebar's first visual row. Reserve that
             row for the navigation, rather than letting the fixed brand cover it. */
          [data-testid="stSidebarNav"] { margin-top: 4.65rem; }
          [data-testid="stSidebarNav"] ul { gap: .54rem; }
          [data-testid="stSidebarNav"] li a {
            border-radius: .7rem; color: var(--ink); font-weight: 600; min-height: 3.55rem;
            padding: .75rem .85rem; letter-spacing: -.01em;
          }
          [data-testid="stSidebarNav"] li a:hover { background: #f0f2ff; color: var(--primary); }
          [data-testid="stSidebarNav"] li a[aria-current="page"] {
            background: #eef0ff; color: var(--primary); box-shadow: inset 3px 0 0 var(--primary);
          }
          [data-testid="stSidebarNav"] li a span { font-size: .98rem; }
          [data-testid="stMain"] .block-container {
            max-width: none; padding: 3.1rem 2.55rem 2rem; min-height: 100vh;
          }
          .emotion-lab-brand {
            color: var(--ink); font: 700 1.72rem/1 Georgia, "Times New Roman", serif;
            letter-spacing: -.055em; left: 1.72rem; position: fixed; top: 2rem;
          }
          .view-title { color: var(--ink); font-size: 1.9rem; font-weight: 740; letter-spacing: -.055em; line-height: 1.15; margin: 0 0 2rem; }
          .field-label, .section-label { color: var(--muted); font-size: .83rem; font-weight: 600; letter-spacing: -.01em; margin-bottom: .45rem; }
          .section-label { margin-top: 1.45rem; }
          .st-key-prediction_input textarea {
            background: transparent; border: 0; border-radius: 0; box-shadow: none; color: var(--ink);
            font: 400 1.58rem/1.32 Georgia, "Times New Roman", serif; letter-spacing: -.018em;
            padding: .2rem 0 .7rem; resize: vertical;
          }
          .st-key-prediction_input textarea:focus { box-shadow: none; outline: 2px solid #8b9cff; outline-offset: 4px; }
          .st-key-prediction_input [data-testid="stWidgetLabel"] p { color: var(--muted); font-weight: 600; font-size: .83rem; }
          .st-key-model_choice { margin-top: 1.2rem; }
          .st-key-model_choice [data-testid="stWidgetLabel"] p { color: var(--muted); font-weight: 600; font-size: .83rem; }
          .st-key-model_choice [role="radiogroup"] { gap: 0; width: 100%; }
          .st-key-model_choice button {
            min-height: 3rem; border-color: #7c89a8; border-radius: 0; color: var(--ink); font-size: .86rem;
          }
          .st-key-model_choice button:first-child { border-radius: .55rem 0 0 .55rem; }
          .st-key-model_choice button:last-child { border-radius: 0 .55rem .55rem 0; }
          .st-key-model_choice button[aria-pressed="true"] { background: var(--primary); border-color: var(--primary); color: #fff; }
          .st-key-run_prediction button { border-radius: .48rem; font-weight: 650; margin-top: .75rem; }
          .st-key-example_choice { margin: -.7rem 0 1.1rem; }
          .st-key-example_choice [role="group"] { gap: .45rem; }
          .st-key-example_choice button { border-color: var(--line); border-radius: 999px; color: #40507e; font-size: .75rem; min-height: 2.1rem; }
          .example-row { display: flex; flex-wrap: wrap; gap: .5rem; margin: .65rem 0 1.4rem; }
          .example-chip { border: 1px solid var(--line); border-radius: 999px; color: #40507e; font-size: .75rem; padding: .35rem .62rem; }
          .result-rule { border-top: 1px solid var(--line); margin: 1.45rem 0 1.4rem; }
          .result-header { align-items: center; display: flex; gap: .75rem; margin: .7rem 0 1rem; }
          .emotion-glyph { align-items: center; border: 2px solid var(--joy); border-radius: 50%; color: var(--joy); display: inline-flex; font-size: 1.5rem; height: 2.68rem; justify-content: center; width: 2.68rem; }
          .result-title { color: var(--ink); font-size: 1.3rem; font-weight: 750; letter-spacing: -.03em; }
          .result-title .emotion-name { color: var(--joy); }
          .confidence-value { color: var(--ink); font-size: 1.1rem; font-weight: 720; margin-left: auto; white-space: nowrap; }
          .confidence-label { color: #344675; font-size: .86rem; font-weight: 500; margin-right: .35rem; }
          .probability-row { align-items: center; display: grid; gap: .75rem; grid-template-columns: 5.15rem 1fr 3.3rem; margin: .58rem 0; }
          .probability-label { color: var(--ink); font-size: .92rem; font-weight: 640; }
          .probability-rail { background: #edf0fa; border-radius: 999px; height: .5rem; overflow: hidden; }
          .probability-fill { background: var(--primary-2); border-radius: inherit; height: 100%; min-width: 3px; }
          .probability-fill.top { background: var(--joy); }
          .probability-value { color: var(--ink); font-variant-numeric: tabular-nums; font-size: .92rem; text-align: right; }
          .probability-note { color: var(--muted); font-size: .78rem; margin-top: 1.2rem; }
          .attention-grid { display: flex; flex-wrap: wrap; gap: 2px; margin: .7rem 0 1.15rem; }
          .attention-token { border: 1px solid #edf0fa; color: var(--ink); font-size: .81rem; padding: .58rem .84rem; }
          .empty-result { background: #fbfcff; border: 1px dashed #c8d1e6; color: #47557d; margin-top: 1.25rem; padding: 1.1rem 1.15rem; }
          .inspector { border-left: 1px solid var(--line); min-height: calc(100vh - 5.15rem); padding-left: 2rem; }
          .inspector-title { color: var(--ink); font-size: 1rem; font-weight: 750; margin: .4rem 0 1rem; }
          .metadata-row { border-bottom: 1px solid #e2e6f0; display: grid; gap: 1rem; grid-template-columns: minmax(7.3rem, 1fr) minmax(6.5rem, 1.15fr); padding: .6rem 0; }
          .metadata-row span { color: #5d6b97; font-size: .82rem; }
          .metadata-row strong { color: var(--ink); font-size: .82rem; font-weight: 590; overflow-wrap: anywhere; }
          .responsible-use { border-top: 1px solid var(--line); margin-top: 1.8rem; padding-top: 1.4rem; }
          .responsible-title { align-items: center; color: var(--ink); display: flex; font-size: .94rem; font-weight: 700; gap: .55rem; }
          .responsible-copy, .responsible-use li { color: #26375f; font-size: .79rem; line-height: 1.45; }
          .responsible-use ul { margin: .6rem 0 .7rem; padding-left: 1.15rem; }
          .responsible-link { color: var(--primary); font-size: .79rem; font-weight: 650; text-decoration: none; }
          .model-status { color: var(--muted); font-size: .82rem; margin: .65rem 0 0; }
          [data-testid="stAlert"] { border-radius: .42rem; }
          [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: .45rem; }
          @media (max-width: 980px) {
            [data-testid="stMain"] .block-container { padding: 1.75rem 1.1rem; }
            .inspector { border-left: 0; border-top: 1px solid var(--line); margin-top: 2rem; min-height: auto; padding: 1.4rem 0 0; }
          }
        </style>
        """
    )


def _html_block(markup: str) -> None:
    """Render authored, non-user HTML through Streamlit's safe HTML element."""

    st.html(markup)


def _format_number(value: object, digits: int = 3) -> str:
    if isinstance(value, (int, float)):
        return f"{float(value):.{digits}f}"
    return "Not recorded"


def _metadata_rows(model_key: ModelKey, root: Path) -> str:
    details = model_details(model_key, root)
    report = dataset_report(str(root))
    spec = MODEL_BY_KEY[model_key]
    metrics = details["metrics"] if isinstance(details["metrics"], dict) else {}
    if model_key == "distilbert":
        accuracy = metrics.get("test_accuracy")
        macro_f1 = metrics.get("test_macro_f1")
    else:
        accuracy = metrics.get("accuracy")
        macro_f1 = metrics.get("macro_f1")
    embedding = metrics.get("embedding", {}) if isinstance(metrics.get("embedding"), dict) else {}
    embedding_name = str(embedding.get("source", details["embedding"]))
    values = (
        ("Model name", spec.label),
        ("Status", "Ready" if details["available"] else "Awaiting training"),
        ("Architecture", str(details["architecture"])),
        ("Embedding", embedding_name),
        ("Trained on", "GoEmotions, 6 classes"),
        ("Train / Val / Test", split_summary(report)),
        ("Macro F1 (test)", _format_number(macro_f1)),
        ("Accuracy (test)", _format_number(accuracy)),
        ("Date trained", str(details["trained_at"] or "Not trained")),
        ("Framework", "PyTorch + Transformers"),
        ("Max sequence length", str(details["max_length"] or "Not recorded")),
    )
    rows = "".join(
        '<div class="metadata-row"><span>'
        + html.escape(label)
        + "</span><strong>"
        + html.escape(value)
        + "</strong></div>"
        for label, value in values
    )
    return '<div class="inspector"><div class="inspector-title">Model metadata</div>' + rows


def render_metadata_inspector(model_key: ModelKey, root: Path | None = None) -> None:
    """Render the fixed right-side evidence and responsible-use inspector."""

    resolved_root = root or project_root()
    markup = (
        _metadata_rows(model_key, resolved_root)
        + """
      <section class="responsible-use">
        <div class="responsible-title"><span aria-hidden="true">◇</span>Responsible use</div>
        <p class="responsible-copy">Emotion predictions support research and education; they are not a substitute for human judgment.</p>
        <ul>
          <li>Do not use this model for high-stakes decisions about individuals.</li>
          <li>Account for bias, cultural context, and representational gaps.</li>
          <li>Review every result in the context of its source text.</li>
        </ul>
        <a class="responsible-link" href="#about">Read the limitations →</a>
      </section>
    </div>"""
    )
    _html_block(markup)


def _render_attention(attention: list[tuple[str, float]]) -> None:
    if not attention:
        st.caption("No non-padding attention weights were available for this sentence.")
        return
    maximum = max(weight for _, weight in attention) or 1.0
    pieces: list[str] = []
    for token, weight in attention:
        intensity = 0.08 + 0.55 * (weight / maximum)
        background = f"rgba(73, 89, 229, {intensity:.3f})"
        pieces.append(
            '<span class="attention-token" style="background:'
            + background
            + '" title="Attention '
            + f"{weight:.3f}"
            + '">'
            + html.escape(token)
            + "</span>"
        )
    _html_block(
        '<div class="section-label">Attention (token importance)</div>'
        + '<div class="attention-grid">'
        + "".join(pieces)
        + "</div>"
    )


def _render_probabilities(prediction: Prediction) -> None:
    ranked = sorted(prediction.probabilities.items(), key=lambda pair: pair[1], reverse=True)
    rows: list[str] = []
    for label, probability in ranked:
        top_class = " top" if label == prediction.emotion else ""
        percentage = probability * 100
        rows.append(
            '<div class="probability-row"><span class="probability-label">'
            + html.escape(label.title())
            + '</span><div class="probability-rail"><div class="probability-fill'
            + top_class
            + '" style="width:'
            + f"{percentage:.2f}%"
            + '"></div></div><span class="probability-value">'
            + f"{probability:.3f}"
            + "</span></div>"
        )
    _html_block(
        "".join(rows) + '<div class="probability-note">Probabilities sum to 1.000 (rounded).</div>'
    )


def _render_prediction_result(prediction: Prediction, selected_model: ModelKey) -> None:
    spec = MODEL_BY_KEY[selected_model]
    _html_block('<div class="result-rule"></div>')
    _html_block(
        '<div class="section-label">Result ('
        + html.escape(spec.label)
        + ")</div>"
        + '<div class="result-header"><span class="emotion-glyph" aria-hidden="true">◡</span>'
        + '<div class="result-title">Predicted emotion: <span class="emotion-name">'
        + html.escape(prediction.emotion.title())
        + "</span></div>"
        + '<div class="confidence-value"><span class="confidence-label">Confidence:</span>'
        + f"{prediction.confidence:.3f}</div></div>"
    )
    _render_probabilities(prediction)
    if prediction.input_was_truncated:
        st.warning(
            "The input exceeded the supported character limit, so only its first 2,000 characters were used.",
            icon=":material/content_cut:",
        )
    if prediction.sequence_was_truncated:
        st.warning(
            "The model’s maximum token length was reached; the remaining tokens were not evaluated.",
            icon=":material/content_cut:",
        )
    if spec.has_attention and prediction.attention:
        _render_attention(prediction.attention)


def _apply_example(example: str) -> None:
    """Replace the input before Streamlit constructs the text-area widget."""

    st.session_state.prediction_input = example
    st.session_state.last_prediction = None
    st.session_state.last_prediction_model = None


def render_prediction_page() -> None:
    """Render free-text inference, attention, confidence rails, and metadata."""

    root = project_root()
    current_key = st.session_state.selected_model
    main, inspector = st.columns([7.8, 3.2], gap="large", vertical_alignment="top")
    with main:
        _html_block('<h1 class="view-title">Inspect result</h1>')
        with st.form("prediction_form", border=False):
            sentence = st.text_area(
                "Input sentence",
                key="prediction_input",
                height=104,
                placeholder="Enter a sentence to inspect its dominant emotion.",
            )
            with st.container(horizontal=True, vertical_alignment="bottom"):
                selected_label = st.segmented_control(
                    "Model",
                    options=[spec.label for spec in MODEL_SPECS],
                    default=MODEL_BY_KEY[current_key].label,
                    key="model_choice",
                )
                submitted = st.form_submit_button(
                    "Inspect sentence",
                    icon=":material/analytics:",
                    type="primary",
                    key="run_prediction",
                )
            selected_key = MODEL_LABEL_TO_KEY[selected_label or MODEL_BY_KEY[current_key].label]
        stored_prediction = st.session_state.last_prediction
        if not isinstance(stored_prediction, Prediction):
            with st.popover("Examples", icon=":material/lightbulb:", key="example_popover"):
                st.caption("Load a starting sentence without running inference.")
                for label, example in EXAMPLE_INPUTS.items():
                    st.button(
                        label,
                        key=f"example_{label.lower()}",
                        on_click=_apply_example,
                        args=(example,),
                    )
        if not is_artifact_available(selected_key, root):
            st.info(
                f"{MODEL_BY_KEY[selected_key].label} is selected, but its trained artifact is not available yet. "
                "Run the matching training command in README.md to enable inspection.",
                icon=":material/model_training:",
            )
        if submitted:
            st.session_state.selected_model = selected_key
            st.session_state.last_prediction = None
            st.session_state.last_prediction_model = None
            st.session_state.last_prediction_text = sentence
            try:
                with st.spinner("Running the selected model on this sentence..."):
                    result = predict(selected_key, sentence, root)
                st.session_state.last_prediction = result
                st.session_state.last_prediction_model = selected_key
                st.toast("Inspection complete.", icon=":material/check_circle:")
            except ValueError as error:
                st.error(str(error), icon=":material/error:")
            except (FileNotFoundError, OSError, RuntimeError) as error:
                st.error(
                    "The selected model could not be loaded. Confirm that its artifact is complete and try again. "
                    f"Details: {error}",
                    icon=":material/error:",
                )

        stored_prediction = st.session_state.last_prediction
        stored_model = st.session_state.last_prediction_model
        if isinstance(stored_prediction, Prediction) and stored_model == selected_key:
            _render_prediction_result(stored_prediction, selected_key)
        else:
            _html_block(
                '<div class="empty-result"><strong>Ready to inspect.</strong> Enter a sentence, choose a '
                "trained model, then select <em>Inspect sentence</em> to view its probability distribution."
                "</div>"
            )
    with inspector:
        render_metadata_inspector(selected_key, root)


def render_explanation_page() -> None:
    """Render token-level attention only for a real BiLSTM-attention prediction."""

    root = project_root()
    main, inspector = st.columns([7.8, 3.2], gap="large", vertical_alignment="top")
    with main:
        _html_block('<h1 class="view-title">Inspect attention</h1>')
        prediction = st.session_state.last_prediction
        model_key = st.session_state.last_prediction_model
        if (
            isinstance(prediction, Prediction)
            and model_key == "bilstm_attention"
            and prediction.attention
        ):
            _html_block(
                '<div class="field-label">Last inspected sentence</div><div style="font:400 1.38rem/1.35 Georgia, serif; color:#0b173f; margin-bottom:1.35rem;">'
                + html.escape(st.session_state.last_prediction_text or "")
                + "</div>"
            )
            _render_attention(prediction.attention)
            st.caption(
                "Darker tokens received relatively more weight from this model’s attention layer. "
                "Attention is a model-inspection signal, not a guaranteed causal explanation."
            )
        else:
            _html_block(
                '<div class="empty-result"><strong>No attention map yet.</strong> Run the BiLSTM + Attention '
                "model from Prediction to inspect its token-level attention weights.</div>"
            )
        _html_block(
            '<div class="result-rule"></div><div class="section-label">How to read this view</div>'
        )
        st.write(
            "The map is aligned to the model’s processed token sequence. Tokens absent from the map were "
            "padding or were beyond the model’s maximum sequence length."
        )
    with inspector:
        render_metadata_inspector("bilstm_attention", root)


def _history_frame(details: dict[str, object]) -> pd.DataFrame:
    history = details.get("history", [])
    if not isinstance(history, list):
        return pd.DataFrame()
    return pd.DataFrame(row for row in history if isinstance(row, dict))


def render_comparison_page() -> None:
    """Render consistent saved metrics, histories, and confusion matrices for all models."""

    root = project_root()
    main, inspector = st.columns([7.8, 3.2], gap="large", vertical_alignment="top")
    with main:
        _html_block('<h1 class="view-title">Compare models</h1>')
        st.caption(
            "Macro F1 is the primary selection metric; all numbers are loaded from saved test artifacts."
        )
        table = metrics_rows(root)
        st.dataframe(
            table,
            hide_index=True,
            width="stretch",
            column_config={
                "Accuracy": st.column_config.NumberColumn(format="%.3f"),
                "Macro F1": st.column_config.NumberColumn(format="%.3f"),
                "Latency (ms/example)": st.column_config.NumberColumn(format="%.3f"),
                "Size (MiB)": st.column_config.NumberColumn(format="%.3f"),
            },
        )
        selected_label = st.selectbox(
            "Inspect a model’s evidence",
            options=[spec.label for spec in MODEL_SPECS],
            index=2,
            key="comparison_model",
        )
        selected_key = MODEL_LABEL_TO_KEY[selected_label]
        details = model_details(selected_key, root)
        if not details["available"]:
            st.info(
                "This model has not produced an artifact yet, so there are no metrics or confusion matrix to show.",
                icon=":material/model_training:",
            )
        else:
            history = _history_frame(details)
            if not history.empty and {"epoch", "train_macro_f1", "validation_macro_f1"}.issubset(
                history
            ):
                chart = history.set_index("epoch")[["train_macro_f1", "validation_macro_f1"]]
                st.line_chart(chart, height=260)
            else:
                st.caption("No per-epoch training history was saved for this model.")
            matrix_path = Path(details["artifact_directory"]) / "confusion_matrix.png"
            if matrix_path.is_file():
                st.image(
                    matrix_path, caption=f"{selected_label} test confusion matrix", width="stretch"
                )
            else:
                st.caption("No saved confusion matrix is available for this model.")
    with inspector:
        render_metadata_inspector(selected_key, root)


def render_about_page() -> None:
    """Explain data scope, mapping policy, limitations, and repeatable local use."""

    root = project_root()
    report = dataset_report(str(root))
    main, inspector = st.columns([7.8, 3.2], gap="large", vertical_alignment="top")
    with main:
        _html_block('<h1 class="view-title">About Emotion Lab</h1>')
        st.write(
            "Emotion Lab is a desktop-first comparison workspace for students and researchers studying "
            "six-way emotion classification. It keeps training artifacts, datasets, caches, and generated "
            "outputs in this D: workspace."
        )
        _html_block(
            '<div class="result-rule"></div><div class="section-label">Dataset and label policy</div>'
        )
        st.write(
            "The pipeline uses the Google Research GoEmotions simplified dataset and retains only examples "
            "with exactly one supported raw label. This avoids converting mixed-emotion examples into an "
            "artificial single label."
        )
        col_a, col_b, col_c = st.columns(3)
        retained = report.get("retained_examples", "Not prepared")
        split_sizes = report.get("split_sizes", {})
        with col_a:
            st.metric(
                "Retained examples", f"{retained:,}" if isinstance(retained, int) else retained
            )
        with col_b:
            st.metric("Supported labels", len(EMOTION_LABELS))
        with col_c:
            st.metric(
                "Test examples",
                split_sizes.get("test", "Not prepared")
                if isinstance(split_sizes, dict)
                else "Not prepared",
            )
        st.markdown("**Supported emotions:** " + labels_sentence())
        with st.container(border=True):
            st.markdown("**Policy:** single supported label only")
            st.write("**Included:** " + labels_sentence())
            st.write(
                "**Excluded:** Examples with no supported label, multiple labels, or any additional raw label."
            )
            st.caption(
                "Rationale: keeping only unambiguous labels makes the six-class softmax target "
                "reproducible and easier to interpret."
            )
        _html_block('<div class="section-label">Limitations</div>')
        st.markdown(
            "- A sentence can express more than one emotion even when the classifier returns one dominant class.\n"
            "- Sarcasm, slang, cultural context, and short ambiguous text can lower reliability.\n"
            "- These outputs are not mental-health diagnoses and must not be used for employee monitoring or high-stakes decisions."
        )
    with inspector:
        render_metadata_inspector(st.session_state.selected_model, root)
