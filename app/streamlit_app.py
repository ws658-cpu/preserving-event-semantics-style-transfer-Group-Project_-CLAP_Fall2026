"""Web front end for the style transfer tool (Gemini only).

A separate front end for the same tool as ``style-transfer rewrite``: same
frozen prompts, same strategies, same retry and fallback rules, same Gemini
settings. It never writes to the experiment's runs.

Run it locally with::

    pip install -e ".[app]"
    streamlit run app/streamlit_app.py
"""

import streamlit as st

from style_transfer import backends
from style_transfer.tool import DEFAULT_STRATEGY, StyleTransferTool

STRATEGY_LABELS = {
    "C": "C: event record first (recommended)",
    "B": "B: fact list first",
    "A": "A: direct rewrite",
}
EXAMPLES = {
    "Choose an example...": "",
    "Negation and a deadline": "Omar mustn't send Nina the report before Friday.",
    "Casual, with a condition": "u guys cant skip the safety training unless ur manager says ok",
    "Legal wording": (
        "The lessee shall not sublet the premises without the prior written consent of the lessor."
    ),
}


@st.cache_resource(show_spinner=False)
def get_tool(api_key: str | None) -> StyleTransferTool:
    """Create the tool once per API key and reuse it for every request.

    Args:
        api_key: A key typed into the sidebar, or ``None`` to use the saved key
            (``GEMINI_API_KEY`` or ``~/.config/style_transfer/gemini_api_key``).

    Returns:
        The tool, connected to Gemini with the experiment's settings.
    """
    if api_key:
        from google import genai

        backend = backends.GeminiAPIBackend(client=genai.Client(api_key=api_key))
    else:
        backend = backends.GeminiAPIBackend()
    return StyleTransferTool(backend, DEFAULT_STRATEGY)


def use_example() -> None:
    """Copy the chosen example into the passage box."""
    passage = EXAMPLES[st.session_state.example]
    if passage:
        st.session_state.passage = passage


def show_result(result) -> None:
    """Show a rewrite result: the rewrite, notes for the user, and the details.

    Args:
        result: The ``RewriteResult`` from the tool.
    """
    if result.ok:
        st.subheader("Rewrite")
        st.success(result.rewrite)
    else:
        st.error(f"No rewrite was produced: {result.failure}")
    for note in result.notes:
        st.info(note)
    with st.expander("How it was made"):
        st.markdown(f"**Strategy:** {STRATEGY_LABELS[result.strategy]}")
        if result.fallback_used:
            st.markdown("The event record was unusable, so the passage was rewritten directly (strategy A).")
        if result.plan:
            st.markdown("**The model's plan**")
            st.code(result.plan, language="json" if result.strategy == "C" else None, wrap_lines=True)
        if result.steps:
            st.markdown("**Model calls**")
            st.dataframe(result.steps, hide_index=True)


st.set_page_config(page_title="Meaning-preserving style transfer", page_icon="✍️")
st.title("Meaning-preserving style transfer")
st.write(
    "Rewrite a short English passage in plain or professional English while keeping every stated "
    "event, participant, negation, modality, time, and quantity."
)

with st.sidebar:
    st.header("Settings")
    has_saved_key = backends.read_gemini_key() is not None
    typed_key = st.text_input(
        "Gemini API key",
        type="password",
        help="Used only while this page is open; never saved. Leave empty to use your saved key.",
    )
    if not typed_key and not has_saved_key:
        st.warning(
            "No Gemini API key found. Paste one here, or save it as described in docs/RUNNING_MODELS.md."
        )
    strategy = st.radio("Strategy", list(STRATEGY_LABELS), format_func=STRATEGY_LABELS.get, key="strategy")
    st.caption("Model: Gemini (gemini-4-hydrogen), frozen prompts v2. Designed for one or two sentences.")

st.selectbox("Examples", list(EXAMPLES), key="example", on_change=use_example)
text = st.text_area("Passage", key="passage", height=100, placeholder="Type one or two sentences...")
style = st.radio("Target style", ["plain", "professional"], horizontal=True, key="style")

if st.button("Rewrite", type="primary", disabled=not text.strip()):
    try:
        tool = get_tool(typed_key or None)
        with st.spinner("Rewriting..."):
            result = tool.rewrite(text, style, strategy)
    except (RuntimeError, ValueError) as exc:
        st.error(str(exc))
    else:
        show_result(result)
