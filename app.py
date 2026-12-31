import html

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

load_dotenv()

# Keeps requests within the model's token limits. Raise it if your Groq plan allows.
MAX_CHARS = 20_000

st.set_page_config(page_title="WebPage Q&A", page_icon="🌐", layout="centered")

# ---------- Styling (works in both light and dark themes) ----------
st.markdown(
    """
    <style>
    .stApp {
        background-image:
            radial-gradient(circle at 15% 0%, rgba(124, 58, 237, .18), transparent 40%),
            radial-gradient(circle at 90% 10%, rgba(6, 182, 212, .16), transparent 40%);
    }
    .hero { text-align: center; padding: 1rem 0 1.5rem; }
    .hero h1 {
        font-size: 3rem; font-weight: 800; letter-spacing: -.03em; margin: 0;
        background: linear-gradient(90deg, #7c3aed, #2563eb, #06b6d4);
        -webkit-background-clip: text; background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    .hero p { opacity: .7; font-size: 1.05rem; }
    .card {
        border: 1px solid rgba(128, 128, 128, .25);
        background: rgba(128, 128, 128, .08);
        border-radius: 16px; padding: 1.1rem 1.25rem; margin-bottom: 1rem;
        overflow-wrap: anywhere;
    }
    .card small { opacity: .65; }
    .stButton > button {
        border: none; border-radius: 12px; color: white; font-weight: 600;
        background: linear-gradient(90deg, #7c3aed, #2563eb);
        transition: transform .15s, box-shadow .15s;
    }
    .stButton > button:hover {
        color: white; transform: translateY(-2px);
        box-shadow: 0 8px 20px rgba(99, 102, 241, .35);
    }
    [data-testid="stChatMessage"] {
        border: 1px solid rgba(128, 128, 128, .2);
        border-radius: 16px; padding: 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------- LLM chain ----------

@st.cache_resource
def get_chain():
    model = ChatGroq(
        model="openai/gpt-oss-20b",
        api_key=st.secrets["GROQ_API_KEY"]
    )

    prompt = PromptTemplate(
        template="""
        Answer the following question based only on the given context.

        Context:
        {text}

        Question:
        {question}

        If the answer is not available in the context,
        say that you don't know.
        """,
        input_variables=["text", "question"],
    )

    return prompt | model | StrOutputParser()



st.session_state.setdefault("messages", [])

# ---------- Sidebar ----------
with st.sidebar:
    st.header("🔗 Source")
    url = st.text_input("Website URL", placeholder="https://example.com")

    if st.button("⚡ Load Website", use_container_width=True):
        url = url.strip()
        if not url:
            st.warning("Please enter a URL.")
        else:
            if not url.startswith(("http://", "https://")):
                url = "https://" + url
            try:
                with st.spinner("Reading the page..."):
                    docs = WebBaseLoader(url).load()
                    text = "\n".join(doc.page_content for doc in docs).strip()

                if not text:
                    st.error("No readable text found on this page.")
                else:
                    st.session_state.text = text
                    st.session_state.url = url
                    st.session_state.title = docs[0].metadata.get("title") or url
                    st.session_state.messages = []  # new page, new chat
                    st.toast("Website loaded!", icon="✅")
            except Exception as e:
                st.error(f"Error loading website: {e}")

    if st.session_state.messages:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# ---------- Main area ----------
st.markdown(
    '<div class="hero"><h1>WebPage Q&A</h1>'
    "<p>Turn any web page into a conversation</p></div>",
    unsafe_allow_html=True,
)

if "text" not in st.session_state:
    steps = [
        ("1️⃣ Paste", "Add a URL in the sidebar"),
        ("2️⃣ Load", "The page text is extracted"),
        ("3️⃣ Ask", "Get answers from that page"),
    ]
    for col, (head, body) in zip(st.columns(3), steps):
        col.markdown(
            f'<div class="card"><b>{head}</b><br><small>{body}</small></div>',
            unsafe_allow_html=True,
        )
    st.stop()

length = len(st.session_state.text)
st.markdown(
    f'<div class="card">📄 <b>{html.escape(st.session_state.title)}</b><br>'
    f"<small>{html.escape(st.session_state.url)} • {length:,} characters</small></div>",
    unsafe_allow_html=True,
)
if length > MAX_CHARS:
    st.info(f"Long page: answers use only the first {MAX_CHARS:,} characters.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("Ask anything about this page..."):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            response = st.write_stream(
                get_chain().stream(
                    {"text": st.session_state.text[:MAX_CHARS], "question": question}
                )
            )
            st.session_state.messages.append({"role": "assistant", "content": response})
        except Exception as e:
            st.error(f"Error generating answer: {e}")