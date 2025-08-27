import faiss
import pickle
import streamlit as st
from sentence_transformers import SentenceTransformer
from together import Together
import os

# -------------------
# Load prebuilt index
# -------------------
@st.cache_resource
def load_index():
    index = faiss.read_index("health_index.faiss")
    with open("health_metadata.pkl", "rb") as f:
        metadata = pickle.load(f)
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    return index, metadata, embed_model

index, metadata, embed_model = load_index()

# -------------------
# Initialize chat history
# -------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [
        {"role": "system", "content": "You are a helpful public health awareness chatbot."}
    ]

# -------------------
# Query function
# -------------------
def retrieve_answer(query, k=3):
    query_emb = embed_model.encode([query], convert_to_numpy=True)
    D, I = index.search(query_emb, k)
    retrieved = [metadata["texts"][i] for i in I[0]]
    sources = [metadata["sources"][i] for i in I[0]]
    context = "\n".join(retrieved)

    # Add retrieved context to the user query
    user_message = {
        "role": "user",
        "content": f"Answer based on the context below:\n\n{context}\n\nQuestion: {query}"
    }

    # Append user message to history
    st.session_state.chat_history.append(user_message)

    # Send to LLM
    client = Together(api_key=st.secrets["TOGETHER_API_KEY"])
    response = client.chat.completions.create(
        model="deepseek-ai/DeepSeek-V3",
        messages=st.session_state.chat_history
    )

    answer = response.choices[0].message.content

    # Save assistant’s response to history
    st.session_state.chat_history.append({"role": "assistant", "content": answer})

    return answer, sources

# -------------------
# Streamlit UI
# -------------------
st.title("🩺 Public Health Awareness Chatbot")

user_query = st.text_input("Ask me about health, prevention, or awareness:")

if user_query:
    with st.spinner("Searching knowledge base..."):
        answer, sources = retrieve_answer(user_query)
    st.write("### 💡 Answer")
    st.write(answer)

    st.write("### 📖 Sources")
    for src in sources:
        st.write(f"- {src}")

# -------------------
# Display chat history (optional)
# -------------------
if st.checkbox("Show Chat History"):
    for msg in st.session_state.chat_history:
        if msg["role"] == "user":
            st.write(f"🧑 **You:** {msg['content']}")
        elif msg["role"] == "assistant":
            st.write(f"🤖 **Bot:** {msg['content']}")
