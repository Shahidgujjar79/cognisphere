import os
import gradio as gr
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- CONFIG ---
# Ensure your API key is correct
GROQ_API_KEY = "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"

# --- THE "SAME TO SAME" NEON-GLASS CSS ---
custom_css = """
body, .gradio-container {
    background: radial-gradient(circle at 50% 50%, #1e293b 0%, #0f172a 70%, #020617 100%) !important;
    background-attachment: fixed !important;
    color: #f8fafc !important;
}

.glass-pane {
    background: rgba(15, 23, 42, 0.6) !important;
    backdrop-filter: blur(25px) saturate(180%) !important;
    border: 1px solid rgba(99, 102, 241, 0.4) !important;
    border-radius: 20px !important;
    box-shadow: 0 0 30px rgba(0, 0, 0, 0.5), 0 0 15px rgba(99, 102, 241, 0.15) !important;
    padding: 20px !important;
    margin-bottom: 15px;
}

.message-user {
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important;
    box-shadow: 0 4px 15px rgba(99, 102, 241, 0.5) !important;
    border: none !important;
    color: white !important;
}

.message-bot {
    background: rgba(255, 255, 255, 0.07) !important;
    border: 1px solid rgba(255, 255, 255, 0.15) !important;
    backdrop-filter: blur(10px) !important;
}

button.primary {
    background: linear-gradient(90deg, #6366f1, #a855f7) !important;
    border: none !important;
    box-shadow: 0 0 15px rgba(99, 102, 241, 0.5) !important;
    font-weight: bold !important;
}

.status-badge { 
    background: #10b981 !important; 
    box-shadow: 0 0 15px rgba(16, 185, 129, 0.5) !important; 
    border: none !important; 
}
"""

# --- BACKEND LOGIC ---
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
llm = ChatGroq(temperature=0, model_name="llama-3.3-70b-versatile", groq_api_key=GROQ_API_KEY)
vector_db = None

def ingest_docs(files):
    global vector_db
    if not files: return "❌ No Files", "Waiting for input..."
    docs = []
    for f in files:
        loader = PyPDFLoader(f.name)
        docs.extend(loader.load())
    chunks = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150).split_documents(docs)
    vector_db = FAISS.from_documents(chunks, embeddings)
    return "✅ Knowledge Base Active", f"Indexed {len(chunks)} chunks."

def chat_logic(query, history):
    if vector_db is None:
        history.append({"role": "assistant", "content": "⚠️ Please upload PDFs and initialize."})
        return "", history, "No context", "Ready"
    
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    docs = retriever.invoke(query)
    
    source_view = "".join([f"<div style='background:rgba(99,102,241,0.1); padding:10px; border-radius:8px; border-left:4px solid #6366f1; margin-bottom:10px;'><b>{d.metadata['source'].split('/')[-1]}</b><br>{d.page_content[:150]}...</div>" for d in docs])
    
    template = "Context: {context}\nQuestion: {question}"
    prompt = ChatPromptTemplate.from_template(template)
    chain = ({"context": lambda x: docs, "question": RunnablePassthrough()} | prompt | llm | StrOutputParser())
    
    response = chain.invoke(query)
    
    # Modern ChatMessage format
    history.append({"role": "user", "content": query})
    history.append({"role": "assistant", "content": response})
    
    return "", history, source_view, "🟢 Llama-3.3-70B Success"

# --- UI LAYOUT ---
with gr.Blocks(fill_height=True) as demo:
    with gr.Row():
        with gr.Column(scale=8):
            gr.Markdown("# 🌌 CogniSphere AI | Professional RAG")
        with gr.Column(scale=2):
            gr.Button("SYSTEM ONLINE", elem_classes="status-badge")

    with gr.Row():
        with gr.Column(scale=3, elem_classes="glass-pane"):
            gr.Markdown("### ⚙️ Settings")
            gr.Dropdown(["llama-3.3-70b-versatile"], label="Model", value="llama-3.3-70b-versatile")
            file_input = gr.File(label="Upload PDFs", file_count="multiple")
            build_btn = gr.Button("🚀 INITIALIZE", variant="primary")
            db_status = gr.Textbox(label="Status", placeholder="Waiting...", interactive=False)

        with gr.Column(scale=6, elem_classes="glass-pane"):
            gr.Markdown("### 💬 Chat")
            # FIXED: Removed 'type' argument to resolve TypeError
            chatbot = gr.Chatbot(show_label=False, height=450)
            msg_input = gr.Textbox(placeholder="Ask anything...", show_label=False)
            gr.ClearButton([msg_input, chatbot])

        with gr.Column(scale=4):
            with gr.Column(elem_classes="glass-pane"):
                gr.Markdown("### 🔍 Context")
                context_display = gr.HTML("Snippets here...")
            with gr.Column(elem_classes="glass-pane"):
                gr.Markdown("### 🛠 Logs")
                thought_display = gr.Markdown("Ready...")

    build_btn.click(ingest_docs, inputs=[file_input], outputs=[db_status, thought_display])
    msg_input.submit(chat_logic, [msg_input, chatbot], [msg_input, chatbot, context_display, thought_display])

# FIXED: Passed CSS to launch() instead of Blocks()
if __name__ == "__main__":
    demo.launch(css=custom_css)