import streamlit as st
import PyPDF2
import google.generativeai as genai
from dotenv import load_dotenv
import os
from pathlib import Path

# Load API key from .env
load_dotenv()
API_KEY = os.getenv("GEMINI_API_KEY")

if not API_KEY:
    st.error("❌ API key not found. Please set GEMINI_API_KEY in your .env file.")
    st.stop()

# Configure Gemini AI
genai.configure(api_key=API_KEY)
model = genai.GenerativeModel('gemini-2.0-flash')

# 1. Extract text from PDF files (handles both uploaded and local files)
def extract_text_from_pdf(file_source):
    try:
        pdf_reader = PyPDF2.PdfReader(file_source)
        file_text = ""
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                file_text += page_text + "\n"
        return file_text
    except Exception as e:
        st.error(f"❌ Error reading PDF: {str(e)}")
        return None

# 2. Send query to Gemini AI
def query_ai_model(query, context_text):
    # Limit context to avoid token limits (approx 4000 characters)
    short_text = context_text[:8000] if len(context_text) > 8000 else context_text 

    prompt = f"""
You are an expert in analyzing realistic driving scenarios.
You will be given a user query and a document containing multiple scenarios in Arabic and English.

Your task:
1. Find the most relevant scenario in the document to the query.
2. Display it in both Arabic and English.
3. Mention its similarity score (0-100%).
4. Provide a short analysis and recommendation.

User Query:
{query}

Document Content Snippet:
{short_text}

Expected Output Format:
### Similarity Analysis:
[Most relevant scenario and similarity score]

### Scenario in Arabic:
[Arabic version]

### Scenario in English:
[English version]

### Recommendation:
[Your recommendation for handling the scenario]
"""
    
    try:
        response = model.generate_content(
            prompt,
            generation_config=genai.types.GenerationConfig(
                temperature=0.3,
                top_p=0.9,
                top_k=40,
                max_output_tokens=1000,
            )
        )
        return response.text
    except Exception as e:
        return f"❌ AI Error: {str(e)}"

# 3. Streamlit interface
st.set_page_config(page_title="Driving Scenarios Analyzer", page_icon="🚗", layout="wide")

st.title("🚗 Driving Scenario Analysis")
st.markdown("Analyze driving scenarios using **Gemini 2.0 Flash**.")

# Sidebar for configuration and data management
with st.sidebar:
    st.header("📂 Data Source")
    data_dir = Path("data")
    local_pdfs = list(data_dir.glob("*.pdf")) if data_dir.exists() else []
    
    if local_pdfs:
        st.success(f"Found {len(local_pdfs)} local PDFs in `data/` folder.")
        use_local = st.checkbox("Use local PDFs from `data/` folder", value=True)
    else:
        st.warning("No PDFs found in `data/` folder.")
        use_local = False

    uploaded_files = st.file_uploader("Upload additional PDF files", type=["pdf"], accept_multiple_files=True)

# Main input
query = st.text_input("🔍 Enter a driving scenario query:", placeholder="e.g., child suddenly appears between two cars")

if query:
    pdf_contents = []

    # Load from data folder if enabled
    if use_local and local_pdfs:
        for pdf_path in local_pdfs:
            content = extract_text_from_pdf(str(pdf_path))
            if content:
                pdf_contents.append({'filename': pdf_path.name, 'content': content})

    # Load from uploaded files
    if uploaded_files:
        for uploaded_file in uploaded_files:
            content = extract_text_from_pdf(uploaded_file)
            if content:
                pdf_contents.append({'filename': uploaded_file.name, 'content': content})

    if not pdf_contents:
        st.info("💡 Please upload a PDF or ensure files exist in the `data/` folder.")
    else:
        # Process each PDF found
        for file_data in pdf_contents:
            with st.container():
                st.divider()
                st.subheader(f"📄 Analysis for: {file_data['filename']}")
                
                with st.expander("📝 View Extracted Text Preview"):
                    st.text(file_data['content'][:1000] + "..." if len(file_data['content']) > 1000 else file_data['content'])

                with st.spinner(f"Analyzing {file_data['filename']}..."):
                    ai_result = query_ai_model(query, file_data['content'])
                    st.markdown(ai_result)
