
import streamlit as st
import requests
import joblib
import networkx as nx

from pathlib import Path
from collections import Counter

# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="JobGraph AI",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
GRAPH_PATH = BASE_DIR / "checkpoints" / "knowledge_graph.pkl"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:1.5b"


# ============================================================
# 2. CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #f8fafc;
}

section[data-testid="stSidebar"] {
    background-color: #111827;
    border-right: 1px solid #26364d;
}

h1, h2, h3 {
    color: #22d3ee !important;
}

.main-title {
    color: #22d3ee;
    font-size: 38px;
    font-weight: 800;
}

.subtitle {
    color: #94a3b8;
    font-size: 15px;
}

.metric-card {
    background-color: #172c46;
    padding: 20px;
    border-radius: 12px;
    border-left: 4px solid #22d3ee;
    margin-bottom: 12px;
}

.skill-card {
    background-color: #172c46;
    border-left: 4px solid #22d3ee;
    padding: 13px;
    margin: 5px 0;
    border-radius: 9px;
    color: white;
    font-weight: 600;
}

.info-card {
    background-color: #172c46;
    padding: 18px;
    border-radius: 12px;
    margin-bottom: 12px;
}

.stButton > button {
    background-color: #0891b2;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button:hover {
    background-color: #22d3ee;
    color: #0b1120;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. LOAD KNOWLEDGE GRAPH
# ============================================================

@st.cache_resource
def load_graph():

    if not GRAPH_PATH.exists():
        raise FileNotFoundError(
            f"Knowledge Graph not found: {GRAPH_PATH}"
        )

    graph = joblib.load(GRAPH_PATH)

    job_mapping = {}

    for node, attributes in graph.nodes(data=True):

        if attributes.get("node_type") == "Job":

            title = attributes.get("name", "")

            normalized_title = " ".join(
                str(title).lower().strip().split()
            )

            job_mapping[normalized_title] = node

    return graph, job_mapping


try:
    G, JOB_MAPPING = load_graph()
    GRAPH_READY = True

except Exception as error:
    GRAPH_READY = False
    G = None
    JOB_MAPPING = {}
    st.error(f"Knowledge Graph loading error: {error}")


# ============================================================
# 4. JOB RETRIEVAL FUNCTION
# ============================================================

def retrieve_job_information(job_title):

    normalized_title = " ".join(
        job_title.lower().strip().split()
    )

    job_node = JOB_MAPPING.get(normalized_title)

    if job_node is None:
        return None

    skills = []
    companies = []

    for neighbor in G.neighbors(job_node):

        if neighbor.startswith("skill::"):

            skills.append(
                neighbor.replace("skill::", "")
            )

        elif neighbor.startswith("company::"):

            companies.append(
                neighbor.replace("company::", "")
            )

    return {
        "job": normalized_title,
        "skills": sorted(set(skills)),
        "companies": sorted(set(companies)),
        "node": job_node
    }


# ============================================================
# 5. QUESTION UNDERSTANDING
# ============================================================

def detect_job_from_question(question):

    normalized_question = " ".join(
        question.lower().split()
    )

    matching_jobs = [
        title
        for title in JOB_MAPPING
        if title in normalized_question
    ]

    if not matching_jobs:
        return None

    # Select the longest matching job title
    return max(matching_jobs, key=len)


# ============================================================
# 6. BUILD GRAPH CONTEXT
# ============================================================

def build_graph_context(result):

    return f"""
JOB MARKET INFORMATION

Job Title:
{result['job']}

Related Skills:
{', '.join(result['skills'][:30])}

Associated Companies:
{', '.join(result['companies'][:20])}
"""


# ============================================================
# 7. QWEN LLM GENERATION
# ============================================================

def generate_answer(question, context):

    prompt = f"""
You are JobGraph AI, an intelligent job market assistant.

Your task is to answer questions using the provided
Knowledge Graph information.

STRICT RULES:
- Use only information contained in the context.
- Do not invent skills or companies.
- Do not introduce technologies absent from the context.
- Explain the retrieved information clearly.
- If the information is unavailable, say so.

KNOWLEDGE GRAPH CONTEXT:
{context}

USER QUESTION:
{question}

Provide a clear and structured answer.
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2
            }
        },
        timeout=180
    )

    response.raise_for_status()

    return response.json()["response"]


# ============================================================
# 8. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown(
    "<h2 style='color:#22d3ee;'>🌐 JobGraph AI</h2>",
    unsafe_allow_html=True
)

st.sidebar.caption(
    "Intelligent Job Market Analysis & Skill Recommendation"
)

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Graph RAG Chatbot",
        "Knowledge Graph",
        "Skill Recommendations"
    ]
)

st.sidebar.markdown("---")

st.sidebar.markdown("### System Information")

st.sidebar.success("Knowledge Graph loaded" if GRAPH_READY else "Graph unavailable")

st.sidebar.info(f"LLM: {MODEL_NAME}")

st.sidebar.caption("Powered by NetworkX, GraphSAGE and Ollama")


# ============================================================
# 9. DASHBOARD PAGE
# ============================================================

if page == "Dashboard":

    st.markdown(
        "<div class='main-title'>JobGraph AI</div>",
        unsafe_allow_html=True
    )

    st.markdown(
        "<div class='subtitle'>"
        "Intelligent Job Market Analysis & Skill Recommendation"
        "</div>",
        unsafe_allow_html=True
    )

    st.markdown("---")

    st.markdown("### Welcome to JobGraph AI")

    st.write("""
    JobGraph AI is an intelligent platform designed to analyze
    the job market and discover relationships between jobs,
    companies and technical skills.

    The platform combines Natural Language Processing,
    Knowledge Graphs, Graph Neural Networks and Generative AI.
    """)

    if GRAPH_READY:

        company_count = sum(
            1 for _, a in G.nodes(data=True)
            if a.get("node_type") == "Company"
        )

        job_count = sum(
            1 for _, a in G.nodes(data=True)
            if a.get("node_type") == "Job"
        )

        skill_count = sum(
            1 for _, a in G.nodes(data=True)
            if a.get("node_type") == "Skill"
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Knowledge Graph Nodes",
            f"{G.number_of_nodes():,}"
        )

        col2.metric(
            "Graph Relationships",
            f"{G.number_of_edges():,}"
        )

        col3.metric(
            "Unique Skills",
            f"{skill_count:,}"
        )

        st.markdown("---")

        st.markdown("### Knowledge Graph Overview")

        c1, c2, c3 = st.columns(3)

        c1.metric("Companies", f"{company_count:,}")
        c2.metric("Job Titles", f"{job_count:,}")
        c3.metric("Skills", f"{skill_count:,}")

    st.markdown("---")

    st.markdown("### AI Architecture")

    st.info("""
    DistilBERT → Knowledge Graph → GraphSAGE → Graph RAG → Qwen LLM
    """)

    st.markdown("### Main Features")

    c1, c2 = st.columns(2)

    with c1:

        st.markdown("""
        <div class="info-card">
            <h3>🤖 Graph RAG Chatbot</h3>
            <p>Ask natural-language questions about jobs,
            skills and companies.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>🎯 Skill Recommendations</h3>
            <p>Discover technical skills associated
            with professional roles.</p>
        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class="info-card">
            <h3>🕸️ Knowledge Graph</h3>
            <p>Explore relationships between companies,
            jobs and skills.</p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="info-card">
            <h3>📊 Job Market Intelligence</h3>
            <p>Explore the structure of the job market
            through graph-based information.</p>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# 10. GRAPH RAG CHATBOT PAGE
# ============================================================

elif page == "Graph RAG Chatbot":

    st.title("🤖 JobGraph AI Assistant")

    st.caption(
        "Ask questions about professional roles, technical skills and companies."
    )

    st.markdown("---")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input(
        "Example: What skills are required for a Data Engineer?"
    )

    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            with st.spinner(
                "Retrieving graph information and generating answer..."
            ):

                try:

                    job_title = detect_job_from_question(question)

                    if job_title is None:

                        answer = """
I could not identify a job title in your question.

Please mention a job title available in the Knowledge Graph,
such as Data Engineer, Data Analyst or Data Scientist.
"""

                    else:

                        result = retrieve_job_information(job_title)

                        context = build_graph_context(result)

                        answer = generate_answer(
                            question,
                            context
                        )

                        with st.expander("Retrieved Knowledge Graph Context"):
                            st.text(context)

                    st.markdown(answer)

                except requests.exceptions.ConnectionError:

                    answer = (
                        "Unable to connect to Ollama. "
                        "Please make sure Ollama is running."
                    )

                    st.error(answer)

                except requests.exceptions.Timeout:

                    answer = "The LLM request timed out. Please try again."

                    st.error(answer)

                except Exception as error:

                    answer = f"An error occurred: {error}"

                    st.error(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })

    if st.button("Clear Conversation"):

        st.session_state.messages = []
        st.rerun()


# ============================================================
# 11. KNOWLEDGE GRAPH PAGE
# ============================================================

elif page == "Knowledge Graph":

    st.title("🕸️ Knowledge Graph Explorer")

    st.caption(
        "Explore relationships between jobs, skills and companies."
    )

    if GRAPH_READY:

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Nodes",
            f"{G.number_of_nodes():,}"
        )

        col2.metric(
            "Total Edges",
            f"{G.number_of_edges():,}"
        )

        node_types = Counter(
            attributes.get("node_type", "Unknown")
            for _, attributes in G.nodes(data=True)
        )

        col3.metric(
            "Entity Types",
            len(node_types)
        )

        st.markdown("---")

        st.markdown("### Entity Distribution")

        for entity, count in node_types.items():

            st.write(f"**{entity}** — {count:,}")

            st.progress(
                count / G.number_of_nodes()
            )

        st.markdown("---")

        st.markdown("### Explore Job Relationships")

        selected_job = st.text_input(
            "Enter a job title",
            placeholder="Example: Data Engineer",
            key="graph_job_search"
        )

        if st.button("Explore Graph"):

            if selected_job.strip():

                result = retrieve_job_information(selected_job)

                if result is None:

                    st.warning("Job title not found in the Knowledge Graph.")

                else:

                    st.success(f"Job found: {result['job'].title()}")

                    c1, c2 = st.columns(2)

                    with c1:

                        st.markdown("#### Related Skills")

                        st.write(
                            f"Total: {len(result['skills'])}"
                        )

                        st.dataframe(
                            {"Skill": result["skills"]},
                            use_container_width=True,
                            hide_index=True
                        )

                    with c2:

                        st.markdown("#### Associated Companies")

                        st.write(
                            f"Total: {len(result['companies'])}"
                        )

                        st.dataframe(
                            {"Company": result["companies"]},
                            use_container_width=True,
                            hide_index=True
                        )

            else:

                st.warning("Please enter a job title.")

    else:

        st.error("Knowledge Graph is not available.")


# ============================================================
# 12. SKILL RECOMMENDATIONS PAGE
# ============================================================

elif page == "Skill Recommendations":

    st.title("🎯 Skill Recommendations")

    st.caption(
        "Discover technical skills associated with your target profession."
    )

    st.markdown("---")

    st.markdown("### Choose Your Target Profession")

    selected_job = st.text_input(
        "Job Title",
        placeholder="Example: Data Engineer",
        key="recommendation_job"
    )

    if st.button("Recommend Skills", type="primary"):

        if selected_job.strip():

            result = retrieve_job_information(selected_job)

            if result is None:

                st.warning(
                    "Job title not found. Please enter an exact "
                    "job title available in the Knowledge Graph."
                )

            else:

                recommended_skills = result["skills"]

                st.success(
                    f"{len(recommended_skills)} skills found for "
                    f"{result['job'].title()}."
                )

                st.markdown("---")

                st.markdown("### Recommended Technical Skills")

                if recommended_skills:

                    columns = st.columns(3)

                    for index, skill in enumerate(recommended_skills):

                        with columns[index % 3]:

                            st.markdown(
                                f"""
                                <div class="skill-card">
                                    {skill.upper()}
                                </div>
                                """,
                                unsafe_allow_html=True
                            )

                else:

                    st.info("No skills are associated with this job.")

                st.markdown("---")

                st.markdown("### Associated Companies")

                st.write(
                    ", ".join(result["companies"][:20])
                    if result["companies"]
                    else "No associated companies found."
                )

                st.info(
                    "These skills are retrieved directly from "
                    "the JobGraph AI Knowledge Graph."
                )

        else:

            st.warning("Please enter a job title.")


# ============================================================
# 13. FOOTER
# ============================================================

st.markdown("---")

st.markdown(
    """
    <div style="text-align:center;color:#64748b;padding:15px;">
        <b style="color:#22d3ee;">JobGraph AI</b><br>
        Intelligent Job Market Analysis & Skill Recommendation<br>
        Powered by NLP, Knowledge Graphs, GraphSAGE and Generative AI
    </div>
    """,
    unsafe_allow_html=True
)
