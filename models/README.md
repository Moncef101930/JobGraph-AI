

# JobGraph AI
### Intelligent Job Market Analysis & Skill Recommendation

JobGraph AI is an AI-powered platform designed to analyze job market data, extract relevant skills, build knowledge graphs, and provide intelligent skill recommendations.

The project combines Natural Language Processing, Machine Learning, Graph Neural Networks, and Retrieval-Augmented Generation (RAG).

---

## Project Overview

The platform transforms raw job postings into structured knowledge to explore relationships between companies, job positions, and required skills.

### Main Objectives
- Analyze job market trends.
- Extract skills and technologies from job descriptions.
- Identify relationships between companies, jobs, and skills.
- Recommend relevant skills using graph-based learning.
- Provide intelligent answers through GraphRAG.

---

## System Architecture

![JobGraph AI Architecture](assets/architecture.png)

The project follows five main stages:

1. **Data Processing:** Cleaning and preparing job market data.
2. **Natural Language Processing:** Text representation using DistilBERT.
3. **Knowledge Graph:** Connecting companies, job positions, and skills.
4. **Graph Intelligence:** GraphSAGE, clustering, and skill recommendation.
5. **GraphRAG & Web Application:** Intelligent querying using Ollama and an interactive Streamlit interface.

---

## Application Screenshots

### Dashboard
![Dashboard](assets/dashboard.png)

Main interface for exploring job market statistics and visualizations.

### Knowledge Graph
![Knowledge Graph](assets/knowledge_graph.png)

Visualization of relationships between companies, job positions, and skills.

### Skill Recommendation
![Skill Recommendation](assets/skill_recommendation.png)

AI-based skill recommendations using graph-based representations.

---

## Technologies Used

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| NLP | DistilBERT, Transformers |
| Machine Learning | Scikit-learn |
| Deep Learning | PyTorch |
| Graph Learning | PyTorch Geometric, GraphSAGE |
| Graph Analysis | NetworkX |
| LLM & GraphRAG | Ollama, Qwen 2.5 |
| Visualization | Plotly, Matplotlib |
| Web Application | Streamlit |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/JobGraph-AI.git
cd JobGraph-AI
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

---

## Future Improvements

- Improve skill recommendation accuracy.
- Expand job market data sources.
- Enhance GraphRAG capabilities.
- Deploy the application online.

---

## Author

**Moncef Ben Maatallah**

AI | Data Science | Business Intelligence

