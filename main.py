from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from agent import build_agent

# Initialize API
app = FastAPI(
    title="AI Data Analyst Agent",
    description="Agent that loads data, performs EDA, and generates insights using a free LLM (Groq).",
    version="1.0",
)

# Build agent once at startup
agent = build_agent()


# Request schema
class Query(BaseModel):
    question: str
    session_id: str = "default"   # callers can set this to keep separate chat histories


# Home endpoint
@app.get("/")
def home():
    return {"message": "Data Analyst Agent is running. POST to /analyze with a question."}


# Agent endpoint
@app.post("/analyze")
def analyze(query: Query):
    if not query.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    try:
        # LangGraph requires a thread config for memory (conversation isolation per session_id)
        config = {"configurable": {"thread_id": query.session_id}}
        result = agent.invoke(
            {"messages": [{"role": "user", "content": query.question}]},
            config=config,
        )
        # Extract the last AI message
        final_message = result["messages"][-1].content
        return {
            "query": query.question,
            "session_id": query.session_id,
            "response": final_message,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {str(e)}")