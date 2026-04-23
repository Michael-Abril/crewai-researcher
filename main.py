import os
import uuid
import time
import threading
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

jobs: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.environ.get("AKASH_API_KEY"):
        print("WARNING: AKASH_API_KEY not set — /run will fail")
    yield


app = FastAPI(title="CrewAI Research Crew", version="1.0.0", lifespan=lifespan)


class RunRequest(BaseModel):
    topic: str


def _build_llm():  # noqa: ANN201
    api_key = os.environ.get("AKASH_API_KEY", "missing")
    try:
        from crewai import LLM
        return LLM(
            model="openai/Meta-Llama-3-3-70B-Instruct",
            base_url="https://chatapi.akash.network/api/v1",
            api_key=api_key,
            max_tokens=2048,
        )
    except (ImportError, AttributeError):
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="Meta-Llama-3-3-70B-Instruct",
            openai_api_base="https://chatapi.akash.network/api/v1",
            openai_api_key=api_key,
            max_tokens=2048,
        )


def _run_crew(job_id: str, topic: str) -> None:
    start = time.time()
    jobs[job_id]["status"] = "running"
    try:
        from crewai import Agent, Task, Crew

        llm = _build_llm()

        researcher = Agent(
            role="Research Specialist",
            goal=f"Research '{topic}' and identify 5-7 key facts, trends, and important context.",
            backstory="You are a thorough researcher who delivers concise, factual summaries.",
            llm=llm,
            max_iter=3,
            verbose=False,
        )
        writer = Agent(
            role="Technical Writer",
            goal=f"Write a clear 3-paragraph report on '{topic}' from the research provided.",
            backstory="You transform research findings into polished, accessible reports.",
            llm=llm,
            max_iter=3,
            verbose=False,
        )

        research_task = Task(
            description=(
                f"Research '{topic}'. Cover: what it is, why it matters, current state, "
                f"key players, and notable trends. Be concise and factual (no filler)."
            ),
            expected_output="5-7 bullet points of key facts and context about the topic.",
            agent=researcher,
        )
        write_task = Task(
            description=(
                f"Using the research, write a 3-paragraph report on '{topic}': "
                f"(1) overview and importance, (2) current state and key players, "
                f"(3) future outlook. Target a technical reader."
            ),
            expected_output="A 3-paragraph report, each paragraph 3-5 sentences.",
            agent=writer,
            context=[research_task],
        )

        crew = Crew(
            agents=[researcher, writer],
            tasks=[research_task, write_task],
            verbose=False,
        )
        result = crew.kickoff()
        jobs[job_id].update(
            {
                "status": "complete",
                "result": str(result),
                "duration_seconds": round(time.time() - start, 2),
            }
        )
    except Exception as exc:
        jobs[job_id].update(
            {
                "status": "failed",
                "error": str(exc),
                "duration_seconds": round(time.time() - start, 2),
            }
        )


@app.get("/")
def root():
    return {
        "service": "CrewAI Research Crew",
        "version": "1.0.0",
        "scenario": "03-crewai-multi-agent",
        "endpoints": ["/health", "/agents", "/run", "/jobs/{job_id}"],
    }


@app.get("/health")
def health():
    api_key_ok = bool(os.environ.get("AKASH_API_KEY"))
    running = sum(1 for j in jobs.values() if j["status"] == "running")
    return {
        "status": "ok" if api_key_ok else "degraded",
        "api_key_present": api_key_ok,
        "active_jobs": running,
        "total_jobs": len(jobs),
    }


@app.get("/agents")
def list_agents():
    return {
        "crew": [
            {
                "name": "Research Specialist",
                "role": "Researcher",
                "goal": "Gather comprehensive, factual information on any topic",
                "max_iter": 3,
            },
            {
                "name": "Technical Writer",
                "role": "Writer",
                "goal": "Transform research into clear, engaging 3-paragraph reports",
                "max_iter": 3,
            },
        ]
    }


@app.post("/run")
def run(request: RunRequest):
    topic = request.topic.strip()
    if len(topic) < 3:
        raise HTTPException(status_code=400, detail="Topic must be at least 3 characters")
    if not os.environ.get("AKASH_API_KEY"):
        raise HTTPException(status_code=503, detail="AKASH_API_KEY not configured")

    job_id = str(uuid.uuid4())[:8]
    jobs[job_id] = {"status": "queued", "topic": topic}

    thread = threading.Thread(target=_run_crew, args=(job_id, topic), daemon=True)
    thread.start()

    return {
        "job_id": job_id,
        "status": "queued",
        "poll_url": f"/jobs/{job_id}",
        "message": "Crew started. Poll /jobs/{job_id} for results.",
    }


@app.get("/jobs/{job_id}")
def get_job(job_id: str):
    if job_id not in jobs:
        raise HTTPException(status_code=404, detail="Job not found")
    job = jobs[job_id]
    return {
        "job_id": job_id,
        "topic": job.get("topic"),
        "status": job["status"],
        "result": job.get("result"),
        "duration_seconds": job.get("duration_seconds"),
        "error": job.get("error"),
    }
