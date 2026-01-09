import disable_litellm
import disable_telemetry
import os
from typing import Type
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from linkup import LinkupClient
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool

# ==============================
# ENVIRONMENT SETUP
# ==============================

# Load environment variables
load_dotenv()

# Disable LiteLLM proxy, logging & telemetry (prevents FastAPI errors)
os.environ["LITELLM_LOG"] = "ERROR"
os.environ["LITELLM_DISABLE_TELEMETRY"] = "true"
os.environ["LITELLM_PROXY"] = "false"


# ==============================
# LLM CLIENT (OLLAMA)
# ==============================

def get_llm_client():
    """Initialize and return the Ollama LLM client"""
    return LLM(
        model="ollama/deepseek-r1:7b",
        base_url="http://localhost:11434",
        temperature=0.1,
        verbose=False
    )


# ==============================
# LINKUP SEARCH TOOL
# ==============================

class LinkUpSearchInput(BaseModel):
    """Input schema for LinkUp Search Tool."""
    query: str = Field(description="The search query to perform")
    depth: str = Field(
        default="standard",
        description="Depth of search: 'standard' or 'deep'"
    )
    output_type: str = Field(
        default="searchResults",
        description="Output type: 'searchResults', 'sourcedAnswer', or 'structured'"
    )


class LinkUpSearchTool(BaseTool):
    name: str = "LinkUp Web Search"
    description: str = "Search the web using LinkUp and return structured results with sources"
    args_schema: Type[BaseModel] = LinkUpSearchInput

    def _run(self, query: str, depth: str = "standard", output_type: str = "searchResults") -> str:
        try:
            api_key = os.getenv("LINKUP_API_KEY")

            if not api_key:
                return "ERROR: LINKUP_API_KEY is not set. Please enter your API key in the sidebar."

            linkup_client = LinkupClient(api_key=api_key)

            search_response = linkup_client.search(
                query=query,
                depth=depth,
                output_type=output_type
            )

            return str(search_response)

        except Exception as e:
            return f"LinkUp Search Error: {str(e)}"


# ==============================
# CREW SETUP
# ==============================

def create_research_crew(query: str):
    """Create and configure the research crew"""

    # Tools
    linkup_search_tool = LinkUpSearchTool()

    # LLM
    llm_client = get_llm_client()

    # Web Search Agent
    web_searcher = Agent(
        role="Web Search Specialist",
        goal="Find accurate, up-to-date information with source URLs",
        backstory="Expert in web research and information retrieval.",
        verbose=True,
        allow_delegation=True,
        tools=[linkup_search_tool],
        llm=llm_client,
    )

    # Research Analyst Agent
    research_analyst = Agent(
        role="Research Analyst",
        goal="Analyze search results, verify facts, and extract insights",
        backstory="Expert in synthesizing complex information into structured knowledge.",
        verbose=True,
        allow_delegation=True,
        llm=llm_client,
    )

    # Technical Writer Agent
    technical_writer = Agent(
        role="Technical Writer",
        goal="Write a clear, well-structured markdown report with citations",
        backstory="Expert at explaining complex topics in a simple, professional format.",
        verbose=True,
        allow_delegation=False,
        llm=llm_client,
    )

    # ==============================
    # TASKS
    # ==============================

    search_task = Task(
        description=f"Search the web for detailed, reliable information about: {query}",
        agent=web_searcher,
        expected_output="Raw search results with URLs and sources",
        tools=[linkup_search_tool]
    )

    analysis_task = Task(
        description="Analyze the search results, verify facts, and prepare a structured research summary.",
        agent=research_analyst,
        expected_output="Structured analysis with verified facts and citations",
        context=[search_task]
    )

    writing_task = Task(
        description="Write a professional markdown report answering the user's query with sources.",
        agent=technical_writer,
        expected_output="Final markdown report with citations and links",
        context=[analysis_task]
    )

    # ==============================
    # CREW
    # ==============================

    crew = Crew(
        agents=[web_searcher, research_analyst, technical_writer],
        tasks=[search_task, analysis_task, writing_task],
        verbose=True,
        process=Process.sequential
    )

    return crew


# ==============================
# RUNNER
# ==============================

def run_research(query: str):
    """Run the research process and return results"""
    try:
        crew = create_research_crew(query)
        result = crew.kickoff()
        return result.raw
    except Exception as e:
        return f"Research Error: {str(e)}"
