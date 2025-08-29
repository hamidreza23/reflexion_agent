# Reflexion Agent

A reflection-based AI agent built with LangGraph that iteratively improves its responses by searching for additional information and revising its answers.

## Overview

This agent implements a reflexion pattern where it:
1. **Drafts** an initial response to a question
2. **Executes tools** to search for additional information
3. **Revises** the answer based on new findings
4. **Iterates** until reaching maximum iterations or convergence

## Architecture

The agent uses a state graph with three main nodes:
- `draft`: Generates initial response with self-reflection
- `execute_tools`: Runs search queries to gather more information
- `revise`: Improves the answer using search results

## Requirements

- Python 3.11+
- Poetry for dependency management

## Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd reflexion-agent
```

2. Install dependencies using Poetry:
```bash
poetry install
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys
```

Required environment variables:
- `OPENAI_API_KEY`: Your OpenAI API key
- `TAVILY_API_KEY`: Your Tavily search API key

## Usage

Run the agent:
```bash
poetry run python main.py
```

The agent will process the default question about AI-powered SOC domains and output a comprehensive answer with references.

## Project Structure

```
reflexion-agent/
├── main.py              # Main application entry point
├── chains.py            # LangChain prompt templates and chains
├── schemas.py           # Pydantic models for structured output
├── tool_executor.py     # Tool execution logic
├── pyproject.toml       # Poetry configuration
└── README.md           # This file
```

## Key Components

### Schemas (`schemas.py`)
- `AnswerQuestion`: Initial response format with reflection
- `ReviseAnswer`: Revised response format with references

### Chains (`chains.py`)
- `first_responder`: Generates initial detailed responses
- `revisor`: Revises answers based on search results

### Tools (`tool_executor.py`)
- Tavily search integration for web research
- Structured tool execution within the graph

## Configuration

Modify `MAX_ITERATIONS` in `main.py` to control how many search-revision cycles the agent performs.

## Graph Visualization

The agent automatically generates a `flow.png` file showing the execution graph structure.

## License

MIT License
