"""LLM prompts for the LLM-based chunking strategies and the Discovery Agent
(wording follows the authors' public reference implementation, MIT licence)."""

SUMMARY = """Create a summary for the endpoint.
DOCUMENT:
{endpoint}

EXAMPLE:
Input: A weather service endpoint.
Output: The endpoint GET /weather return the current weather with status code 200.

TASK:
Create a summary the endpoint given in the DOCUMENT section. The summary should cover all relevant information. The purpose of the summary is the usage in a semantic search engine, i.e., all usefull information should appear.

INSTRUCTIONS:
Answer the given task. Do not state any other information as described in the TASK. Return the summary as running text without formating.
"""

QUERY = """Create a question for the endpoint.
DOCUMENT:
{endpoint}

EXAMPLE:
Input: A weather service endpoint.
Output: What is the weather in London?

TASK:
State a possible question that the endpoint given in the DOCUMENT section can fulfill.

INSTRUCTIONS:
Answer the given task. Do not state any other information as described in the TASK. Return a single question without formating.
"""

AGENT_TASK = """SUMMARY:
Determine the list of required endpoints to perform the task.

TASK:
{task}

EXAMPLE:
GET /weather
POST /data

INSTRUCTIONS:
Determine the needed endpoints to fulfill the TASK from the specified OpenAPIs. The endpoints are formatted as "VERB PATH". Make sure to include all relevant endpoints. You must not fulfill the task but return the endpoints that should be called to fulfill the task. Only return the endpoints and no explanation as you are in an automated setting.
"""
