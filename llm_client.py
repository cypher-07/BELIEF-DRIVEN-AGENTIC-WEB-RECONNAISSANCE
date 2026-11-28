"""
LLM Client - Routes to OpenAI or Ollama based on agent name (Config.LOCAL_AGENTS).
All interactions are logged with backend tag for accurate cost tracking.
"""

import json
from pydantic import BaseModel, Field
from typing import List, Optional
from config import Config
from llm_logger import log_llm_interaction


def _build_llm(agent_name: str):
    """
    Return (llm_instance, model_name, backend_tag) for this agent.
    Agents in Config.LOCAL_AGENTS  -> Ollama (free, local)
    All others                     -> OpenAI (priced)
    Falls back to OpenAI if Ollama import/connection fails.
    """
    if agent_name in Config.LOCAL_AGENTS:
        try:
            from langchain_ollama import ChatOllama
            llm = ChatOllama(
                model=Config.OLLAMA_MODEL,
                temperature=Config.OLLAMA_TEMPERATURE,
                base_url=Config.OLLAMA_BASE_URL,
            )
            return llm, Config.OLLAMA_MODEL, "ollama"
        except Exception as e:
            print(f"  WARNING: Ollama unavailable for agent '{agent_name}' ({e}), falling back to OpenAI")

    # OpenAI path (default)
    from langchain_openai import ChatOpenAI
    llm = ChatOpenAI(
        model=Config.OPENAI_MODEL,
        temperature=Config.OPENAI_TEMPERATURE,
        max_tokens=Config.MAX_TOKENS,
        api_key=Config.OPENAI_API_KEY,
    )
    return llm, Config.OPENAI_MODEL, "openai"


class LLMClient:
    """
    Unified LLM client. Automatically routes each agent to the correct
    backend (OpenAI / Ollama) and logs every call with model + backend tag.
    """

    def __init__(self, agent_name: str = "unknown"):
        self.agent_name = agent_name
        self.llm, self.model, self.backend = _build_llm(agent_name)
        if Config.VERBOSE:
            print(f"  LLM: {agent_name} -> {self.backend} ({self.model})")

    async def call(self, prompt: str, system_message: str = None) -> str:
        from langchain_core.messages import SystemMessage, HumanMessage

        messages = []
        if system_message:
            messages.append(SystemMessage(content=system_message))
        messages.append(HumanMessage(content=prompt))

        try:
            response = await self.llm.ainvoke(messages)
            response_content = response.content

            log_llm_interaction(
                agent=self.agent_name,
                system_message=system_message or "",
                prompt=prompt,
                response=response_content,
                success=True,
                model=self.model,
                backend=self.backend,
            )
            return response_content

        except Exception as e:
            log_llm_interaction(
                agent=self.agent_name,
                system_message=system_message or "",
                prompt=prompt,
                response="",
                success=False,
                error=str(e),
                model=self.model,
                backend=self.backend,
            )
            raise

    async def call_structured(self, prompt: str, system_message: str, response_model: type[BaseModel]):
        example_dict = self._create_example(response_model)

        full_prompt = f"""{prompt}

CRITICAL INSTRUCTIONS:
1. Respond with ONLY valid JSON (no markdown, no explanations)
2. Use these EXACT field names (case-sensitive):
{json.dumps(example_dict, indent=2)}

3. Match the data types shown in the example
4. Do NOT add extra fields
5. Do NOT omit any required fields

Respond now with valid JSON:"""

        try:
            response = await self.call(full_prompt, system_message)

            if Config.DEBUG:
                print(f"\n[DEBUG] LLM Response:\n{response}\n")

            response = response.strip()
            if response.startswith("```json"):
                response = response[7:]
            if response.startswith("```"):
                response = response[3:]
            if response.endswith("```"):
                response = response[:-3]
            response = response.strip()

            try:
                data = json.loads(response)
                if "properties" in data or "$defs" in data:
                    raise ValueError("LLM returned a schema instead of data")
                return response_model(**data)
            except json.JSONDecodeError as e:
                raise ValueError(f"Failed to parse JSON: {e}\nResponse: {response[:500]}")
            except Exception as e:
                raise ValueError(f"Failed to validate response: {e}\nData: {str(data)[:500]}")

        except Exception:
            raise

    def _create_example(self, model: type[BaseModel]) -> dict:
        example = {}
        for field_name, field_info in model.model_fields.items():
            annotation = field_info.annotation
            if hasattr(annotation, "__origin__") and annotation.__origin__ is list:
                inner_type = annotation.__args__[0]
                if hasattr(inner_type, "model_fields"):
                    example[field_name] = [self._create_example(inner_type)]
                else:
                    example[field_name] = []
            elif annotation == int:
                example[field_name] = 1
            elif annotation == float:
                example[field_name] = 0.9
            elif annotation == str:
                example[field_name] = f"example {field_name}"
            elif annotation == bool:
                example[field_name] = True
            else:
                example[field_name] = f"example_{field_name}"
        return example


# ---------------------------------------------------------------------------
# Pydantic schemas for structured outputs
# ---------------------------------------------------------------------------

class CommandSchema(BaseModel):
    command: str = Field(description="The full shell command to execute, including all flags and the target")
    explanation: str = Field(description="Brief explanation of what this command does and why these flags were chosen")


class ScanActionSchema(BaseModel):
    rank: int = Field(description="Priority rank (1 is highest priority)")
    action: str = Field(description="Action type (e.g., subdomain_enumeration)")
    tool: str = Field(description="Tool to use (e.g., subfinder)")
    reason: str = Field(description="Why this action is needed")


class ScanPlanSchema(BaseModel):
    actions: List[ScanActionSchema] = Field(description="List of scan actions in priority order")


class ParsedTarget(BaseModel):
    url: str = Field(description="The discovered URL or domain")
    confidence: float = Field(description="Confidence score 0-1")


class ParsedOutputSchema(BaseModel):
    discovered_targets: List[ParsedTarget] = Field(description="List of discovered targets")
    summary: str = Field(description="Brief summary of the output")


class FindingSchema(BaseModel):
    severity: str = Field(description="Severity: Critical, High, Medium, Low, Info")
    title: str = Field(description="Finding title")
    target: str = Field(description="Affected target")
    description: str = Field(description="Detailed description")


class EvaluationSchema(BaseModel):
    findings: List[FindingSchema] = Field(description="List of security findings", default=[])
    summary: str = Field(description="Overall assessment")