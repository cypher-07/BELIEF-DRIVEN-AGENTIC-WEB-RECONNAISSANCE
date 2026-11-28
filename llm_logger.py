"""
LLM Logger - Logs all LLM interactions to file with token counting and cost estimation.

Token estimation:
  Local (tiktoken-free) : characters / 4  (standard GPT approximation)
  OpenAI actual         : same estimate — real usage requires the API response object

OpenAI pricing (per 1 000 tokens, updated 2024):
  gpt-4            : $0.03 input  / $0.06 output
  gpt-4-turbo      : $0.01 input  / $0.03 output
  gpt-4o           : $0.005 input / $0.015 output
  gpt-3.5-turbo    : $0.0005 input / $0.0015 output
"""

import os
import json
from datetime import datetime
from pathlib import Path
from config import Config


# ---------------------------------------------------------------------------
# Pricing table  (input_per_1k, output_per_1k)  USD
# ---------------------------------------------------------------------------
OPENAI_PRICING = {
    "gpt-4":            (0.03,   0.06),
    "gpt-4-0613":       (0.03,   0.06),
    "gpt-4-turbo":      (0.01,   0.03),
    "gpt-4-turbo-preview": (0.01, 0.03),
    "gpt-4o":           (0.005,  0.015),
    "gpt-4o-mini":      (0.00015, 0.0006),
    "gpt-3.5-turbo":    (0.0005, 0.0015),
    "gpt-3.5-turbo-0125": (0.0005, 0.0015),
}

# Fallback pricing if model not found
DEFAULT_PRICING = (0.01, 0.03)


def _chars_to_tokens(chars: int) -> int:
    """Estimate token count from character count (chars / 4 is the standard GPT approximation)."""
    return max(1, chars // 4)


def _get_pricing(model: str):
    """Return (input_per_1k, output_per_1k) for the given model."""
    model_lower = model.lower()
    for key, pricing in OPENAI_PRICING.items():
        if key in model_lower:
            return pricing
    return DEFAULT_PRICING


class LLMLogger:
    """
    Logger for LLM interactions.
    Tracks prompt/response character counts, estimates tokens, and calculates OpenAI costs.
    """

    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_file  = self.log_dir / f"llm_interactions_{timestamp}.log"
        self.json_file = self.log_dir / f"llm_interactions_{timestamp}.json"

        with open(self.json_file, "w") as f:
            json.dump([], f)

        try:
            rel_path = self.log_file.relative_to(Path.cwd())
            print(f"✔ LLM logging: {rel_path}")
        except ValueError:
            print(f"✔ LLM logging: {self.log_file}")

    def log_interaction(
        self,
        agent: str,
        system_message: str,
        prompt: str,
        response: str,
        success: bool = True,
        error: str = None,
        model: str = None,
        backend: str = None,          # "openai" | "ollama" | None
    ):
        prompt_chars   = len(prompt) + len(system_message or "")
        response_chars = len(response) if response else 0

        log_entry = {
            "timestamp":      datetime.now().isoformat(),
            "agent":          agent,
            "model":          model or Config.OPENAI_MODEL,
            "backend":        backend or "openai",
            "success":        success,
            "system_message": system_message,
            "prompt":         prompt,
            "response":       response,
            "error":          error,
            "prompt_chars":   prompt_chars,
            "response_chars": response_chars,
            "prompt_tokens":   _chars_to_tokens(prompt_chars),
            "response_tokens": _chars_to_tokens(response_chars),
        }

        self._write_text_log(log_entry)
        self._append_json_log(log_entry)

    def _write_text_log(self, entry: dict):
        with open(self.log_file, "a", encoding="utf-8") as f:
            f.write("\n" + "=" * 80 + "\n")
            f.write(f"TIMESTAMP : {entry['timestamp']}\n")
            f.write(f"AGENT     : {entry['agent']}\n")
            f.write(f"BACKEND   : {entry['backend']}  ({entry['model']})\n")
            f.write(f"SUCCESS   : {entry['success']}\n")
            f.write(f"TOKENS    : prompt~{entry['prompt_tokens']:,}  response~{entry['response_tokens']:,}\n")
            if entry["error"]:
                f.write(f"ERROR     : {entry['error']}\n")
            f.write("\n" + "-" * 80 + "\n")
            f.write("SYSTEM MESSAGE:\n")
            f.write(entry["system_message"] or "(none)")
            f.write("\n\n" + "-" * 80 + "\n")
            f.write("PROMPT:\n")
            f.write(entry["prompt"])
            f.write("\n\n" + "-" * 80 + "\n")
            f.write("RESPONSE:\n")
            f.write(entry["response"] or "(empty)")
            f.write("\n" + "=" * 80 + "\n\n")

    def _append_json_log(self, entry: dict):
        try:
            with open(self.json_file, "r") as f:
                data = json.load(f)
            data.append(entry)
            with open(self.json_file, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to write JSON log: {e}")

    def get_stats(self) -> dict:
        try:
            with open(self.json_file, "r") as f:
                data = json.load(f)
        except Exception:
            return {}

        if not data:
            return {}

        total_calls      = len(data)
        successful_calls = sum(1 for e in data if e["success"])
        failed_calls     = total_calls - successful_calls

        # Group by (backend, model) — each unique pair gets its own row
        groups: dict = {}
        for entry in data:
            backend = entry.get("backend") or "openai"
            model   = entry.get("model")   or Config.OPENAI_MODEL
            key     = (backend, model)
            if key not in groups:
                groups[key] = {"calls": 0, "prompt_tokens": 0, "response_tokens": 0}
            row = groups[key]
            row["calls"] += 1
            row["prompt_tokens"]   += entry.get("prompt_tokens",   _chars_to_tokens(entry.get("prompt_chars",   entry.get("prompt_length",   0))))
            row["response_tokens"] += entry.get("response_tokens", _chars_to_tokens(entry.get("response_chars",  entry.get("response_length", 0))))

        # Annotate each group with cost (openai) or free (ollama/local)
        openai_total_cost = 0.0
        for (backend, model_name), row in groups.items():
            row["total_tokens"] = row["prompt_tokens"] + row["response_tokens"]
            if backend == "openai":
                input_price, output_price = _get_pricing(model_name)
                row["pricing"]         = f"${input_price}/1k input, ${output_price}/1k output"
                row["input_cost_usd"]  = (row["prompt_tokens"]   / 1000) * input_price
                row["output_cost_usd"] = (row["response_tokens"] / 1000) * output_price
                row["total_cost_usd"]  = row["input_cost_usd"] + row["output_cost_usd"]
                openai_total_cost     += row["total_cost_usd"]
            else:
                row["pricing"]         = "free (local)"
                row["input_cost_usd"]  = 0.0
                row["output_cost_usd"] = 0.0
                row["total_cost_usd"]  = 0.0

        grand_prompt   = sum(r["prompt_tokens"]   for r in groups.values())
        grand_response = sum(r["response_tokens"] for r in groups.values())

        agents: dict = {}
        for entry in data:
            agents[entry["agent"]] = agents.get(entry["agent"], 0) + 1

        return {
            "total_calls":           total_calls,
            "successful_calls":      successful_calls,
            "failed_calls":          failed_calls,
            "groups":                {f"{b}/{m}": v for (b, m), v in groups.items()},
            "grand_prompt_tokens":   grand_prompt,
            "grand_response_tokens": grand_response,
            "grand_total_tokens":    grand_prompt + grand_response,
            "openai_total_cost_usd": openai_total_cost,
            "calls_by_agent":        agents,
        }

    def print_stats(self):
        stats = self.get_stats()
        if not stats:
            print("No LLM interaction stats available")
            return

        sep  = "=" * 80
        dash = "-" * 60
        print(f"\n{sep}")
        print("LLM USAGE STATISTICS")
        print(sep)
        print(f"API Calls  : {stats['total_calls']}  "
              f"(v {stats['successful_calls']} succeeded, "
              f"x {stats['failed_calls']} failed)")
        print()

        for key, row in stats["groups"].items():
            backend, model_name = key.split("/", 1)
            label = f"[{backend.upper()}] {model_name}"
            print(f"  {label}")
            print(f"  {dash}")
            print(f"    {'Calls':<28} {row['calls']:>10,}")
            print(f"    {'Prompt tokens':<28} {row['prompt_tokens']:>10,}")
            print(f"    {'Response tokens':<28} {row['response_tokens']:>10,}")
            print(f"    {'Total tokens':<28} {row['total_tokens']:>10,}")
            if backend == "openai":
                print(f"    {'Pricing':<28} {row['pricing']}")
                print(f"    {'Est. input cost':<28} ${row['input_cost_usd']:>9.4f}")
                print(f"    {'Est. output cost':<28} ${row['output_cost_usd']:>9.4f}")
                print(f"    {'Est. total cost':<28} ${row['total_cost_usd']:>9.4f}")
            else:
                print(f"    {'Cost':<28} {'free (local)':>10}")
            print()

        print(f"  GRAND TOTAL TOKENS : {stats['grand_total_tokens']:,}")
        print(f"  OPENAI COST TOTAL  : ${stats['openai_total_cost_usd']:.4f}")
        print()
        print("Calls by agent:")
        for agent, count in stats["calls_by_agent"].items():
            print(f"  {agent:<20} {count:>4} call(s)")
        print(sep + "\n")


# ---------------------------------------------------------------------------
# Global logger instance
# ---------------------------------------------------------------------------
_logger = None


def get_logger(log_dir: str = None) -> LLMLogger:
    """Return the current global logger, creating a default one if needed."""
    global _logger
    if _logger is None:
        _logger = LLMLogger(log_dir=log_dir if log_dir else "logs")
    return _logger


def log_llm_interaction(
    agent: str,
    system_message: str,
    prompt: str,
    response: str,
    success: bool = True,
    error: str = None,
    model: str = None,
    backend: str = None,
):
    """Convenience function. Always uses the current global _logger."""
    global _logger
    if _logger is None:
        _logger = LLMLogger(log_dir="logs")
    _logger.log_interaction(agent, system_message, prompt, response, success, error, model=model, backend=backend)