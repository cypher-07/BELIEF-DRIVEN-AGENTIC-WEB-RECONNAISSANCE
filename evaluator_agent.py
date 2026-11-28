"""
Evaluator Agent - Evaluates and ranks findings using OpenAI LLM
"""

import asyncio
from typing import List
from models import Finding, ToolLog
from llm_client import LLMClient, EvaluationSchema


class EvaluatorAgent:
    """
    Evaluates scan results and ranks important findings using LLM
    """
    
    def __init__(self):
        self.llm_client = LLMClient(agent_name="evaluator")
    
    async def evaluate(self, tool_logs: List[ToolLog]) -> List[Finding]:
        """
        Evaluate tool logs and extract important findings
        
        Args:
            tool_logs: All tool execution logs
            
        Returns:
            List of ranked findings
        """
        print("\nðŸ“Š EVALUATOR AGENT")
        print("-" * 80)
        print("Evaluating scan results...")
        
        try:
            # Call LLM for evaluation
            evaluation = await self._call_llm(tool_logs)
            
            # Convert to our Finding model
            findings = [
                Finding(
                    rank=i + 1,
                    severity=f.severity,
                    title=f.title,
                    target=f.target,
                    description=f.description
                )
                for i, f in enumerate(evaluation.findings)
            ]
            
            print(f"âœ“ LLM identified {len(findings)} important findings")
            return findings
            
        except Exception as e:
            print(f"âš ï¸  LLM evaluation failed: {e}")
            print("   Falling back to basic evaluation...")
            return self._basic_evaluation(tool_logs)
    
    async def _call_llm(self, tool_logs: List[ToolLog]) -> EvaluationSchema:
        """
        Use LLM to evaluate findings
        """
        system_message = """You are a security analyst evaluating penetration testing results.
Your task is to identify the most important security findings from tool outputs.

Focus on:
- Exposed administrative interfaces
- Missing security headers
- Known vulnerabilities
- Information disclosure
- Misconfigurations

Rank findings by severity: Critical, High, Medium, Low, Info"""

        # Prepare tool outputs summary
        outputs_summary = []
        for log in tool_logs[:20]:  # Limit to avoid token limits
            outputs_summary.append(f"Tool: {log.tool_name} on {log.target}")
            outputs_summary.append(f"Output:\n{log.output[:500]}\n")
        
        prompt = f"""Analyze these security tool outputs and identify important findings:

{''.join(outputs_summary)}

Identify all security findings, rank them by severity, and provide clear descriptions."""

        # Call LLM
        result = await self.llm_client.call_structured(
            prompt=prompt,
            system_message=system_message,
            response_model=EvaluationSchema
        )
        
        return result
    
    def _basic_evaluation(self, tool_logs: List[ToolLog]) -> List[Finding]:
        """
        Fallback basic evaluation if LLM fails
        """
        findings = []
        
        # Look through logs for interesting patterns
        for log in tool_logs:
            
            # Check for admin panels
            if "admin" in log.output.lower():
                findings.append(Finding(
                    rank=len(findings) + 1,
                    severity="High",
                    title="Admin panel discovered",
                    target=log.target,
                    description="Administrative interface found, potential entry point"
                ))
            
            # Check for missing security headers
            if "x-frame-options" in log.output.lower() and "missing" in log.output.lower():
                findings.append(Finding(
                    rank=len(findings) + 1,
                    severity="Low",
                    title="Missing security header",
                    target=log.target,
                    description="X-Frame-Options header not present"
                ))
            
            # Check for WordPress
            if "wordpress" in log.output.lower():
                findings.append(Finding(
                    rank=len(findings) + 1,
                    severity="Info",
                    title="WordPress detected",
                    target=log.target,
                    description="WordPress CMS identified, check for plugin vulnerabilities"
                ))
        
        # Sort by severity
        severity_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3, "Info": 4}
        findings.sort(key=lambda x: severity_order.get(x.severity, 5))
        
        # Re-rank
        for i, finding in enumerate(findings):
            finding.rank = i + 1
        
        return findings