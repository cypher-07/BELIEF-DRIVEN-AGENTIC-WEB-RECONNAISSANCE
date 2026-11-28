"""
belief_driven_planner.py
========================
Replaces the fixed LLM planner with a Belief-Driven (Greedy EIG) selector.

Integrates with the existing agentic system:
  - Drop-in replacement for PlannerAgent in main.py
  - Works alongside existing ToolExecutor and ParserAgent
  - Updates BeliefState after each tool execution
  - Selects next tool by max (EIG - lambda*cost_norm), lambda=1
  - Applies stopping criteria before selecting next tool
  - Emits metrics via ScanMetrics

Usage in main.py (B3 integration):

  from belief_driven_planner import BeliefDrivenPlanner

  # Replace:
  self.planner = PlannerAgent(...)

  # With:
  self.planner = BeliefDrivenPlanner()

Then replace step3_execution_loop() with:

  await self.planner.execute_belief_driven(
      target=self.primary_target,
      executor=self.executor,
      db=self.db,
      folder_manager=self.folder_manager,
      metrics=self.metrics,
  )
"""

import asyncio
import time
from typing import Optional

from bayesian_network import BayesianNetwork
from belief_state import BeliefState, TOOL_POOL, RESOLUTION_THRESHOLD
from metrics import ScanMetrics


# Mapping from abstract tool IDs to concrete tool names used by ToolExecutor
TOOL_ID_TO_NAME = {
    "a1_whois":           "whois",
    "a2_dns_lookup":      "dns_lookup",
    "a3_robots_txt":      "robots_txt",
    "a4_ssl_check":       "ssl_check",
    "a5_security_txt":    "security_txt",
    "a6_web_dork":        "web_dork",
    "a7_wappalyzer":      "wappalyzer",
    "a8_favup":           "favup",
    "a9_subfinder":       "subfinder",
    "a10_httpx":          "httpx",
    "a11_nmap_quick":     "nmap_quick",
    "a12_wpscan":         "wpscan",
    "a13_droopescan":     "droopescan",
    "a14_joomscan":       "joomscan",
    "a15_cmseek":         "cmseek",
    "a16_wafw00f":        "wafw00f",
    "a17_oauth_probe":    "oauth_probe",
    "a18_nuclei_generic": "nuclei_generic",
    "a19_nuclei_cms":     "nuclei_cms",
    "a20_testssl":        "testssl",
    "a21_nmap_full":      "nmap_full",
    "a22_ffuf":           "ffuf",
}

TOOL_NAME_TO_ID = {v: k for k, v in TOOL_ID_TO_NAME.items()}

# Mapping from tool output → configuration variable observations
# The parser extracts these; this maps tool → which variables it can resolve
TOOL_VARIABLE_MAP = {
    "a1_whois":           ["C2", "C3"],
    "a2_dns_lookup":      ["C2", "C3", "C4"],
    "a3_robots_txt":      ["C1", "C11", "C12"],
    "a4_ssl_check":       ["C3", "C8"],
    "a5_security_txt":    ["C9", "C10"],
    "a6_web_dork":        ["C1", "C3", "C5", "C7", "C9", "C11", "C12"],
    "a7_wappalyzer":      ["C1", "C3", "C5", "C6"],
    "a8_favup":           ["C2", "C3"],
    "a9_subfinder":       ["C2", "C3"],
    "a10_httpx":          ["C1", "C3", "C4", "C5", "C6", "C10"],
    "a11_nmap_quick":     ["C3", "C4", "C8"],
    "a12_wpscan":         ["C1", "C11", "C12"],
    "a13_droopescan":     ["C1", "C11"],
    "a14_joomscan":       ["C1", "C11", "C12"],
    "a15_cmseek":         ["C1"],
    "a16_wafw00f":        ["C4"],
    "a17_oauth_probe":    ["C9"],
    "a18_nuclei_generic": ["C1", "C4", "C10", "C11"],
    "a19_nuclei_cms":     ["C1", "C11", "C12"],
    "a20_testssl":        ["C8", "C10"],
    "a21_nmap_full":      ["C3", "C4", "C6", "C8"],
    "a22_ffuf":           ["C7", "C11", "C12"],
}


class BeliefDrivenPlanner:
    """
    Greedy EIG-based tool selector (Belief-Driven policy).

    At each step:
      1. Compute (EIG - lambda*cost_norm), lambda=1, for all remaining tools
      2. Select the highest-scoring tool
      3. Execute it
      4. Parse output for configuration observations
      5. Update belief state
      6. Check stopping criteria → stop or repeat

    This replaces the LLM PlannerAgent's fixed-order plan.
    """

    def __init__(self, epsilon: float = RESOLUTION_THRESHOLD):
        self.network  = BayesianNetwork()
        self.epsilon  = epsilon
        self.belief   = None   # initialised per target in execute_belief_driven

    def reset(self):
        """Reset belief state for a new target."""
        self.belief = BeliefState(self.network)

    async def execute_belief_driven(self,
                                    target: str,
                                    executor,       # ToolExecutor instance
                                    db,             # Database instance
                                    folder_manager,
                                    metrics: ScanMetrics,
                                    llm_parser=None,  # optional ParserAgent
                                    ) -> BeliefState:
        """
        Full belief-driven scan loop for one target.

        Args:
            target:         domain to scan
            executor:       ToolExecutor instance (existing system)
            db:             Database instance (existing system)
            folder_manager: ScanFolderManager instance
            metrics:        ScanMetrics instance (records all data)
            llm_parser:     optional ParserAgent for richer output parsing

        Returns:
            Final BeliefState after scan completes.
        """
        self.reset()

        print(f"\n🔵 BELIEF-DRIVEN SCAN: {target}")
        print("-" * 60)

        remaining_tools = list(TOOL_POOL.keys())
        step = 0
        budget_used = 0.0

        while True:
            step += 1

            # ── Stopping criteria ──────────────────────────────────────────
            stop, reason = self.belief.should_stop(
                remaining_tools=remaining_tools,
                epsilon=self.epsilon,
                budget_used=budget_used,
            )
            if stop:
                print(f"\n  ⏹  Stopped at step {step}: {reason}")
                break

            # ── EIG scoring ────────────────────────────────────────────────
            scores = {
                t: self.belief.get_eig_score(t, self.epsilon)
                for t in remaining_tools
                if t not in self.belief.executed_tools
            }

            result = self.belief.select_next_tool(remaining_tools, self.epsilon)
            if result is None:
                print(f"\n  ⏹  No tool with positive EIG — stopping")
                break

            tool_id, score = result

            # Record EIG scores for Table 5
            metrics.record_eig_scores(step, scores, tool_id)

            # ── Execute tool ───────────────────────────────────────────────
            tool_name = TOOL_ID_TO_NAME[tool_id]
            print(f"\n  Step {step}: {tool_id} ({tool_name})  score(EIG-λc)={score:.4f}")

            t_start = time.time()
            log = await executor.execute(
                tool=tool_name,
                action=tool_id,
                target=target,
            )
            duration = time.time() - t_start

            db.add_tool_log(log)
            folder_manager.save_tool_output(
                tool=tool_name, target=target, output=log.output
            )

            self.belief.executed_tools.add(tool_id)
            remaining_tools = [t for t in remaining_tools
                               if t != tool_id
                               and t not in self.belief.executed_tools]
            budget_used += TOOL_POOL[tool_id]["cost"]

            # ── Parse output → observations ────────────────────────────────
            observations = await self._parse_observations(
                tool_id=tool_id,
                tool_output=log.output,
                target=target,
                llm_parser=llm_parser,
            )

            # ── Update belief state ────────────────────────────────────────
            for var, val in observations.items():
                self.belief.update(var, val)
                print(f"     → {var} = {val}")

            # Record belief snapshot (for trajectory plot)
            metrics.record_belief_state(
                step=step,
                tool_id=tool_id,
                uncertainties=self.belief.get_all_uncertainties(),
                coverage=self.belief.coverage(),
            )

            # Record tool execution
            metrics.record_tool(
                step=step,
                tool_id=tool_id,
                tool_name=tool_name,
                success=log.success,
                duration_s=duration,
                observations=observations,
            )

            self.belief.log_tool_execution(tool_id, observations, score)

            # Print coverage progress
            print(f"     Coverage: {self.belief.resolved_count()}/12 "
                  f"({self.belief.coverage():.0%})")

        # ── Finalise ───────────────────────────────────────────────────────
        self.belief.print_beliefs()
        metrics.set_resolved_config(
            {var: self.belief.get_resolved_value(var) for var in ["C1","C2","C3","C4","C5","C6","C7","C8","C9","C10","C11","C12"]}
        )

        return self.belief

    async def _parse_observations(self,
                                   tool_id: str,
                                   tool_output: str,
                                   target: str,
                                   llm_parser=None) -> dict[str, str]:
        """
        Parse tool output to extract configuration variable observations.

        Strategy:
          1. Use LLM parser if available (richer, handles varied output formats)
          2. Fall back to rule-based heuristics

        Returns: {variable: observed_value}
        """
        if llm_parser is not None:
            try:
                return await self._llm_parse(
                    tool_id, tool_output, target, llm_parser
                )
            except Exception:
                pass

        return self._rule_parse(tool_id, tool_output)

    async def _llm_parse(self, tool_id: str, output: str,
                          target: str, llm_parser) -> dict[str, str]:
        """Use LLM to extract configuration observations from tool output."""
        from bayesian_network import DOMAINS

        coverable_vars = TOOL_VARIABLE_MAP.get(tool_id, [])
        if not coverable_vars:
            return {}

        var_descriptions = {
            "C1":  f"CMS — one of: {DOMAINS['C1']}",
            "C2":  f"Hosting — one of: {DOMAINS['C2']}",
            "C3":  f"CDN — one of: {DOMAINS['C3']}",
            "C4":  f"WAF — one of: {DOMAINS['C4']}",
            "C5":  f"Frontend framework — one of: {DOMAINS['C5']}",
            "C6":  f"Backend language — one of: {DOMAINS['C6']}",
            "C7":  f"API type — one of: {DOMAINS['C7']}",
            "C8":  f"TLS version — one of: {DOMAINS['C8']}",
            "C9":  f"Auth mechanism — one of: {DOMAINS['C9']}",
            "C10": f"Security header completeness — one of: {DOMAINS['C10']}",
            "C11": f"Admin panel exposure — one of: {DOMAINS['C11']}",
            "C12": f"Sensitive file exposure — one of: {DOMAINS['C12']}",
        }

        vars_to_extract = {v: var_descriptions[v] for v in coverable_vars}

        prompt = f"""Analyse this {tool_id} output for target {target}.

Extract ONLY values you can determine with high confidence.
Output ONLY a JSON object like: {{"C1": "WordPress", "C3": "Cloudflare"}}
If a variable cannot be determined, omit it entirely.

Variables to extract:
{chr(10).join(f"  {k}: {v}" for k,v in vars_to_extract.items())}

Tool output:
{output[:2000]}"""

        try:
            response = await llm_parser.llm_client.call(
                prompt=prompt,
                system_message="You are a security tool output parser. "
                               "Extract configuration facts. "
                               "Return ONLY valid JSON, no explanation."
            )
            import json, re
            match = re.search(r'\{[^}]+\}', response, re.DOTALL)
            if match:
                raw = json.loads(match.group())
                # Validate values against domains
                from bayesian_network import DOMAINS
                valid = {}
                for var, val in raw.items():
                    if var in DOMAINS and val in DOMAINS[var]:
                        valid[var] = val
                return valid
        except Exception:
            pass
        return {}

    def _rule_parse(self, tool_id: str, output: str) -> dict[str, str]:
        """
        Rule-based fallback parser. Fast, deterministic, no LLM needed.
        Covers the most common definitive signals.
        """
        obs = {}
        out = output.lower()

        # ── C1: CMS ───────────────────────────────────────────────────────
        if tool_id in ("a3_robots_txt", "a7_wappalyzer", "a10_httpx",
                        "a12_wpscan", "a15_cmseek"):
            if "wordpress" in out or "wp-content" in out:
                obs["C1"] = "WordPress"
            elif "joomla" in out or "/administrator/" in out:
                obs["C1"] = "Joomla"
            elif "drupal" in out or "sites/default" in out:
                obs["C1"] = "Drupal"

        # ── C3: CDN ───────────────────────────────────────────────────────
        if tool_id in ("a1_whois", "a2_dns_lookup", "a4_ssl_check",
                        "a10_httpx", "a11_nmap_quick"):
            if "cloudflare" in out:
                obs["C3"] = "Cloudflare"
            elif "amazonaws" in out or "amazon" in out or "cloudfront" in out:
                obs["C3"] = "Amazon S3"
            elif "google" in out or "gcp" in out:
                obs["C3"] = "Google Cloud"

        # ── C4: WAF ───────────────────────────────────────────────────────
        if tool_id in ("a2_dns_lookup", "a10_httpx", "a11_nmap_quick",
                        "a16_wafw00f"):
            if "cloudflare" in out and "cf-ray" in out:
                obs["C4"] = "CF WAF"
            elif "aws waf" in out or "awswaf" in out:
                obs["C4"] = "AWS WAF"
            elif "akamai" in out:
                obs["C4"] = "Akamai"
            elif "no waf" in out or "not detected" in out:
                obs["C4"] = "None"

        # ── C6: Backend ───────────────────────────────────────────────────
        if tool_id in ("a7_wappalyzer", "a10_httpx", "a21_nmap_full"):
            if "x-powered-by: php" in out or "phpsessid" in out:
                obs["C6"] = "PHP"
            elif "django" in out or "flask" in out or "gunicorn" in out:
                obs["C6"] = "Python"
            elif "jsessionid" in out or "tomcat" in out:
                obs["C6"] = "Java"
            elif "express" in out or "_next/" in out or "x-powered-by: next" in out:
                obs["C6"] = "Node.js"
            elif "passenger" in out or "puma" in out or "x-runtime" in out:
                obs["C6"] = "Ruby"

        # ── C8: TLS ───────────────────────────────────────────────────────
        if tool_id in ("a4_ssl_check", "a11_nmap_quick", "a20_testssl",
                        "a21_nmap_full"):
            if "tlsv1.3" in out or "tls 1.3" in out:
                obs["C8"] = "TLS 1.3"
            elif "tlsv1.2" in out or "tls 1.2" in out:
                obs["C8"] = "TLS 1.2"
            elif "ssl error" in out or "connection refused" in out:
                obs["C8"] = "None"

        # ── C10: Security headers ─────────────────────────────────────────
        if tool_id in ("a10_httpx", "a18_nuclei_generic", "a20_testssl"):
            headers = ["strict-transport-security", "content-security-policy",
                       "x-frame-options", "x-content-type-options",
                       "referrer-policy", "permissions-policy"]
            found = sum(1 for h in headers if h in out)
            if found == len(headers):
                obs["C10"] = "Full"
            elif found > 0:
                obs["C10"] = "Partial"
            elif "missing" in out and "header" in out:
                obs["C10"] = "Missing"

        # ── C11: Admin panel ──────────────────────────────────────────────
        if tool_id in ("a3_robots_txt", "a12_wpscan", "a13_droopescan",
                        "a14_joomscan", "a18_nuclei_generic", "a22_ffuf"):
            if "wp-admin" in out or "/administrator" in out or "/admin" in out:
                if "403" in out or "401" in out:
                    obs["C11"] = "Hidden"
                elif "200" in out or "login" in out:
                    obs["C11"] = "Exposed"

        # ── C12: Sensitive files ──────────────────────────────────────────
        if tool_id in ("a3_robots_txt", "a12_wpscan", "a14_joomscan",
                        "a19_nuclei_cms", "a22_ffuf"):
            if any(f in out for f in ["readme.html", ".env", ".git/head",
                                       "changelog.txt", "configuration.php"]):
                if "200" in out:
                    obs["C12"] = "Exposed"
                elif "403" in out or "401" in out:
                    obs["C12"] = "Hidden"

        return obs
