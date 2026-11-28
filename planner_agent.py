"""
Planner Agent - Creates scan plans using OpenAI LLM
"""

import asyncio
from typing import List
from models import ScanPlan, ScanAction
from llm_client import LLMClient, ScanPlanSchema
from config import Config


class PlannerAgent:
    """
    Creates scan plans based on target, scope, and operation context using LLM.
    """

    def __init__(self, available_tools: List[str], available_actions: List[str]):
        self.available_tools = available_tools
        self.available_actions = available_actions
        self.llm_client = LLMClient(agent_name="planner")

    async def create_plan(
        self,
        target: str,
        scope: List[str],
        context_name: str = "Full Pentest",
        context_focus: str = "",
        modification_request: str = "",
    ) -> ScanPlan:
        """
        Create a scan plan for the target using LLM.

        Args:
            target:               Primary target
            scope:                List of in-scope items
            context_name:         Human-readable operation type (e.g. "Recon Only")
            context_focus:        Detailed LLM instructions derived from the chosen context
            modification_request: Optional user-requested modifications

        Returns:
            ScanPlan object
        """
        print("\n🧠 PLANNER AGENT")
        print("-" * 80)
        print(f"Creating scan plan for {target}...")
        print(f"Operation type: {context_name}")

        if modification_request:
            print(f"Considering modifications: {modification_request}")

        try:
            plan_schema = await self._call_llm(
                target, scope, context_name, context_focus, modification_request
            )

            actions = [
                ScanAction(
                    rank=action.rank,
                    action=action.action,
                    tool=action.tool,
                    reason=action.reason,
                )
                for action in plan_schema.actions
            ]

            scan_plan = ScanPlan(
                target=target,
                scope=scope,
                actions=actions,
                context_name=context_name,
                context_focus=context_focus,
            )

            print("✔ Scan plan created by LLM")
            return scan_plan

        except Exception as e:
            print(f"⚠️  LLM call failed: {e}")
            print("   Falling back to default plan...")
            return self._get_default_plan(target, scope, context_name, context_focus)

    async def _call_llm(
        self,
        target: str,
        scope: List[str],
        context_name: str,
        context_focus: str,
        modification_request: str,
    ) -> ScanPlanSchema:
        """Call LLM to generate a context-aware scan plan."""

        system_message = """You are a penetration testing expert creating a reconnaissance and scanning plan.
Your goal is to create a focused, safe plan that exactly matches the requested operation type.

Available tools (Passive Recon — no active probing):
- subfinder      : Subdomain enumeration via certificate transparency and passive APIs
- whois          : Domain registration and ownership lookup
- web_dork       : Passive OSINT via DuckDuckGo dork queries
- dns_records    : Query DNS records — A, MX, TXT, SPF, DMARC, NS, CNAME
- wayback        : Wayback Machine CDX API — historical URL discovery
- github_dork    : Search GitHub for domain references, leaked secrets, or config files
- asn_lookup     : Resolve target IP and look up ASN, CIDR, and network ownership

Available tools (Semi-Passive Recon — light, non-intrusive probing):
- robots_txt     : Fetch robots.txt and linked sitemaps
- web_crawler    : Shallow crawler — 2 levels deep, extracts links and paths
- tech_fingerprint: Identify technologies from headers, HTML meta tags, and response patterns
- ssl_inspect    : SSL/TLS certificate details — SANs, expiry, protocol, cipher
- header_analysis: HTTP response header audit — missing security headers, info disclosure
- waf_detect     : WAF detection via header signatures and a minimal SQLi probe

Available tools (Active Recon — generates network traffic):
- nmap           : Port scanning and service/version detection
- nuclei         : Template-based vulnerability scanning
- ffuf           : Directory and file fuzzing (requires wordlist)

Available actions:
- subdomain_enumeration : Discover subdomains (subfinder)
- whois_lookup          : WHOIS registration info (whois)
- web_dork_search       : DuckDuckGo dork OSINT (web_dork)
- dns_record_lookup     : Query DNS records (dns_records)
- wayback_lookup        : Wayback Machine historical URLs (wayback)
- github_dork_search    : Search GitHub for leaks/references (github_dork)
- asn_ip_lookup         : ASN and IP range lookup (asn_lookup)
- robots_txt_fetch      : Fetch robots.txt and sitemaps (robots_txt)
- web_crawling          : Shallow web crawl for paths (web_crawler)
- tech_fingerprinting   : Identify technology stack (tech_fingerprint)
- ssl_tls_inspection    : Inspect SSL/TLS certificate (ssl_inspect)
- http_header_analysis  : Audit HTTP security headers (header_analysis)
- waf_detection         : Detect WAF presence (waf_detect)
- port_scanning         : Active port scan (nmap)
- vulnerability_scanning: Template-based vuln scan (nuclei)
- directory_fuzzing     : Active directory fuzzing (ffuf)

CRITICAL: You MUST strictly follow the operation focus instructions provided. Do not add actions outside the specified focus."""

        context_block = f"""OPERATION TYPE  : {context_name}
OPERATION FOCUS : {context_focus}""" if context_focus else f"OPERATION TYPE: {context_name}"

        prompt = f"""Target : {target}
Scope  : {', '.join(scope)}

{context_block}

{f'User requested modifications: {modification_request}' if modification_request else ''}

Create a scan plan that strictly follows the operation focus above.
Action count guidance (rank 1 = highest priority):
- Recon Only        → 5-7 actions  (passive tools only)
- Web Assessment    → 6-9 actions  (semi-passive + web active tools)
- Network / Port    → 2-4 actions  (DNS, ASN, nmap)
- Vulnerability     → 3-5 actions  (ssl_inspect, header_analysis, nuclei)
- Full Pentest      → 12-16 actions (ALL passive + semi-passive + active tools)

For Full Pentest, include every relevant tool from the list above — do not omit tools arbitrarily.

Example response format:
{{
  "actions": [
    {{
      "rank": 1,
      "action": "subdomain_enumeration",
      "tool": "subfinder",
      "reason": "Discover subdomains to expand attack surface"
    }},
    {{
      "rank": 2,
      "action": "port_scanning",
      "tool": "nmap",
      "reason": "Identify open ports and services"
    }}
  ]
}}

IMPORTANT: Use "rank" not "priority", always include "reason", and stay within the operation focus."""

        result = await self.llm_client.call_structured(
            prompt=prompt,
            system_message=system_message,
            response_model=ScanPlanSchema,
        )

        return result

    def _get_default_plan(
        self,
        target: str,
        scope: List[str],
        context_name: str = "Full Pentest",
        context_focus: str = "",
    ) -> ScanPlan:
        """Fallback default plan when LLM is unavailable."""

        # Tailor the fallback actions to the operation context
        name = context_name.lower()

        if "recon" in name:
            actions = [
                ScanAction(rank=1,  action="subdomain_enumeration", tool="subfinder",
                           reason="Discover subdomains via passive CT logs and APIs"),
                ScanAction(rank=2,  action="whois_lookup",           tool="whois",
                           reason="Retrieve domain registration and ownership info"),
                ScanAction(rank=3,  action="dns_record_lookup",      tool="dns_records",
                           reason="Enumerate DNS records and check SPF/DMARC email security"),
                ScanAction(rank=4,  action="asn_ip_lookup",          tool="asn_lookup",
                           reason="Identify hosting provider, ASN, and IP ranges"),
                ScanAction(rank=5,  action="web_dork_search",        tool="web_dork",
                           reason="Passive OSINT via DuckDuckGo to find exposed files and paths"),
                ScanAction(rank=6,  action="github_dork_search",     tool="github_dork",
                           reason="Search GitHub for domain references and potential secret leaks"),
                ScanAction(rank=7,  action="wayback_lookup",         tool="wayback",
                           reason="Discover historical URLs via Wayback Machine CDX API"),
            ]
        elif "web" in name:
            actions = [
                ScanAction(rank=1,  action="ssl_tls_inspection",     tool="ssl_inspect",
                           reason="Inspect TLS certificate, SANs, and protocol version"),
                ScanAction(rank=2,  action="http_header_analysis",   tool="header_analysis",
                           reason="Audit security headers and detect information disclosure"),
                ScanAction(rank=3,  action="tech_fingerprinting",    tool="tech_fingerprint",
                           reason="Identify CMS, frameworks, and server technology"),
                ScanAction(rank=4,  action="waf_detection",          tool="waf_detect",
                           reason="Detect WAF presence before active scanning"),
                ScanAction(rank=5,  action="robots_txt_fetch",       tool="robots_txt",
                           reason="Reveal disallowed paths and sitemap structure"),
                ScanAction(rank=6,  action="web_crawling",           tool="web_crawler",
                           reason="Crawl the site to discover links and content paths"),
                ScanAction(rank=7,  action="web_dork_search",        tool="web_dork",
                           reason="Find exposed admin panels, APIs, and sensitive files"),
                ScanAction(rank=8,  action="directory_fuzzing",      tool="ffuf",
                           reason="Actively fuzz for hidden directories and files"),
                ScanAction(rank=9,  action="vulnerability_scanning", tool="nuclei",
                           reason="Scan for web vulnerabilities using community templates"),
            ]
        elif "network" in name or "port" in name:
            actions = [
                ScanAction(rank=1,  action="dns_record_lookup",      tool="dns_records",
                           reason="Enumerate DNS records to map the network infrastructure"),
                ScanAction(rank=2,  action="asn_ip_lookup",          tool="asn_lookup",
                           reason="Identify ASN and IP ranges for network context"),
                ScanAction(rank=3,  action="port_scanning",          tool="nmap",
                           reason="Enumerate open ports and services"),
            ]
        elif "vuln" in name:
            actions = [
                ScanAction(rank=1,  action="ssl_tls_inspection",     tool="ssl_inspect",
                           reason="Check for weak TLS configuration"),
                ScanAction(rank=2,  action="http_header_analysis",   tool="header_analysis",
                           reason="Identify missing security headers"),
                ScanAction(rank=3,  action="vulnerability_scanning", tool="nuclei",
                           reason="Scan for known vulnerabilities with templates"),
            ]
        else:
            # Full pentest default — all tools in logical order
            actions = [
                ScanAction(rank=1,  action="subdomain_enumeration", tool="subfinder",
                           reason="Discover subdomains to expand attack surface"),
                ScanAction(rank=2,  action="whois_lookup",          tool="whois",
                           reason="Retrieve domain registration and ownership info"),
                ScanAction(rank=3,  action="dns_record_lookup",     tool="dns_records",
                           reason="Enumerate DNS records and check email security (SPF/DMARC)"),
                ScanAction(rank=4,  action="asn_ip_lookup",         tool="asn_lookup",
                           reason="Identify ASN, hosting provider, and IP ranges"),
                ScanAction(rank=5,  action="web_dork_search",       tool="web_dork",
                           reason="Passive OSINT — find exposed admin panels, APIs, config files"),
                ScanAction(rank=6,  action="github_dork_search",    tool="github_dork",
                           reason="Search GitHub for domain references and leaked credentials"),
                ScanAction(rank=7,  action="wayback_lookup",        tool="wayback",
                           reason="Discover historical URLs that may reveal removed sensitive content"),
                ScanAction(rank=8,  action="robots_txt_fetch",      tool="robots_txt",
                           reason="Reveal disallowed paths and linked sitemaps"),
                ScanAction(rank=9,  action="ssl_tls_inspection",    tool="ssl_inspect",
                           reason="Inspect TLS certificate validity and cipher strength"),
                ScanAction(rank=10, action="http_header_analysis",  tool="header_analysis",
                           reason="Audit HTTP security headers and detect info disclosure"),
                ScanAction(rank=11, action="tech_fingerprinting",   tool="tech_fingerprint",
                           reason="Identify CMS, frameworks, and server software"),
                ScanAction(rank=12, action="waf_detection",         tool="waf_detect",
                           reason="Detect WAF before active scanning to adjust strategy"),
                ScanAction(rank=13, action="web_crawling",          tool="web_crawler",
                           reason="Crawl site to discover content structure"),
                ScanAction(rank=14, action="port_scanning",         tool="nmap",
                           reason="Enumerate open ports and running services"),
                ScanAction(rank=15, action="directory_fuzzing",     tool="ffuf",
                           reason="Discover hidden directories and files"),
                ScanAction(rank=16, action="vulnerability_scanning",tool="nuclei",
                           reason="Identify known vulnerabilities with community templates"),
            ]

        return ScanPlan(
            target=target,
            scope=scope,
            actions=actions,
            context_name=context_name,
            context_focus=context_focus,
        )