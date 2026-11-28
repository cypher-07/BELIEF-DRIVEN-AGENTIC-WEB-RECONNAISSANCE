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
    Creates scan plans based on target and scope using LLM
    """
    
    def __init__(self, available_tools: List[str], available_actions: List[str]):
        self.available_tools = available_tools
        self.available_actions = available_actions
        self.llm_client = LLMClient(agent_name="planner")
    
    async def create_plan(self, target: str, scope: List[str], 
                         modification_request: str = "") -> ScanPlan:
        """
        Create a scan plan for the target using LLM
        
        Args:
            target: Primary target
            scope: List of in-scope items
            modification_request: Optional modifications from user
            
        Returns:
            ScanPlan object
        """
        print("\n🧠 PLANNER AGENT")
        print("-" * 80)
        print(f"Creating scan plan for {target}...")
        
        if modification_request:
            print(f"Considering modifications: {modification_request}")
        
        try:
            # Call LLM to generate plan
            plan_schema = await self._call_llm(target, scope, modification_request)
            
            # Convert to our models
            actions = [
                ScanAction(
                    rank=action.rank,
                    action=action.action,
                    tool=action.tool,
                    reason=action.reason
                )
                for action in plan_schema.actions
            ]
            
            scan_plan = ScanPlan(
                target=target,
                scope=scope,
                actions=actions
            )
            
            print("✓ Scan plan created by LLM")
            return scan_plan
            
        except Exception as e:
            print(f"⚠️  LLM call failed: {e}")
            print("   Falling back to default plan...")
            return self._get_default_plan(target, scope)
    
    async def _call_llm(self, target: str, scope: List[str], 
                       modification_request: str) -> ScanPlanSchema:
        """
        Call LLM to generate scan plan
        """
        system_message = """You are a penetration testing expert creating a reconnaissance and scanning plan.
Your goal is to create a focused, safe plan to discover and assess the security posture of a target.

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
- subdomain_enumeration : subfinder
- whois_lookup          : whois
- web_dork_search       : web_dork
- dns_record_lookup     : dns_records
- wayback_lookup        : wayback
- github_dork_search    : github_dork
- asn_ip_lookup         : asn_lookup
- robots_txt_fetch      : robots_txt
- web_crawling          : web_crawler
- tech_fingerprinting   : tech_fingerprint
- ssl_tls_inspection    : ssl_inspect
- http_header_analysis  : header_analysis
- waf_detection         : waf_detect
- port_scanning         : nmap
- vulnerability_scanning: nuclei
- directory_fuzzing     : ffuf

Action count guidance (rank 1 = highest priority):
- Recon Only     → 5-7 actions  (passive tools only)
- Web Assessment → 6-9 actions  (semi-passive + web active tools)
- Network / Port → 2-4 actions  (DNS, ASN, nmap)
- Vulnerability  → 3-5 actions  (ssl_inspect, header_analysis, nuclei)
- Full Pentest   → 12-16 actions (ALL passive + semi-passive + active tools — do not omit tools arbitrarily)"""

        prompt = f"""Target: {target}
Scope: {', '.join(scope)}

{f'User requested modifications: {modification_request}' if modification_request else ''}

Create a scan plan that:
1. Starts with passive recon (subdomain enumeration, WHOIS, DNS, ASN)
2. Continues with semi-passive (SSL, headers, tech fingerprint, WAF detection)
3. Finishes with active scanning (port scan, vuln scan, directory fuzzing)
4. Prioritises safety and efficiency
5. Respects the defined scope

Return a list of actions ranked by priority (rank 1 is highest priority).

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
      "action": "dns_record_lookup",
      "tool": "dns_records",
      "reason": "Map DNS records and check for missing SPF/DMARC"
    }}
  ]
}}

IMPORTANT: Use "rank" not "priority", always include "reason", and only use tools and actions from the lists above."""

        # Call LLM with structured output
        result = await self.llm_client.call_structured(
            prompt=prompt,
            system_message=system_message,
            response_model=ScanPlanSchema
        )
        
        return result
    
    def _get_default_plan(self, target: str, scope: List[str]) -> ScanPlan:
        """Fallback default plan if LLM fails."""
        actions = [
            ScanAction(rank=1,  action="subdomain_enumeration", tool="subfinder",
                       reason="Discover subdomains to expand attack surface"),
            ScanAction(rank=2,  action="whois_lookup",          tool="whois",
                       reason="Retrieve domain registration and ownership info"),
            ScanAction(rank=3,  action="dns_record_lookup",     tool="dns_records",
                       reason="Enumerate DNS records and check email security (SPF/DMARC)"),
            ScanAction(rank=4,  action="asn_ip_lookup",         tool="asn_lookup",
                       reason="Identify ASN, hosting provider, and IP ranges"),
            ScanAction(rank=5,  action="ssl_tls_inspection",    tool="ssl_inspect",
                       reason="Inspect TLS certificate validity and cipher strength"),
            ScanAction(rank=6,  action="http_header_analysis",  tool="header_analysis",
                       reason="Audit HTTP security headers and detect info disclosure"),
            ScanAction(rank=7,  action="port_scanning",         tool="nmap",
                       reason="Enumerate open ports and running services"),
            ScanAction(rank=8,  action="vulnerability_scanning",tool="nuclei",
                       reason="Identify known vulnerabilities with community templates"),
        ]

        return ScanPlan(target=target, scope=scope, actions=actions)