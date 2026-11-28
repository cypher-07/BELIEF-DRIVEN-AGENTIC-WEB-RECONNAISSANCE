"""
Simple in-memory database for targets, scope, and logs
Easy to understand and debug
"""

from typing import List, Optional
import pandas as pd
from models import Target, ToolLog, Finding


class Database:
    """Simple database to store all scan data"""
    
    def __init__(self):
        # Scope configuration
        self.scope: List[str] = []
        self.out_of_scope: List[str] = []
        
        # Target tracking
        self.targets: List[Target] = []
        
        # Execution logs
        self.tool_logs: List[ToolLog] = []
        
        # Findings
        self.findings: List[Finding] = []
        
        # Available tools and actions
        self.available_tools = [
            # Passive recon
            "subfinder",
            "whois",
            "web_dork",
            "dns_records",
            "wayback",
            "github_dork",
            "asn_lookup",
            # Semi-passive recon
            "robots_txt",
            "web_crawler",
            "tech_fingerprint",
            "ssl_inspect",
            "header_analysis",
            "waf_detect",
            # Active recon
            "nmap",
            "nuclei",
            "ffuf",
        ]

        self.available_actions = [
            "subdomain_enumeration",
            "whois_lookup",
            "web_dork_search",
            "dns_record_lookup",
            "wayback_lookup",
            "github_dork_search",
            "asn_ip_lookup",
            "robots_txt_fetch",
            "web_crawling",
            "tech_fingerprinting",
            "ssl_tls_inspection",
            "http_header_analysis",
            "waf_detection",
            "port_scanning",
            "vulnerability_scanning",
            "directory_fuzzing",
        ]
    
    def _normalize_url(self, url: str) -> str:
        """
        Normalize URL for consistency
        - Remove http:// and https:// prefixes
        - Remove www. prefix
        - Convert to lowercase
        """
        url = url.lower().strip()
        
        # Remove protocol
        if url.startswith('https://'):
            url = url[8:]
        elif url.startswith('http://'):
            url = url[7:]
        
        # Remove www. prefix
        if url.startswith('www.'):
            url = url[4:]
        
        # Remove trailing slash
        url = url.rstrip('/')
        
        return url
    
    def add_target(self, url: str, discovered_by: Optional[str] = None) -> Target:
        """Add a new target to the database"""
        # Normalize the URL
        normalized_url = self._normalize_url(url)
        
        # Check if already exists (after normalization)
        if self.target_exists(normalized_url):
            return None
        
        target = Target(url=normalized_url, discovered_by=discovered_by)
        self.targets.append(target)
        print(f"  + Added target: {normalized_url}")
        return target
    
    def get_unchecked_targets(self) -> List[Target]:
        """Get all targets that haven't been checked yet"""
        return [t for t in self.targets if not t.checked]
    
    def target_exists(self, url: str) -> bool:
        """Check if a target already exists (checks normalized version)"""
        normalized_url = self._normalize_url(url)
        return any(self._normalize_url(t.url) == normalized_url for t in self.targets)
    
    def mark_target_checked(self, url: str):
        """Mark a target as checked"""
        normalized_url = self._normalize_url(url)
        for target in self.targets:
            if self._normalize_url(target.url) == normalized_url:
                target.checked = True
                break
    
    def is_in_scope(self, url: str) -> bool:
        """Check if a URL is in scope"""
        normalized_url = self._normalize_url(url)
        
        # Check out-of-scope first (blacklist)
        for out in self.out_of_scope:
            normalized_out = self._normalize_url(out)
            if normalized_out in normalized_url:
                return False
        
        # Check in-scope (whitelist)
        if "*" in self.scope:
            return True  # Everything is in scope
        
        for scope_item in self.scope:
            normalized_scope = self._normalize_url(scope_item)
            if normalized_scope in normalized_url:
                return True
        
        return False
    
    def add_tool_log(self, log: ToolLog):
        """Add a tool execution log"""
        self.tool_logs.append(log)
    
    def get_logs_for_target(self, target: str) -> List[ToolLog]:
        """Get all logs for a specific target"""
        normalized_target = self._normalize_url(target)
        return [log for log in self.tool_logs 
                if self._normalize_url(log.target) == normalized_target]
    
    def add_finding(self, finding: Finding):
        """Add a security finding"""
        self.findings.append(finding)
    
    def get_findings_df(self) -> pd.DataFrame:
        """Get findings as a pandas DataFrame"""
        if not self.tool_logs:
            return pd.DataFrame()
        
        data = []
        for log in self.tool_logs:
            data.append({
                "timestamp": log.timestamp,
                "target": log.target,
                "tool": log.tool_name,
                "action": log.action,
                "success": log.success,
                "output_length": len(log.output)
            })
        
        return pd.DataFrame(data)
    
    def print_summary(self):
        """Print database summary"""
        print("\n" + "="*80)
        print("DATABASE SUMMARY")
        print("="*80)
        print(f"Scope: {', '.join(self.scope)}")
        print(f"Out of scope: {', '.join(self.out_of_scope) if self.out_of_scope else 'None'}")
        print(f"\nTargets: {len(self.targets)}")
        for target in self.targets:
            print(f"  {target}")
        print(f"\nTool executions: {len(self.tool_logs)}")
        print(f"Findings: {len(self.findings)}")
        print("="*80)