"""
Parser Agent - Parses tool outputs with tool-specific purpose routing.

Per-tool behaviour:
  subfinder        → extract new hostnames/subdomains as scan targets
  nmap             → extract new hostnames/IPs as scan targets
  nuclei           → extract security issues/vulnerabilities
  ffuf             → extract discovered directories/files
  whois            → extract sensitive registration info
  robots_txt       → extract disallowed/allowed paths
  web_dork         → extract indexed URLs from dork results
  dns_records      → extract DNS records, flag missing SPF/DMARC
  wayback          → extract historical URLs (stored as paths)
  github_dork      → extract GitHub references (stored as paths)
  asn_lookup       → extract ASN / network ownership info
  web_crawler      → extract crawled paths and status codes
  tech_fingerprint → extract detected technology stack
  ssl_inspect      → extract TLS cert details, flag weak configs
  header_analysis  → extract missing security headers as issues
  waf_detect       → extract WAF detection results
"""

import asyncio
import socket
from typing import List, Set, Optional
from models import ToolLog, Finding
from database import Database
from llm_client import LLMClient, ParsedOutputSchema
from pydantic import BaseModel, Field, field_validator


# ---------------------------------------------------------------------------
# Schemas for non-target extractions
# ---------------------------------------------------------------------------

class ExtractedIssue(BaseModel):
    severity: str = Field(description="Critical, High, Medium, Low, or Info")
    title: str = Field(description="Short title of the issue")
    description: str = Field(description="Details of the issue found")


class IssueListSchema(BaseModel):
    issues: List[ExtractedIssue] = Field(default=[], description="List of security issues found")
    summary: str = Field(description="One-line summary of the output")


class ExtractedPath(BaseModel):
    path: str = Field(description="The discovered path or directory e.g. /admin")
    status_code: int = Field(description="HTTP status code returned")


class PathListSchema(BaseModel):
    paths: List[ExtractedPath] = Field(default=[], description="Discovered paths")
    summary: str = Field(description="One-line summary")


class WhoisInfoSchema(BaseModel):
    registrar: Optional[str] = Field(default=None, description="Domain registrar name")
    registrant_name: Optional[str] = Field(default=None, description="Registrant name if exposed")
    registrant_email: Optional[str] = Field(default=None, description="Registrant email if exposed")
    registrant_org: Optional[str] = Field(default=None, description="Registrant organisation")
    creation_date: Optional[str] = Field(default=None, description="Domain creation date")
    expiry_date: Optional[str] = Field(default=None, description="Domain expiry date")
    name_servers: List[str] = Field(default=[], description="Authoritative name servers")
    abuse_email: Optional[str] = Field(default=None, description="Abuse contact email")
    sensitive_notes: str = Field(default="", description="Any other sensitive or notable information found")

    @field_validator("sensitive_notes", mode="before")
    @classmethod
    def coerce_notes_to_str(cls, v):
        return v if isinstance(v, str) else ""


# ---------------------------------------------------------------------------
# Schemas for new passive / semi-passive tools
# ---------------------------------------------------------------------------

class DnsRecord(BaseModel):
    record_type: str = Field(description="Record type: A, AAAA, MX, TXT, NS, CNAME, SOA, DMARC")
    value: str = Field(description="The record value exactly as it appears in the output")


class DnsRecordsSchema(BaseModel):
    records: List[DnsRecord] = Field(default=[], description="All DNS records found")
    has_spf: bool = Field(default=False, description="True if a valid SPF TXT record exists")
    has_dmarc: bool = Field(default=False, description="True if a DMARC record exists")
    missing_email_security: List[str] = Field(
        default=[],
        description="List of missing email security records, e.g. ['SPF', 'DMARC']"
    )
    security_notes: str = Field(default="", description="One-line summary of email security posture")


class TechItem(BaseModel):
    name: str = Field(description="Technology name, e.g. 'WordPress 6.2', 'Nginx', 'PHP 8.1'")
    category: str = Field(description="Category: CMS, Web Server, Framework, Language, CDN, WAF, JS Library, etc.")
    evidence: str = Field(description="The exact header name or HTML pattern that revealed this technology")


class TechFingerprintSchema(BaseModel):
    technologies: List[TechItem] = Field(default=[], description="Detected technologies")
    summary: str = Field(description="One-line summary, e.g. 'WordPress on Nginx with Cloudflare CDN'")


class SslInspectionSchema(BaseModel):
    protocol: Optional[str] = Field(default=None, description="TLS protocol, e.g. TLSv1.3")
    cipher: Optional[str] = Field(default=None, description="Cipher suite name")
    issuer: Optional[str] = Field(default=None, description="Certificate issuer organisation")
    subject_cn: Optional[str] = Field(default=None, description="Certificate Common Name")
    expiry_date: Optional[str] = Field(default=None, description="Certificate expiry date string")
    days_remaining: Optional[int] = Field(default=None, description="Days until certificate expires")
    san_count: Optional[int] = Field(default=None, description="Number of Subject Alternative Names")
    san_sample: List[str] = Field(default=[], description="Up to 10 SAN values from the certificate")
    issues: List[str] = Field(
        default=[],
        description="Security issues: e.g. 'Weak protocol TLSv1.1', 'Certificate expires in 5 days'"
    )
    summary: str = Field(description="One-line summary of SSL posture")

    @field_validator("days_remaining", "san_count", mode="before")
    @classmethod
    def coerce_empty_to_none(cls, v):
        if v == "" or v is None:
            return None
        return v

    @field_validator("protocol", "cipher", "issuer", "subject_cn", "expiry_date", mode="before")
    @classmethod
    def coerce_empty_str_to_none(cls, v):
        return None if v == "" else v


class WafDetectionSchema(BaseModel):
    waf_detected: bool = Field(default=False, description="True if any WAF was detected")
    waf_names: List[str] = Field(default=[], description="Names of detected WAFs, e.g. ['Cloudflare']")
    evidence: List[str] = Field(
        default=[],
        description="Evidence lines from the output, e.g. '[header] Cloudflare via CF-Ray'"
    )
    summary: str = Field(description="One-line summary, e.g. 'Cloudflare WAF detected via CF-Ray header'")


class AsnInfoSchema(BaseModel):
    ip: Optional[str] = Field(default=None, description="Resolved IP address")
    asn: Optional[str] = Field(default=None, description="ASN number, e.g. AS13335")
    asn_description: Optional[str] = Field(default=None, description="ASN description / owner name")
    asn_cidr: Optional[str] = Field(default=None, description="ASN CIDR block, e.g. 104.16.0.0/12")
    country: Optional[str] = Field(default=None, description="Country code, e.g. US")
    network_name: Optional[str] = Field(default=None, description="Network / range name")
    summary: str = Field(description="One-line summary, e.g. 'AS13335 Cloudflare Inc., US'")


class HeaderAnalysisSchema(BaseModel):
    issues: List[ExtractedIssue] = Field(
        default=[],
        description="Security issues: missing headers, CORS wildcard, missing cookie flags, info disclosure"
    )
    technologies: List[str] = Field(
        default=[],
        description="Technologies revealed by disclosure headers (e.g. 'Apache 2.4', 'PHP/8.1')"
    )
    summary: str = Field(description="One-line summary of header security posture")


class ParserAgent:
    """
    Parses tool outputs with tool-specific logic.
    - subfinder / nmap  → discover new scan targets
    - nuclei            → extract security issues
    - ffuf              → extract discovered paths
    - whois             → extract sensitive registration info
    """

    def __init__(self, database: Database):
        self.database = database
        self.llm_client = LLMClient(agent_name="parser")
        self._known_ips: Set[str] = set()

        # Accumulated findings stored for the reporter
        self.discovered_issues: List[dict] = []
        self.discovered_paths: List[dict] = []
        self.whois_info: List[dict] = []
        # New structured stores from passive/semi-passive tools
        self.dns_info: List[dict] = []
        self.ssl_info: List[dict] = []
        self.tech_info: List[dict] = []
        self.waf_info: List[dict] = []
        self.asn_info: List[dict] = []

    # ------------------------------------------------------------------
    # Universal hallucination guard
    # ------------------------------------------------------------------

    # Patterns that mean "tool ran but produced no useful data"
    _EMPTY_OUTPUT_MARKERS = (
        "[No output]",
        "[TIMEOUT]",
        "[ERROR]",
        "Error:",
        "not found]",       # covers [ffuf not found], [subfinder not found], etc.
        "not installed]",   # covers [tool not found] / [library not installed] bracketed notices
        "No subdomains found",
        "No interesting directories",
        "No robots.txt found",
        "No results found",
        "Could not resolve",
        "fallback] No",
    )

    def _should_parse(self, log: ToolLog) -> bool:
        """
        Return True only when the tool output contains real data worth parsing.
        Prevents the LLM from hallucinating results out of error messages,
        empty output, or tool-not-installed notices.
        """
        output = (log.output or "").strip()

        # Empty or very short output is never worth parsing
        if len(output) < 20:
            print(f"    ⏭  {log.tool_name}: output too short to parse ({len(output)} chars) — skipping")
            return False

        # Tool reported an error or no results
        for marker in self._EMPTY_OUTPUT_MARKERS:
            if marker in output:
                print(f"    ⏭  {log.tool_name}: no usable data in output ('{marker}') — skipping LLM")
                return False

        return True

    def _resolve_to_ips(self, hostname: str) -> Set[str]:
        try:
            results = socket.getaddrinfo(hostname, None)
            return {r[4][0] for r in results}
        except Exception:
            return set()

    async def parse_and_discover(self, target: str, logs: List[ToolLog]) -> List[str]:
        """
        Route each tool log to the appropriate handler.
        Returns list of newly discovered scan targets (subfinder/nmap only).
        """
        print(f"  🔍 Parsing results for {target}...")

        # Keep known-IP cache up to date
        for known in self.database.targets:
            if known.url not in self._known_ips:
                self._known_ips.update(self._resolve_to_ips(known.url))
                self._known_ips.add(known.url)

        new_targets_added = []

        for log in logs:
            tool = log.tool_name.lower()

            if tool in ("subfinder", "nmap"):
                added = await self._handle_target_discovery(log, target)
                new_targets_added.extend(added)

            elif tool == "nuclei":
                await self._handle_nuclei(log, target)

            elif tool == "ffuf":
                await self._handle_ffuf(log, target)

            elif tool == "whois":
                await self._handle_whois(log, target)

            elif tool == "robots_txt":
                await self._handle_robots_txt(log, target)

            elif tool == "web_dork":
                await self._handle_web_dork(log, target)

            # --- new tools ---
            elif tool == "dns_records":
                await self._handle_dns_records(log, target)

            elif tool == "wayback":
                await self._handle_wayback(log, target)

            elif tool == "github_dork":
                await self._handle_github_dork(log, target)

            elif tool == "asn_lookup":
                await self._handle_asn_lookup(log, target)

            elif tool == "web_crawler":
                await self._handle_web_crawler(log, target)

            elif tool == "tech_fingerprint":
                await self._handle_tech_fingerprint(log, target)

            elif tool == "ssl_inspect":
                await self._handle_ssl_inspect(log, target)

            elif tool == "header_analysis":
                await self._handle_header_analysis(log, target)

            elif tool == "waf_detect":
                await self._handle_waf_detect(log, target)

            else:
                added = await self._handle_target_discovery(log, target)
                new_targets_added.extend(added)

        if new_targets_added:
            print(f"  ✔ {len(new_targets_added)} new target(s) queued: {', '.join(new_targets_added)}")
        else:
            print(f"  — No new targets discovered for {target}")

        return new_targets_added

    # ------------------------------------------------------------------
    # Per-tool handlers
    # ------------------------------------------------------------------

    async def _handle_target_discovery(self, log: ToolLog, source: str) -> List[str]:
        """Extract hostnames/IPs from subfinder or nmap output and add as targets."""
        if not self._should_parse(log):
            return []

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Parse this {log.tool_name} output and extract all discovered hostnames, subdomains, and IP addresses.

TOOL OUTPUT (verbatim):
```
{log.output[:2000]}
```

RULES:
- ONLY extract hostnames/IPs that are LITERALLY present in the text above.
- Do NOT invent, guess, or infer any target not explicitly shown.
- Do NOT include www. as a separate target. Do NOT include protocol prefixes.
- If the output contains no real targets, return an empty list.""",
                system_message=f"""You are a security expert parsing {log.tool_name} output.
Extract ONLY actual network targets (domains, subdomains, IPs) that are explicitly present in the output.
Do NOT fabricate targets. Do NOT extract port numbers, paths, or protocol names.
If no targets are found, return an empty discovered_targets list.""",
                response_model=ParsedOutputSchema,
            )
            candidates = {
                self._clean_target(t.url)
                for t in result.discovered_targets
                if t.confidence > 0.5 and self._clean_target(t.url)
            }
        except Exception as e:
            print(f"    ⚠️  LLM parse failed for {log.tool_name}: {e}")
            candidates = self._traditional_parse(log)

        added = []
        for candidate in candidates:
            # Skip if it's literally a known IP address string
            if candidate in self._known_ips:
                continue

            # If the candidate is a raw IP (no letters), skip if already known
            # But if it's a hostname, allow it even if it resolves to a known IP
            # (subdomains legitimately share IPs with parent domains)
            is_raw_ip = all(c.isdigit() or c == "." for c in candidate)
            if is_raw_ip and (self._resolve_to_ips(candidate) & self._known_ips):
                continue

            if self.database.is_in_scope(candidate) and not self.database.target_exists(candidate):
                if self.database.add_target(candidate, discovered_by=source):
                    self._known_ips.update(self._resolve_to_ips(candidate))
                    self._known_ips.add(candidate)
                    added.append(candidate)

        if added:
            print(f"    Discovered subdomains/targets: {', '.join(added)}")
        else:
            print(f"    No new targets found in {log.tool_name} output")
        return added

    async def _handle_nuclei(self, log: ToolLog, target: str):
        """Extract security issues from nuclei output."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Analyse this nuclei scan output and extract all security issues found.

TOOL OUTPUT (verbatim):
```
{log.output[:3000]}
```

RULES:
- ONLY report issues that are EXPLICITLY shown in the output above.
- Do NOT invent vulnerabilities that are not present in the text.
- Do NOT assume a vulnerability exists just because it is common for this type of target.
- If the output shows no issues, return an empty list.

For each real issue: identify severity (Critical/High/Medium/Low/Info), title, and description.""",
                system_message="""You are a security analyst extracting vulnerability findings from nuclei output.
ONLY report what is explicitly present in the tool output — never fabricate findings.
If a finding is not clearly stated in the output, omit it entirely.
Return an empty issues list if nothing real was found.""",
                response_model=IssueListSchema,
            )
            if result.issues:
                for issue in result.issues:
                    entry = {
                        "tool": "nuclei",
                        "target": target,
                        "severity": issue.severity,
                        "title": issue.title,
                        "description": issue.description,
                    }
                    self.discovered_issues.append(entry)
                print(f"    Nuclei issues: {len(result.issues)} found — {result.summary}")
            else:
                print(f"    Nuclei: {result.summary}")
        except Exception as e:
            print(f"    ⚠️  Nuclei parse failed: {e}")

    async def _handle_ffuf(self, log: ToolLog, target: str):
        """Extract discovered directories/files from ffuf output."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Parse this ffuf directory fuzzing output and extract all discovered paths.

TOOL OUTPUT (verbatim):
```
{log.output[:3000]}
```

RULES:
- ONLY extract paths that are EXPLICITLY present in the output above with a real HTTP status code.
- Do NOT invent paths. Do NOT guess what paths might exist.
- Do NOT extract paths that returned 404 (not found).
- If the output shows no discovered paths, return an empty list.""",
                system_message="""You are a security expert parsing ffuf output.
ONLY extract paths that are explicitly present in the tool output with a confirmed status code.
Never fabricate or infer paths. Return an empty list if nothing real was found.""",
                response_model=PathListSchema,
            )
            if result.paths:
                for path in result.paths:
                    entry = {
                        "tool": "ffuf",
                        "target": target,
                        "path": path.path,
                        "status_code": path.status_code,
                    }
                    self.discovered_paths.append(entry)
                print(f"    ffuf: {len(result.paths)} path(s) found — {result.summary}")
            else:
                print(f"    ffuf: {result.summary}")
        except Exception as e:
            print(f"    ⚠️  ffuf parse failed: {e}")

    async def _handle_robots_txt(self, log: ToolLog, target: str):
        """Extract paths from robots.txt and sitemap output."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Parse this robots.txt and sitemap output and extract all paths found.

TOOL OUTPUT (verbatim):
```
{log.output[:3000]}
```

RULES:
- ONLY extract paths that are LITERALLY written in the Disallow:, Allow:, or <loc> lines above.
- Do NOT invent paths or guess what might be disallowed.
- Do NOT add paths that are not explicitly present in the text.
- Status code = 0 for robots.txt paths (not yet probed), actual code if shown.

Extract: all Disallow paths, all Allow paths, all <loc> URLs from sitemaps.""",
                system_message="""You are a security analyst extracting paths from robots.txt and sitemap data.
ONLY extract paths that are literally written in the provided output.
Never fabricate or infer paths. If nothing is present, return an empty list.""",
                response_model=PathListSchema,
            )
            if result.paths:
                for path in result.paths:
                    self.discovered_paths.append({
                        "tool":        "robots_txt",
                        "source":      "robots.txt / sitemap",
                        "target":      target,
                        "path":        path.path,
                        "status_code": path.status_code,
                    })
                print(f"    robots.txt: {len(result.paths)} path(s) found — {result.summary}")
            else:
                print(f"    robots.txt: {result.summary}")
        except Exception as e:
            print(f"    ⚠️  robots.txt parse failed: {e}")

    async def _handle_web_dork(self, log: ToolLog, target: str):
        """Extract discovered URLs from Web dork results."""
        import re

        if not self._should_parse(log):
            return

        # Additional check: must contain actual https:// URLs, not just error/query lines
        real_urls = [
            u for u in re.findall(r'https?://[^\s\]]+', log.output)
            if "googleapis.com" not in u and "duckduckgo.com" not in u
        ]
        if not real_urls:
            print(f"    ⏭  web_dork: no real URLs in output — skipping LLM (prevents hallucination)")
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Extract paths from these Web dork results.

TOOL OUTPUT (verbatim):
```
{log.output[:3000]}
```

RULES:
- ONLY extract URLs that are LITERALLY present as https:// links in the text above.
- DO NOT extract words from dork query strings — "inurl:admin" is a search query, NOT a found URL.
- DO NOT fabricate or infer any URL that is not explicitly present.
- Lines starting with "[dork]" are query descriptions, not results — ignore them.
- Only lines with actual https:// URLs are real results.
- Return an empty list if no real URLs are present.

For each confirmed URL: extract the path after the domain, status_code = 200.""",
                system_message="""You are extracting URLs from raw tool output.
ONLY return paths for URLs that are literally present as https:// links in the text.
Query keywords like inurl:admin or filetype:pdf are NOT found paths — never extract them.
Fabricating results is strictly forbidden. When in doubt, return nothing.""",
                response_model=PathListSchema,
            )
            if result.paths:
                for path in result.paths:
                    self.discovered_paths.append({
                        "tool":        "web_dork",
                        "source":      "Web dork",
                        "target":      target,
                        "path":        path.path,
                        "status_code": path.status_code,
                    })
                print(f"    web_dork: {len(result.paths)} path(s) found — {result.summary}")
            else:
                print(f"    web_dork: {result.summary}")
        except Exception as e:
            print(f"    ⚠️  web_dork parse failed: {e}")

    async def _handle_whois(self, log: ToolLog, target: str):
        """Extract sensitive registration info from whois output."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Analyse this WHOIS output and extract registration information.

TOOL OUTPUT (verbatim):
```
{log.output[:3000]}
```

RULES:
- ONLY extract values that are EXPLICITLY present in the text above.
- Do NOT guess or fill in registration details that are not shown.
- If a field (e.g. registrant email) is redacted or absent, leave it null.
- Do NOT invent contact details, dates, or nameservers.""",
                system_message="""You are a security analyst extracting WHOIS data.
ONLY extract values that are literally present in the provided output.
Never fabricate registration details. Use null for any field not explicitly found.""",
                response_model=WhoisInfoSchema,
            )
            entry = {
                "target": target,
                "registrar": result.registrar,
                "registrant_name": result.registrant_name,
                "registrant_email": result.registrant_email,
                "registrant_org": result.registrant_org,
                "creation_date": result.creation_date,
                "expiry_date": result.expiry_date,
                "name_servers": result.name_servers,
                "abuse_email": result.abuse_email,
                "sensitive_notes": result.sensitive_notes,
            }
            self.whois_info.append(entry)

            # Print a brief summary
            parts = []
            if result.registrant_org:  parts.append(f"Org: {result.registrant_org}")
            if result.registrant_email: parts.append(f"Email: {result.registrant_email}")
            if result.expiry_date:     parts.append(f"Expires: {result.expiry_date}")
            if result.name_servers:    parts.append(f"NS: {', '.join(result.name_servers[:2])}")
            print(f"    WHOIS: {' | '.join(parts) if parts else 'No sensitive info extracted'}")
        except Exception as e:
            print(f"    ⚠️  WHOIS parse failed: {e}")

    # ------------------------------------------------------------------
    # Handlers for new passive / semi-passive tools
    # ------------------------------------------------------------------

    async def _handle_dns_records(self, log: ToolLog, target: str):
        """Parse DNS records and flag missing email-security records."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Parse this DNS records output and extract every record found.

TOOL OUTPUT (verbatim):
```
{log.output[:3000]}
```

RULES:
- ONLY extract records that are LITERALLY present in the output above.
- Do NOT invent DNS records.
- Set has_spf=true ONLY if you see a TXT record containing "v=spf1".
- Set has_dmarc=true ONLY if you see a DMARC TXT record.
- List any explicitly stated missing records in missing_email_security.""",
                system_message="""You are a DNS security analyst parsing raw DNS query output.
Extract only records that are literally present. Never fabricate values.
Flag missing SPF/DMARC/DKIM only when the output explicitly says they are absent.""",
                response_model=DnsRecordsSchema,
            )
            entry = {
                "target": target,
                "records": [{"type": r.record_type, "value": r.value} for r in result.records],
                "has_spf": result.has_spf,
                "has_dmarc": result.has_dmarc,
                "missing_email_security": result.missing_email_security,
                "security_notes": result.security_notes,
            }
            self.dns_info.append(entry)
            parts = []
            if result.records:           parts.append(f"{len(result.records)} records")
            if not result.has_spf:       parts.append("no SPF")
            if not result.has_dmarc:     parts.append("no DMARC")
            print(f"    dns_records: {' | '.join(parts) if parts else result.security_notes}")
        except Exception as e:
            print(f"    ⚠️  dns_records parse failed: {e}")

    async def _handle_wayback(self, log: ToolLog, target: str):
        """Extract historical URLs from Wayback Machine output and store as paths."""
        import re

        if not self._should_parse(log):
            return

        urls = [u for u in re.findall(r'https?://[^\s]+', log.output)
                if "web.archive.org" not in u]
        if not urls:
            print(f"    ⏭  wayback: no real URLs in output — skipping")
            return

        count = 0
        for url in urls[:200]:
            try:
                from urllib.parse import urlparse
                path = urlparse(url).path or "/"
                self.discovered_paths.append({
                    "tool": "wayback",
                    "source": "Wayback Machine",
                    "target": target,
                    "path": url,        # store full URL so reporter can show it
                    "status_code": 200,
                })
                count += 1
            except Exception:
                pass
        print(f"    wayback: {count} historical URL(s) stored")

    async def _handle_github_dork(self, log: ToolLog, target: str):
        """Extract GitHub URLs from github_dork output and store as paths."""
        import re

        if not self._should_parse(log):
            return

        github_urls = [u for u in re.findall(r'https?://github\.com/[^\s]+', log.output)]
        if not github_urls:
            print(f"    ⏭  github_dork: no GitHub URLs in output — skipping")
            return

        for url in github_urls:
            self.discovered_paths.append({
                "tool": "github_dork",
                "source": "GitHub Dork",
                "target": target,
                "path": url,
                "status_code": 200,
            })
        print(f"    github_dork: {len(github_urls)} GitHub reference(s) found")

    async def _handle_asn_lookup(self, log: ToolLog, target: str):
        """Extract ASN and network ownership information."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Parse this ASN/IP lookup output and extract network information.

TOOL OUTPUT (verbatim):
```
{log.output[:2000]}
```

RULES:
- ONLY extract values that are LITERALLY present in the output.
- Do NOT guess or infer values not shown.
- Leave fields null if not present in the output.""",
                system_message="""You are a network analyst extracting ASN and IP range data.
Only extract values that are literally present in the output. Never fabricate network info.""",
                response_model=AsnInfoSchema,
            )
            entry = {
                "target": target,
                "ip": result.ip,
                "asn": result.asn,
                "asn_description": result.asn_description,
                "asn_cidr": result.asn_cidr,
                "country": result.country,
                "network_name": result.network_name,
                "summary": result.summary,
            }
            self.asn_info.append(entry)
            print(f"    asn_lookup: {result.summary}")
        except Exception as e:
            print(f"    ⚠️  asn_lookup parse failed: {e}")

    async def _handle_web_crawler(self, log: ToolLog, target: str):
        """Extract discovered paths from web crawler output."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Parse this web crawler output and extract all discovered paths with their HTTP status codes.

TOOL OUTPUT (verbatim):
```
{log.output[:3000]}
```

RULES:
- ONLY extract paths that are EXPLICITLY listed with a status code in the output.
- Do NOT invent paths.
- Do NOT extract paths that returned 404 (not found).
- Status codes are in brackets like [200] or [301].""",
                system_message="""You are a web security analyst parsing web crawler output.
Only extract paths that are explicitly listed with a confirmed HTTP status code.
Never fabricate paths. Return an empty list if nothing real was found.""",
                response_model=PathListSchema,
            )
            if result.paths:
                for path in result.paths:
                    self.discovered_paths.append({
                        "tool": "web_crawler",
                        "source": "Web Crawler",
                        "target": target,
                        "path": path.path,
                        "status_code": path.status_code,
                    })
                print(f"    web_crawler: {len(result.paths)} path(s) — {result.summary}")
            else:
                print(f"    web_crawler: {result.summary}")
        except Exception as e:
            print(f"    ⚠️  web_crawler parse failed: {e}")

    async def _handle_tech_fingerprint(self, log: ToolLog, target: str):
        """Extract technology fingerprint from tech_fingerprint output."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Parse this technology fingerprinting output and extract all detected technologies.

TOOL OUTPUT (verbatim):
```
{log.output[:3000]}
```

RULES:
- ONLY extract technologies that are EXPLICITLY detected in the output.
- Each entry needs a name, category, and the evidence (header/pattern that revealed it).
- Do NOT invent technologies not mentioned in the output.
- Categories: CMS, Web Server, Framework, Language, CDN, WAF, JS Library, CSS Framework, E-commerce, Cache.""",
                system_message="""You are a technology analyst parsing web fingerprinting output.
Only extract technologies that are explicitly listed as detected. Never fabricate detections.""",
                response_model=TechFingerprintSchema,
            )
            if result.technologies:
                entry = {
                    "target": target,
                    "technologies": [
                        {"name": t.name, "category": t.category, "evidence": t.evidence}
                        for t in result.technologies
                    ],
                    "summary": result.summary,
                }
                self.tech_info.append(entry)
                print(f"    tech_fingerprint: {len(result.technologies)} tech(s) — {result.summary}")
            else:
                print(f"    tech_fingerprint: {result.summary}")
        except Exception as e:
            print(f"    ⚠️  tech_fingerprint parse failed: {e}")

    async def _handle_ssl_inspect(self, log: ToolLog, target: str):
        """Extract SSL/TLS certificate and configuration details."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Parse this SSL/TLS inspection output and extract certificate details.

TOOL OUTPUT (verbatim):
```
{log.output[:3000]}
```

RULES:
- ONLY extract values that are EXPLICITLY present in the output.
- For days_remaining, use the integer value if shown (e.g. 'Days Left: 342' → 342).
- List any security issues: weak protocols (TLSv1.0, TLSv1.1), expiring certs (< 30 days), errors.
- Do NOT infer or guess any certificate field not shown.""",
                system_message="""You are a TLS security analyst parsing SSL inspection output.
Extract only values explicitly present. Flag weak protocols, expiring certs, or verification errors as issues.""",
                response_model=SslInspectionSchema,
            )
            entry = {
                "target": target,
                "protocol": result.protocol,
                "cipher": result.cipher,
                "issuer": result.issuer,
                "subject_cn": result.subject_cn,
                "expiry_date": result.expiry_date,
                "days_remaining": result.days_remaining,
                "san_count": result.san_count,
                "san_sample": result.san_sample,
                "issues": result.issues,
                "summary": result.summary,
            }
            self.ssl_info.append(entry)

            # Promote cert issues into discovered_issues so they appear in findings
            for issue in result.issues:
                self.discovered_issues.append({
                    "tool": "ssl_inspect",
                    "target": target,
                    "severity": "High" if "EXPIRED" in issue.upper() or "WEAK" in issue.upper() else "Medium",
                    "title": f"SSL/TLS Issue: {issue}",
                    "description": issue,
                })
            print(f"    ssl_inspect: {result.summary}")
        except Exception as e:
            print(f"    ⚠️  ssl_inspect parse failed: {e}")

    async def _handle_header_analysis(self, log: ToolLog, target: str):
        """Extract security issues and technology disclosures from header analysis."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Parse this HTTP header analysis output and extract security issues and technologies.

TOOL OUTPUT (verbatim):
```
{log.output[:4000]}
```

RULES:
- For 'issues': report each MISSING security header as a separate Low/Medium issue.
  Report CORS wildcard, missing cookie flags, and information disclosure as Medium issues.
- For 'technologies': extract server/framework info revealed by disclosure headers (Server, X-Powered-By, etc.).
- ONLY report what is EXPLICITLY stated as MISSING or EXPOSED in the output.
- Do NOT invent findings.""",
                system_message="""You are a web security analyst parsing HTTP header audit output.
Extract missing-header findings and tech disclosures only from what is explicitly stated.
Never fabricate issues. Each missing security header is one issue entry.""",
                response_model=HeaderAnalysisSchema,
            )
            for issue in result.issues:
                self.discovered_issues.append({
                    "tool": "header_analysis",
                    "target": target,
                    "severity": issue.severity,
                    "title": issue.title,
                    "description": issue.description,
                })
            for tech in result.technologies:
                # Store tech disclosures — check if target already has a tech_info entry
                existing = next((e for e in self.tech_info if e["target"] == target), None)
                if existing:
                    existing["technologies"].append({"name": tech, "category": "Disclosed Header", "evidence": "header_analysis"})
                else:
                    self.tech_info.append({
                        "target": target,
                        "technologies": [{"name": tech, "category": "Disclosed Header", "evidence": "header_analysis"}],
                        "summary": result.summary,
                    })
            print(f"    header_analysis: {len(result.issues)} issue(s) — {result.summary}")
        except Exception as e:
            print(f"    ⚠️  header_analysis parse failed: {e}")

    async def _handle_waf_detect(self, log: ToolLog, target: str):
        """Extract WAF detection results."""
        if not self._should_parse(log):
            return

        try:
            result = await self.llm_client.call_structured(
                prompt=f"""Parse this WAF detection output and extract the findings.

TOOL OUTPUT (verbatim):
```
{log.output[:2000]}
```

RULES:
- Set waf_detected=true ONLY if the output explicitly states a WAF was detected.
- List WAF names only if explicitly identified (e.g. 'Cloudflare', 'ModSecurity').
- evidence should be the specific lines that prove WAF presence (e.g. '[header] Cloudflare via CF-Ray').
- Do NOT infer WAF presence from ambiguous signals.""",
                system_message="""You are a security analyst parsing WAF detection output.
Only report WAF detected if explicitly stated. Never guess or infer from ambiguous responses.""",
                response_model=WafDetectionSchema,
            )
            entry = {
                "target": target,
                "waf_detected": result.waf_detected,
                "waf_names": result.waf_names,
                "evidence": result.evidence,
                "summary": result.summary,
            }
            self.waf_info.append(entry)
            print(f"    waf_detect: {result.summary}")
        except Exception as e:
            print(f"    ⚠️  waf_detect parse failed: {e}")

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _clean_target(self, target: str) -> str:
        target = target.strip().lower()
        for prefix in ("https://", "http://"):
            if target.startswith(prefix):
                target = target[len(prefix):]
        if target.startswith("www."):
            target = target[4:]
        target = target.split("/")[0].split(":")[0]
        return target if target and "." in target else None

    def _traditional_parse(self, log: ToolLog) -> Set[str]:
        discovered = set()
        for line in log.output.strip().split("\n"):
            line = line.strip()
            if not line or line.startswith("[") or line.startswith("PORT") or line.startswith("Starting"):
                continue
            if "." in line:
                for part in line.split():
                    c = self._clean_target(part)
                    if c:
                        discovered.add(c)
        return discovered