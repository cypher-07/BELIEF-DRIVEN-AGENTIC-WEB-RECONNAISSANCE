"""
Tool Executor - Runs security tools via LLM-generated commands (subprocess)
or Python fallbacks where CLI tools are unavailable.

LLM-generated subprocess tools: nmap, nuclei, whois, ffuf
Python fallback tools:          subfinder (DNS), requests-based fallbacks
"""

import asyncio
import socket
import shutil
import requests
import urllib3
from datetime import datetime
from typing import Tuple
from models import ToolLog

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
from config import Config
from llm_client import LLMClient, CommandSchema


# ---------------------------------------------------------------------------
# Tool metadata used when prompting the LLM for command generation
# ---------------------------------------------------------------------------
TOOL_PROFILES = {
    "nmap": {
        "description": "Network port scanner and service/version detector",
        "safe_flags": "-T3 --open",
        "example": "nmap -T3 --open -sV -p 22,80,443,8080,8443 example.com",
    },
    "nuclei": {
        "description": "Vulnerability scanner driven by community templates",
        "safe_flags": "-silent -timeout 5",
        "example": "nuclei -u https://example.com -t http/misconfiguration -severity info,low,medium,high",
    },
    "whois": {
        "description": "Domain/IP registration and ownership lookup",
        "safe_flags": "",
        "example": "whois example.com",
    },
    "ffuf": {
        "description": "Fast web fuzzer for directory, file, and parameter discovery",
        "safe_flags": "-mc 200,201,204,301,302,307,401,403 -t 40 -timeout 5",
        "wordlist": "wordlists/common.txt",
        "example": "ffuf -u https://example.com/FUZZ -w wordlists/common.txt -mc 200,201,204,301,302,307,401,403 -t 40 -timeout 5",
    },
}


class ToolExecutor:
    """
    Executes security scans.
    - nmap, nuclei, whois, ffuf  →  LLM generates command → subprocess
    - subfinder                  →  Python DNS bruteforce fallback
    """

    def __init__(self):
        self.llm_client = LLMClient(agent_name="tool_executor")
        self._report_available_tools()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def execute(self, tool: str, action: str, target: str) -> ToolLog:
        """Execute a security tool on a target and return a ToolLog."""
        print(f"    ▶ Running {tool} for {action} on {target}...")

        try:
            if tool in ("nmap", "nuclei", "whois", "ffuf"):
                output = await self._llm_subprocess_execute(tool, action, target)
            elif tool == "subfinder":
                output = await self._subdomain_enum(target)
            elif tool == "robots_txt":
                output = await self._fetch_robots_txt(target)
            elif tool == "web_dork":
                output = await self._web_dork(target)
            elif tool == "dns_records":
                output = await self._dns_records(target)
            elif tool == "wayback":
                output = await self._wayback_lookup(target)
            elif tool == "github_dork":
                output = await self._github_dork(target)
            elif tool == "asn_lookup":
                output = await self._asn_lookup(target)
            elif tool == "web_crawler":
                output = await self._web_crawler(target)
            elif tool == "tech_fingerprint":
                output = await self._tech_fingerprint(target)
            elif tool == "ssl_inspect":
                output = await self._ssl_inspect(target)
            elif tool == "header_analysis":
                output = await self._header_analysis(target)
            elif tool == "waf_detect":
                output = await self._waf_detect(target)
            else:
                output = f"Unknown tool: {tool}"

            success = True
            error = None

        except Exception as e:
            print(f"      ⚠️  Scan failed: {e}")
            output = f"Error: {str(e)}"
            success = False
            error = str(e)

        log = ToolLog(
            tool_name=tool,
            target=target,
            action=action,
            timestamp=datetime.now(),
            output=output,
            success=success,
            error=error,
        )

        print(f"      ✔ {tool} completed")
        return log

    # ------------------------------------------------------------------
    # LLM → subprocess pipeline
    # ------------------------------------------------------------------

    async def _llm_subprocess_execute(self, tool: str, action: str, target: str) -> str:
        """
        1. Ask the LLM to generate the best command for this tool/action/target.
        2. Validate the binary exists on PATH.
        3. Run via asyncio subprocess and return output.
        Falls back to a pure-Python implementation when the binary is missing.
        """
        command, explanation = await self._generate_command(tool, action, target)
        print(f"      💡 LLM command : {command}")
        print(f"         Rationale  : {explanation}")

        binary = command.split()[0]
        if not shutil.which(binary):
            print(f"      ⚠️  '{binary}' not found on PATH – using Python fallback")
            return await self._python_fallback(tool, target)

        return await self._run_subprocess(command)

    async def _generate_command(self, tool: str, action: str, target: str) -> Tuple[str, str]:
        """
        Ask the LLM to produce the optimal CLI command for tool/action/target.
        Returns (command_string, explanation).
        """
        profile = TOOL_PROFILES.get(tool, {})

        system_message = f"""You are a senior penetration tester generating safe, precise CLI commands.
Your job is to produce exactly ONE shell command for the requested tool, action, and target.

Rules:
- Output only the command itself; no shell pipes, no redirection, no shell operators (&&, ||, ;).
- Do not use sudo.
- Keep the command non-destructive and read-only (reconnaissance only).
- Prefer flags that produce concise, machine-readable output.
- Respect the safe_flags hint provided below.
- The command must be directly executable by Python asyncio.create_subprocess_exec (no shell tricks).

Tool profile:
  Name        : {tool}
  Purpose     : {profile.get('description', '')}
  Safe flags  : {profile.get('safe_flags', 'none')}
  Example     : {profile.get('example', 'n/a')}"""

        prompt = f"""Generate the best single CLI command to run '{tool}' for the action '{action}' \
against the target '{target}'.

{f"IMPORTANT: You MUST use this exact wordlist path in the command: {profile['wordlist']}" if tool == 'ffuf' else ''}

Return JSON with:
  "command"     – the complete shell command string (no pipes or redirects)
  "explanation" – one sentence explaining the flag choices"""

        result: CommandSchema = await self.llm_client.call_structured(
            prompt=prompt,
            system_message=system_message,
            response_model=CommandSchema,
        )

        return result.command.strip(), result.explanation.strip()

    async def _run_subprocess(self, command: str, timeout: int = None) -> str:
        """Run a command via asyncio subprocess; return combined stdout+stderr."""
        timeout = timeout or Config.TOOL_TIMEOUT
        args = command.split()

        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )

            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                return f"[TIMEOUT] Command exceeded {timeout}s: {command}"

            parts = []
            if stdout:
                parts.append(stdout.decode("utf-8", errors="replace").strip())
            if stderr:
                err_text = stderr.decode("utf-8", errors="replace").strip()
                if err_text:
                    parts.append(f"[stderr]\n{err_text}")

            combined = "\n".join(parts)
            return combined if combined else f"[No output] Exit code: {proc.returncode}"

        except FileNotFoundError:
            return f"[ERROR] Binary not found: {args[0]}"
        except Exception as e:
            return f"[ERROR] Subprocess failed: {e}"

    # ------------------------------------------------------------------
    # Python fallbacks (used when the CLI binary is absent)
    # ------------------------------------------------------------------

    async def _python_fallback(self, tool: str, target: str) -> str:
        """Route to the appropriate Python fallback for tools that have one."""
        if tool == "nmap":
            return await self._python_port_scan(target)
        elif tool == "nuclei":
            return await self._python_vuln_scan(target)
        elif tool == "whois":
            return await self._python_whois(target)
        elif tool == "ffuf":
            return (
                f"[ffuf not found] Install ffuf to enable directory fuzzing: "
                f"https://github.com/ffuf/ffuf\n"
                f"No Python fallback — a real wordlist is required for meaningful results."
            )
        return f"No Python fallback available for {tool}"

    async def _python_port_scan(self, target: str) -> str:
        """Socket-based port scan (nmap fallback)."""
        common_ports = [21, 22, 23, 25, 53, 80, 110, 143, 443, 445,
                        3306, 3389, 5432, 8080, 8443]
        try:
            ip = socket.gethostbyname(target)
        except Exception:
            return f"[Python fallback] Could not resolve {target}"

        lines = [f"[Python fallback] Port scan on {target} ({ip})"]
        open_ports = []

        for port in common_ports:
            try:
                sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                sock.settimeout(1)
                if sock.connect_ex((ip, port)) == 0:
                    try:
                        service = socket.getservbyport(port)
                    except Exception:
                        service = "unknown"
                    open_ports.append((port, service))
                sock.close()
            except Exception:
                pass

        if open_ports:
            lines.append(f"Found {len(open_ports)} open port(s):")
            lines.append("PORT      STATE  SERVICE")
            for port, svc in open_ports:
                lines.append(f"{port}/tcp  open   {svc}")
        else:
            lines.append("No open ports found.")

        return "\n".join(lines)

    async def _python_vuln_scan(self, target: str) -> str:
        """Security-header checks (nuclei fallback)."""
        if not target.startswith("http"):
            target = f"https://{target}"

        findings = []
        try:
            resp = requests.get(target, timeout=5, verify=False)
            headers = resp.headers

            checks = {
                "X-Frame-Options": "Clickjacking protection missing",
                "X-Content-Type-Options": "MIME-sniffing protection missing",
                "Strict-Transport-Security": "HSTS not enforced",
                "Content-Security-Policy": "No CSP header",
                "X-XSS-Protection": "No XSS filter header",
            }
            for hdr, msg in checks.items():
                if hdr not in headers:
                    findings.append(f"[Python fallback][missing-header] {target} [{msg}]")

            if "X-Powered-By" in headers:
                findings.append(
                    f"[Python fallback][tech-detect] {target} "
                    f"[X-Powered-By: {headers['X-Powered-By']}]"
                )
            if "Server" in headers:
                findings.append(
                    f"[Python fallback][server-header] {target} [Server: {headers['Server']}]"
                )
            if "wp-content" in resp.text or "wp-includes" in resp.text:
                findings.append(f"[Python fallback][cms-detect] {target} [WordPress detected]")

        except Exception as e:
            findings.append(f"[Python fallback][error] {target} [Scan failed: {e}]")

        return "\n".join(findings) if findings else f"[Python fallback] No findings on {target}"

    async def _python_whois(self, target: str) -> str:
        """IANA WHOIS socket query (whois fallback)."""
        domain = (
            target.replace("https://", "").replace("http://", "")
            .split("/")[0].split(":")[0]
        )
        try:
            s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            s.settimeout(10)
            s.connect(("whois.iana.org", 43))
            s.sendall((domain + "\r\n").encode())
            data = b""
            while True:
                chunk = s.recv(4096)
                if not chunk:
                    break
                data += chunk
            s.close()
            return f"[Python fallback WHOIS]\n{data.decode('utf-8', errors='replace')}"
        except Exception as e:
            return f"[Python fallback WHOIS] Failed for {domain}: {e}"

    # ------------------------------------------------------------------
    # subfinder – no Python fallback
    # ------------------------------------------------------------------

    async def _subdomain_enum(self, target: str) -> str:
        """
        Subfinder is a Go binary that uses passive sources (certificate
        transparency, DNS datasets, APIs).  There is no meaningful Python
        replacement — a hardcoded wordlist produces far worse results than
        any passive source.

        If subfinder is not on PATH the LLM subprocess path will already
        have caught it and called _python_fallback, which returns a clear
        install message.  This method exists only for the direct-call path.
        """
        if shutil.which("subfinder"):
            # Should have been routed through _llm_subprocess_execute, but
            # handle the direct call path just in case.
            cmd = f"subfinder -d {target} -silent"
            return await self._run_subprocess(cmd)
        return (
            f"[subfinder not found] Install subfinder to enable subdomain enumeration:\n"
            f"  go install -v github.com/projectdiscovery/subfinder/v2/cmd/subfinder@latest\n"
            f"No Python fallback — passive source coverage requires the real binary."
        )

    # ------------------------------------------------------------------
    # robots.txt fetch
    # ------------------------------------------------------------------

    async def _fetch_robots_txt(self, target: str) -> str:
        """
        Fetch and return robots.txt for the target.
        Tries https first, falls back to http.
        Also attempts to fetch /sitemap.xml references found inside robots.txt.
        """
        domain = (
            target.replace("https://", "").replace("http://", "")
            .split("/")[0].split(":")[0]
        )

        output_lines = []

        for scheme in ("https", "http"):
            url = f"{scheme}://{domain}/robots.txt"
            try:
                resp = requests.get(url, timeout=8, verify=False,
                                    headers={"User-Agent": "Mozilla/5.0 (compatible; recon-bot/1.0)"})
                if resp.status_code == 200 and resp.text.strip():
                    output_lines.append(f"[robots.txt] {url} [Status: 200]")
                    output_lines.append(resp.text.strip())

                    # Harvest any Sitemap: references
                    sitemap_urls = [
                        line.split(":", 1)[1].strip()
                        for line in resp.text.splitlines()
                        if line.lower().startswith("sitemap:")
                    ]
                    for sm_url in sitemap_urls[:3]:   # cap at 3 sitemaps
                        try:
                            sm_resp = requests.get(sm_url, timeout=8, verify=False)
                            if sm_resp.status_code == 200:
                                output_lines.append(f"\n[sitemap] {sm_url} [Status: 200]")
                                # Extract URLs from sitemap (just <loc> tags)
                                import re
                                locs = re.findall(r"<loc>(.*?)</loc>", sm_resp.text)
                                for loc in locs[:50]:
                                    output_lines.append(f"  {loc}")
                        except Exception:
                            pass
                    break   # got a good response, stop trying schemes
                else:
                    output_lines.append(f"[robots.txt] {url} [Status: {resp.status_code}]")
            except Exception as e:
                output_lines.append(f"[robots.txt] {url} [Error: {e}]")

        return "\n".join(output_lines) if output_lines else f"[robots.txt] No robots.txt found for {domain}"

    # ------------------------------------------------------------------
    # Dorking via DuckDuckGo  (ddgs library)
    # ------------------------------------------------------------------

    async def _web_dork(self, target: str) -> str:
        """
        Run dork queries using DuckDuckGo.
        Requires: pip install ddgs

        DuckDuckGo supports the same dork syntax as Google:
        site:, inurl:, filetype:, intitle:, etc.
        No API key needed. No daily quota.
        """
        domain = (
            target.replace("https://", "").replace("http://", "")
            .split("/")[0].split(":")[0]
        )

        dorks = [
            f"site:{domain} filetype:pdf",
            f"site:{domain} filetype:xml OR filetype:json OR filetype:yaml",
            f"site:{domain} inurl:admin OR inurl:login OR inurl:dashboard",
            f"site:{domain} inurl:api OR inurl:swagger OR inurl:graphql",
            f"site:{domain} intitle:index.of",
            f"site:{domain} inurl:.env OR inurl:config OR inurl:backup",
        ]

        try:
            from ddgs import DDGS
        except ImportError:
            return (
                f"[web_dork] ddgs library not installed] Fix: pip install ddgs"
            )

        all_results = []

        try:
            with DDGS() as ddgs:
                for dork in dorks:
                    try:
                        hits = list(ddgs.text(dork, max_results=10))
                        urls = [
                            h["href"] for h in hits
                            if domain in h.get("href", "")
                        ]
                        if urls:
                            all_results.append(f"\n[dork] {dork}")
                            for url in urls:
                                all_results.append(f"  {url}")
                        await asyncio.sleep(1)   # be polite to DDG
                    except Exception as e:
                        all_results.append(f"[dork] {dork} [Error: {e}]")
        except Exception as e:
            return f"[web_dork] DDG session failed: {e}"

        return (
            "\n".join(all_results) if all_results
            else f"[web_dork] No results found for {domain}"
        )

    # ------------------------------------------------------------------
    # DNS record lookup
    # ------------------------------------------------------------------

    async def _dns_records(self, target: str) -> str:
        """Query DNS records: A, AAAA, MX, NS, TXT, SOA, CNAME, DMARC.
        Primary: dnspython. Fallback: Google DNS-over-HTTPS (no extra deps).
        """
        domain = (
            target.replace("https://", "").replace("http://", "")
            .split("/")[0].split(":")[0]
        )
        lines = [f"[dns_records] DNS enumeration for {domain}"]

        try:
            import dns.resolver
            resolver = dns.resolver.Resolver()
            resolver.timeout = 5
            resolver.lifetime = 10

            for rtype in ("A", "AAAA", "MX", "NS", "TXT", "SOA", "CNAME"):
                try:
                    answers = resolver.resolve(domain, rtype)
                    lines.append(f"\n{rtype} Records:")
                    for rdata in answers:
                        lines.append(f"  {rdata}")
                except (dns.resolver.NoAnswer, dns.resolver.NXDOMAIN):
                    pass
                except Exception as e:
                    lines.append(f"  {rtype}: query error — {e}")

            try:
                dmarc = resolver.resolve(f"_dmarc.{domain}", "TXT")
                lines.append(f"\nDMARC Records:")
                for rdata in dmarc:
                    lines.append(f"  {rdata}")
            except Exception:
                lines.append(f"\nDMARC: No DMARC record found — email spoofing may be possible")

        except ImportError:
            # Fallback: Google DNS-over-HTTPS — requires only requests
            lines.append("  [fallback] dnspython absent — using Google DNS-over-HTTPS")
            doh_url = "https://dns.google/resolve"
            for rtype in ("A", "AAAA", "MX", "NS", "TXT", "CNAME"):
                try:
                    resp = requests.get(doh_url, params={"name": domain, "type": rtype}, timeout=8)
                    data = resp.json()
                    answers = data.get("Answer", [])
                    if answers:
                        lines.append(f"\n{rtype} Records:")
                        for a in answers:
                            lines.append(f"  {a.get('data', '')}")
                except Exception as e:
                    lines.append(f"  {rtype}: DoH error — {e}")

            # DMARC via DoH
            try:
                resp = requests.get(doh_url, params={"name": f"_dmarc.{domain}", "type": "TXT"}, timeout=8)
                data = resp.json()
                answers = data.get("Answer", [])
                if answers:
                    lines.append("\nDMARC Records:")
                    for a in answers:
                        lines.append(f"  {a.get('data', '')}")
                else:
                    lines.append("\nDMARC: No DMARC record found — email spoofing may be possible")
            except Exception as e:
                lines.append(f"\nDMARC: DoH error — {e}")

        txt_all = "\n".join(lines)
        if "v=spf1" not in txt_all.lower():
            lines.append("\nSPF: No SPF TXT record found — domain may be spoofable")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Wayback Machine historical URL discovery
    # ------------------------------------------------------------------

    async def _wayback_lookup(self, target: str) -> str:
        """Query the Wayback Machine CDX API for historical URLs."""
        domain = (
            target.replace("https://", "").replace("http://", "")
            .split("/")[0].split(":")[0]
        )

        cdx_url = (
            f"http://web.archive.org/cdx/search/cdx"
            f"?url=*.{domain}&output=json&limit=300&fl=original"
            f"&collapse=urlkey&filter=statuscode:200"
        )

        try:
            resp = requests.get(cdx_url, timeout=30)
            data = resp.json()
        except Exception as e:
            return f"[wayback] Error querying CDX API: {e}"

        if len(data) <= 1:
            return f"[wayback] No historical URLs found for {domain}"

        urls = [row[0] for row in data[1:] if row]
        lines = [f"[wayback] {len(urls)} historical URL(s) found for {domain}"]
        for u in urls[:200]:
            lines.append(f"  {u}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # GitHub dorking
    # ------------------------------------------------------------------

    async def _github_dork(self, target: str) -> str:
        """Search GitHub for exposed secrets, configs, and references to the domain."""
        domain = (
            target.replace("https://", "").replace("http://", "")
            .split("/")[0].split(":")[0]
        )

        try:
            from ddgs import DDGS
        except ImportError:
            return "[github_dork] ddgs library not installed] Fix: pip install ddgs"

        dorks = [
            f'site:github.com "{domain}"',
            f'site:github.com "{domain}" password OR secret OR api_key OR token',
            f'site:github.com "{domain}" filename:.env OR filename:config.yml OR filename:settings.py',
            f'site:github.com "{domain}" DB_PASSWORD OR DATABASE_URL OR AWS_SECRET',
        ]

        all_results = []
        try:
            with DDGS() as ddgs:
                for dork in dorks:
                    try:
                        hits = list(ddgs.text(dork, max_results=8))
                        urls = [
                            h["href"] for h in hits
                            if "github.com" in h.get("href", "")
                        ]
                        if urls:
                            all_results.append(f"\n[github_dork] {dork}")
                            for url in urls:
                                all_results.append(f"  {url}")
                        await asyncio.sleep(1.5)
                    except Exception as e:
                        all_results.append(f"[github_dork] dork error: {e}")
        except Exception as e:
            return f"[github_dork] Session failed: {e}"

        return (
            "\n".join(all_results) if all_results
            else f"[github_dork] No GitHub results for {domain}"
        )

    # ------------------------------------------------------------------
    # ASN / IP range lookup
    # ------------------------------------------------------------------

    async def _asn_lookup(self, target: str) -> str:
        """Resolve target IP and look up its ASN, CIDR, and network ownership."""
        domain = (
            target.replace("https://", "").replace("http://", "")
            .split("/")[0].split(":")[0]
        )

        lines = [f"[asn_lookup] ASN/IP range lookup for {domain}"]

        try:
            ip = socket.gethostbyname(domain)
            lines.append(f"Resolved IP : {ip}")
        except Exception as e:
            return f"[asn_lookup] Could not resolve {domain}: {e}"

        try:
            from ipwhois import IPWhois
            obj = IPWhois(ip)
            result = obj.lookup_rdap(depth=1)

            lines.append(f"ASN         : {result.get('asn', 'N/A')}")
            lines.append(f"ASN CIDR    : {result.get('asn_cidr', 'N/A')}")
            lines.append(f"ASN Desc    : {result.get('asn_description', 'N/A')}")
            lines.append(f"Country     : {result.get('asn_country_code', 'N/A')}")

            network = result.get("network", {})
            if network:
                lines.append(f"Network     : {network.get('name', 'N/A')}")
                lines.append(f"Net CIDR    : {network.get('cidr', 'N/A')}")
                lines.append(f"Net Type    : {network.get('type', 'N/A')}")

        except ImportError:
            # Fallback: ipinfo.io public API — requires only requests
            lines.append("  [fallback] ipwhois absent — using ipinfo.io API")
            try:
                resp = requests.get(f"https://ipinfo.io/{ip}/json", timeout=10)
                data = resp.json()
                org = data.get("org", "N/A")       # e.g. "AS13335 Cloudflare, Inc."
                parts = org.split(" ", 1)
                asn  = parts[0] if parts else "N/A"
                desc = parts[1] if len(parts) > 1 else "N/A"
                lines.append(f"ASN         : {asn}")
                lines.append(f"ASN Desc    : {desc}")
                lines.append(f"Country     : {data.get('country', 'N/A')}")
                lines.append(f"Region      : {data.get('region', 'N/A')}")
                lines.append(f"City        : {data.get('city', 'N/A')}")
                lines.append(f"Hostname    : {data.get('hostname', 'N/A')}")
                if "bogon" in data:
                    lines.append(f"Bogon IP    : {data['bogon']}")
            except Exception as e:
                lines.append(f"  ipinfo.io fallback error: {e}")

        except Exception as e:
            lines.append(f"RDAP lookup error: {e}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Web crawler
    # ------------------------------------------------------------------

    async def _web_crawler(self, target: str) -> str:
        """Shallow crawler — up to 2 levels deep, max 40 unique pages."""
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            return "[web_crawler] beautifulsoup4 not installed] Fix: pip install beautifulsoup4"

        from urllib.parse import urljoin, urlparse

        base = target if target.startswith("http") else f"https://{target}"
        parsed_base = urlparse(base)
        domain = parsed_base.netloc or target.split("/")[0]

        MAX_PAGES = 40
        session = requests.Session()
        session.headers["User-Agent"] = "Mozilla/5.0 (compatible; recon-crawler/1.0)"

        visited: set = set()
        found_paths: list = []
        current_level = [base]

        lines = [f"[web_crawler] Crawling {base} (max {MAX_PAGES} pages, depth 2)"]

        for _depth in range(2):
            next_level = []
            for url in current_level:
                if url in visited or len(visited) >= MAX_PAGES:
                    break
                visited.add(url)
                try:
                    resp = session.get(url, timeout=6, verify=False, allow_redirects=True)
                    status = resp.status_code
                    path = urlparse(url).path or "/"
                    found_paths.append((path, status))

                    ct = resp.headers.get("Content-Type", "")
                    if "text/html" not in ct:
                        continue

                    soup = BeautifulSoup(resp.text, "html.parser")
                    for tag in soup.find_all(["a", "form", "link"]):
                        href = tag.get("href") or tag.get("action")
                        if not href:
                            continue
                        absolute = urljoin(url, href)
                        parsed = urlparse(absolute)
                        if parsed.netloc == domain and absolute not in visited:
                            next_level.append(absolute)
                except Exception:
                    pass
            current_level = list(dict.fromkeys(next_level))  # deduplicate, preserve order

        if found_paths:
            lines.append(f"Found {len(found_paths)} page(s):")
            for path, status in sorted(set(found_paths)):
                lines.append(f"  [{status}] {path}")
        else:
            lines.append("No pages discovered")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Technology fingerprinting
    # ------------------------------------------------------------------

    async def _tech_fingerprint(self, target: str) -> str:
        """Identify technologies from HTTP headers, HTML meta tags, and response patterns."""
        try:
            from bs4 import BeautifulSoup
        except ImportError:
            return "[tech_fingerprint] beautifulsoup4 not installed] Fix: pip install beautifulsoup4"

        url = target if target.startswith("http") else f"https://{target}"
        lines = [f"[tech_fingerprint] Technology fingerprinting for {url}"]
        techs = []

        try:
            resp = requests.get(
                url, timeout=10, verify=False,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
            )
            hdrs = resp.headers
            html = resp.text

            # Server / framework disclosure headers
            for hdr in ("Server", "X-Powered-By", "X-Generator", "X-CF-Powered-By",
                        "X-Drupal-Cache", "X-Pingback", "X-AspNet-Version"):
                if hdr in hdrs:
                    techs.append(f"{hdr}: {hdrs[hdr]}")

            # Cookie-based fingerprints
            cookie = hdrs.get("Set-Cookie", "")
            if "PHPSESSID" in cookie:        techs.append("Language: PHP")
            if "JSESSIONID" in cookie:       techs.append("Runtime: Java Servlet")
            if "ASP.NET_SessionId" in cookie or "ASPXAUTH" in cookie:
                techs.append("Framework: ASP.NET")
            if "csrftoken" in cookie or "django" in cookie.lower():
                techs.append("Framework: Django")
            if "laravel_session" in cookie:  techs.append("Framework: Laravel")

            # CDN / proxy headers
            if hdrs.get("CF-Ray"):           techs.append("CDN/WAF: Cloudflare")
            if hdrs.get("X-Akamai-Edgescape"): techs.append("CDN: Akamai")
            if hdrs.get("X-Sucuri-ID"):      techs.append("WAF: Sucuri")
            via = hdrs.get("Via", "").lower()
            if "varnish" in via:             techs.append("Cache: Varnish")
            if "squid" in via:               techs.append("Cache: Squid")

            # HTML meta / body patterns
            soup = BeautifulSoup(html, "html.parser")

            gen_meta = soup.find("meta", attrs={"name": "generator"})
            if gen_meta and gen_meta.get("content"):
                techs.append(f"Generator: {gen_meta['content']}")

            body = html.lower()
            if "wp-content" in body or "wp-includes" in body:
                techs.append("CMS: WordPress")
            if "/components/com_" in body or "joomla" in body:
                techs.append("CMS: Joomla")
            if "drupal.settings" in body or "/sites/default/files" in body:
                techs.append("CMS: Drupal")
            if "shopify" in body:            techs.append("E-commerce: Shopify")
            if "magento" in body:            techs.append("E-commerce: Magento")
            if "data-reactroot" in html or "__reactfiber" in body:
                techs.append("Frontend: React")
            if "ng-version" in html or "ng-app" in html:
                techs.append("Frontend: Angular")
            if "data-v-" in html or "__vue_" in body:
                techs.append("Frontend: Vue.js")
            if "next.js" in body or "_next/static" in body:
                techs.append("Framework: Next.js")
            if "nuxt" in body:               techs.append("Framework: Nuxt.js")
            if "bootstrap" in body:          techs.append("CSS: Bootstrap")
            if "jquery" in body:             techs.append("JS: jQuery")
            if "nginx" in hdrs.get("Server", "").lower():
                techs.append("Web Server: Nginx")
            elif "apache" in hdrs.get("Server", "").lower():
                techs.append("Web Server: Apache")
            elif "iis" in hdrs.get("Server", "").lower():
                techs.append("Web Server: IIS")

            if techs:
                lines.append(f"Detected {len(techs)} technology indicator(s):")
                for t in techs:
                    lines.append(f"  [tech] {t}")
            else:
                lines.append("  No specific technologies detected from headers/HTML")

        except Exception as e:
            lines.append(f"  Error: {e}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # SSL / TLS certificate inspection
    # ------------------------------------------------------------------

    async def _ssl_inspect(self, target: str) -> str:
        """Inspect SSL/TLS certificate details, SANs, expiry, and protocol version."""
        import ssl
        import datetime as dt

        domain = (
            target.replace("https://", "").replace("http://", "")
            .split("/")[0].split(":")[0]
        )

        lines = [f"[ssl_inspect] SSL/TLS inspection for {domain}:443"]

        try:
            ctx = ssl.create_default_context()
            with socket.create_connection((domain, 443), timeout=10) as raw_sock:
                with ctx.wrap_socket(raw_sock, server_hostname=domain) as ssock:
                    cert = ssock.getpeercert()
                    cipher = ssock.cipher()
                    protocol = ssock.version()

            lines.append(f"Protocol    : {protocol}")
            lines.append(f"Cipher      : {cipher[0]} ({cipher[2]}-bit)")

            subject = dict(x[0] for x in cert.get("subject", []))
            issuer  = dict(x[0] for x in cert.get("issuer", []))
            lines.append(f"Subject CN  : {subject.get('commonName', 'N/A')}")
            lines.append(f"Subject Org : {subject.get('organizationName', 'N/A')}")
            lines.append(f"Issuer      : {issuer.get('organizationName', 'N/A')} "
                         f"/ {issuer.get('commonName', 'N/A')}")

            not_before = cert.get("notBefore", "")
            not_after  = cert.get("notAfter",  "")
            lines.append(f"Valid From  : {not_before}")
            lines.append(f"Valid Until : {not_after}")

            if not_after:
                expire_ts = ssl.cert_time_to_seconds(not_after)
                days_left = (expire_ts - dt.datetime.utcnow().timestamp()) / 86400
                if days_left < 0:
                    lines.append("  *** CERTIFICATE EXPIRED ***")
                elif days_left < 30:
                    lines.append(f"  *** EXPIRES IN {int(days_left)} DAYS — URGENT ***")
                else:
                    lines.append(f"Days Left   : {int(days_left)}")

            san_list = cert.get("subjectAltName", [])
            lines.append(f"SANs ({len(san_list)}):")
            for san_type, san_val in san_list[:30]:
                lines.append(f"  {san_type}: {san_val}")

            if protocol in ("SSLv2", "SSLv3", "TLSv1", "TLSv1.1"):
                lines.append(f"  *** WEAK PROTOCOL: {protocol} — upgrade required ***")

        except ssl.SSLCertVerificationError as e:
            lines.append(f"  CERT VERIFICATION FAILED: {e}")
        except ssl.SSLError as e:
            lines.append(f"  SSL Error: {e}")
        except ConnectionRefusedError:
            lines.append(f"  Port 443 is closed — no HTTPS on this host")
        except Exception as e:
            lines.append(f"  Error: {e}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # HTTP header analysis
    # ------------------------------------------------------------------

    async def _header_analysis(self, target: str) -> str:
        """Fetch HTTP response headers and audit security posture."""
        url = target if target.startswith("http") else f"https://{target}"
        lines = [f"[header_analysis] HTTP header analysis for {url}"]

        security_headers = {
            "Strict-Transport-Security":    "HSTS — forces HTTPS",
            "Content-Security-Policy":      "CSP — XSS / injection mitigation",
            "X-Frame-Options":              "Clickjacking protection",
            "X-Content-Type-Options":       "MIME-sniffing protection",
            "Referrer-Policy":              "Controls referrer leakage",
            "Permissions-Policy":           "Browser feature policy",
            "Cross-Origin-Opener-Policy":   "COOP — side-channel protection",
            "Cross-Origin-Resource-Policy": "CORP — controls cross-origin reads",
            "Cross-Origin-Embedder-Policy": "COEP — isolation policy",
        }

        disclosure_headers = [
            "Server", "X-Powered-By", "X-AspNet-Version", "X-AspNetMvc-Version",
            "X-Generator", "X-Backend-Server", "X-CF-Powered-By", "Via",
        ]

        try:
            resp = requests.get(
                url, timeout=8, verify=False,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            hdrs = resp.headers
            lines.append(f"Status: HTTP {resp.status_code}")

            # Security header audit
            lines.append("\n[Security Headers]")
            for hdr, desc in security_headers.items():
                if hdr in hdrs:
                    lines.append(f"  PRESENT  {hdr}: {hdrs[hdr][:120]}")
                else:
                    lines.append(f"  MISSING  {hdr}  ({desc})")

            # Information disclosure
            lines.append("\n[Information Disclosure Headers]")
            found_any = False
            for hdr in disclosure_headers:
                if hdr in hdrs:
                    lines.append(f"  EXPOSED  {hdr}: {hdrs[hdr]}")
                    found_any = True
            if not found_any:
                lines.append("  None detected")

            # CORS
            acao = hdrs.get("Access-Control-Allow-Origin", "")
            if acao:
                lines.append(f"\n[CORS] Access-Control-Allow-Origin: {acao}")
                if acao == "*":
                    lines.append("  WARNING: wildcard CORS — any origin can read responses")

            # Cookie security flags
            set_cookie = hdrs.get("Set-Cookie", "")
            if set_cookie:
                lines.append("\n[Cookie Flags]")
                missing_flags = []
                for flag in ("HttpOnly", "Secure", "SameSite"):
                    if flag not in set_cookie:
                        missing_flags.append(flag)
                if missing_flags:
                    lines.append(f"  MISSING flags: {', '.join(missing_flags)}")
                lines.append(f"  Raw: {set_cookie[:250]}")

            # Full header dump
            lines.append("\n[All Response Headers]")
            for k, v in hdrs.items():
                lines.append(f"  {k}: {v}")

        except Exception as e:
            lines.append(f"  Error: {e}")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # WAF detection
    # ------------------------------------------------------------------

    async def _waf_detect(self, target: str) -> str:
        """Detect WAF presence via header signatures and a SQLi probe."""
        url = target if target.startswith("http") else f"https://{target}"
        lines = [f"[waf_detect] WAF detection for {url}"]

        waf_header_sigs = {
            "CF-Ray":                 "Cloudflare",
            "X-Sucuri-ID":            "Sucuri",
            "X-Sucuri-Cache":         "Sucuri",
            "X-Iinfo":                "Incapsula",
            "X-CDN":                  "Generic CDN/WAF",
            "X-Mod-Security":         "ModSecurity",
            "X-Firewall-Protection":  "Generic Firewall",
            "X-Akamai-Edgescape":     "Akamai",
            "X-Barracuda-Connect":    "Barracuda WAF",
            "X-Denied-Reason":        "Generic WAF",
        }

        waf_body_sigs = {
            "cloudflare":                    "Cloudflare",
            "sucuri websitef":               "Sucuri",
            "mod_security":                  "ModSecurity",
            "request has been blocked":      "Generic WAF",
            "access denied by url filter":   "Generic WAF",
            "incapsula incident":            "Incapsula",
            "akamai reference":              "Akamai",
            "f5 big-ip":                     "F5 BIG-IP ASM",
            "barracuda nextgen":             "Barracuda",
            "imperva":                       "Imperva",
            "fortiweb":                      "FortiWeb",
        }

        detected = set()

        try:
            # Baseline request
            baseline = requests.get(
                url, timeout=8, verify=False,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            lines.append(f"Baseline: HTTP {baseline.status_code}")

            for hdr, name in waf_header_sigs.items():
                if hdr in baseline.headers:
                    detected.add(name)
                    lines.append(f"  [header] {name} via {hdr}: {baseline.headers[hdr][:80]}")

            body_lower = baseline.text.lower()
            for sig, name in waf_body_sigs.items():
                if sig in body_lower and name not in detected:
                    detected.add(name)
                    lines.append(f"  [body]   {name} signature in baseline response")

            # Probe with a minimal SQL injection payload to trigger WAF
            probe_url = f"{url}/?id=1'%20OR%20'1'%3D'1"
            probe = requests.get(
                probe_url, timeout=8, verify=False,
                headers={"User-Agent": "Mozilla/5.0"}
            )
            lines.append(f"Probe   : HTTP {probe.status_code}")

            if probe.status_code in (403, 406, 429, 501, 503) and baseline.status_code == 200:
                lines.append("  [probe] Payload triggered a block response — WAF is active")

            probe_lower = probe.text.lower()
            for sig, name in waf_body_sigs.items():
                if sig in probe_lower and name not in detected:
                    detected.add(name)
                    lines.append(f"  [probe-body] {name} signature in block response")

        except Exception as e:
            lines.append(f"  Error: {e}")

        if detected:
            lines.append(f"WAF(s) detected: {', '.join(sorted(detected))}")
        else:
            lines.append("No WAF signatures detected (host may be unprotected or WAF is stealth)")

        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Startup helper
    # ------------------------------------------------------------------

    def _report_available_tools(self):
        """Print which CLI tools are on PATH at startup."""
        cli_tools = ["nmap", "nuclei", "whois", "subfinder", "ffuf"]
        py_tools  = [
            "robots_txt", "web_dork",
            "dns_records", "wayback", "github_dork", "asn_lookup",
            "web_crawler", "tech_fingerprint", "ssl_inspect",
            "header_analysis", "waf_detect",
        ]
        available = [t for t in cli_tools if shutil.which(t)]
        missing   = [t for t in cli_tools if not shutil.which(t)]

        print("✔ Tool Executor initialized")
        if available:
            print(f"  CLI tools ready    : {', '.join(available)}")
        if missing:
            print(f"  CLI tools missing  : {', '.join(missing)}  (install to enable)")
        print(f"  Pure-Python tools  : {', '.join(py_tools)}  (always available)")


# ---------------------------------------------------------------------------
# Standalone dependency / availability check
# ---------------------------------------------------------------------------

def check_dependencies():
    """Check Python library dependencies and CLI tool availability."""
    print("\n" + "=" * 80)
    print("TOOL EXECUTOR - DEPENDENCY CHECK")
    print("=" * 80)

    py_libs = {
        "requests": "HTTP requests",
        "dns":      "DNS queries (dnspython)",
    }
    for lib, desc in py_libs.items():
        try:
            __import__(lib)
            print(f"✔ {lib:20} – {desc}")
        except ImportError:
            print(f"✗ {lib:20} – {desc}  (MISSING)")

    print()
    cli_tools = ["nmap", "nuclei", "whois", "subfinder", "ffuf"]
    for tool in cli_tools:
        found = shutil.which(tool)
        status = (
            f"✔  found at {found}"
            if found
            else "–  not found (Python fallback will be used)"
        )
        print(f"  {tool:12} {status}")

    print("=" * 80 + "\n")


if __name__ == "__main__":
    check_dependencies()