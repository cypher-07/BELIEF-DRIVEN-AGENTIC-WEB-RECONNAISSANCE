"""
Reporter Agent - Generates final reports using OpenAI LLM
"""

from datetime import datetime
from typing import List, Dict, Any
from models import Target, ToolLog, Finding
from llm_client import LLMClient
import llm_logger as llm_logger_module


class ReporterAgent:
    """
    Generates final penetration testing report using LLM + structured template.
    """

    def __init__(self):
        self.llm_client = LLMClient(agent_name="reporter")

    async def generate_report(
        self,
        primary_target: str,
        scope: List[str],
        out_of_scope: List[str],
        targets: List[Target],
        tool_logs: List[ToolLog],
        findings: List[Finding],
        discovered_issues: List[Dict] = None,
        discovered_paths: List[Dict] = None,
        whois_info: List[Dict] = None,
        dns_info: List[Dict] = None,
        ssl_info: List[Dict] = None,
        tech_info: List[Dict] = None,
        waf_info: List[Dict] = None,
        asn_info: List[Dict] = None,
    ) -> str:
        print("\n📄 REPORTER AGENT")
        print("-" * 80)
        print("Generating report...")

        discovered_issues = discovered_issues or []
        discovered_paths  = discovered_paths  or []
        whois_info        = whois_info        or []
        dns_info          = dns_info          or []
        ssl_info          = ssl_info          or []
        tech_info         = tech_info         or []
        waf_info          = waf_info          or []
        asn_info          = asn_info          or []

        try:
            llm_narrative = await self._call_llm(
                primary_target, scope, out_of_scope,
                targets, tool_logs, findings,
                discovered_issues, discovered_paths, whois_info,
                dns_info, ssl_info, tech_info, waf_info, asn_info,
            )
            print("✔ Report generated")
        except Exception as e:
            print(f"⚠️  LLM narrative failed: {e} — using template only")
            llm_narrative = None

        return self._assemble_report(
            primary_target, scope, out_of_scope,
            targets, tool_logs, findings,
            discovered_issues, discovered_paths, whois_info,
            llm_narrative,
            dns_info, ssl_info, tech_info, waf_info, asn_info,
        )

    # ------------------------------------------------------------------
    # LLM narrative (executive summary + recommendations)
    # ------------------------------------------------------------------

    async def _call_llm(
        self, primary_target, scope, out_of_scope,
        targets, tool_logs, findings,
        discovered_issues, discovered_paths, whois_info,
        dns_info=None, ssl_info=None, tech_info=None, waf_info=None, asn_info=None,
    ) -> str:
        system_message = """You are a professional penetration tester writing an executive summary.
Write 3-5 concise paragraphs covering:
1. What was tested and the overall risk posture
2. The most significant findings and their business impact
3. Prioritised recommendations

Be specific, professional, and non-technical enough for a manager to understand."""

        issues_text = "\n".join(
            f"  [{i['severity']}] {i['title']} on {i['target']}: {i['description']}"
            for i in discovered_issues
        ) or "  None"

        paths_text = "\n".join(
            f"  {p['path']} (HTTP {p['status_code']}) on {p['target']}"
            for p in discovered_paths
        ) or "  None"

        whois_text = "\n".join(
            f"  {w['target']}: registrar={w.get('registrar')}, "
            f"email={w.get('registrant_email')}, expires={w.get('expiry_date')}"
            for w in whois_info
        ) or "  None"

        dns_text = "\n".join(
            f"  {d['target']}: {len(d.get('records', []))} records, "
            f"SPF={'yes' if d.get('has_spf') else 'MISSING'}, "
            f"DMARC={'yes' if d.get('has_dmarc') else 'MISSING'}"
            for d in (dns_info or [])
        ) or "  None"

        ssl_text = "\n".join(
            f"  {s['target']}: {s.get('protocol','?')}, issuer={s.get('issuer','?')}, "
            f"expires={s.get('expiry_date','?')}, days_left={s.get('days_remaining','?')}, "
            f"issues={s.get('issues', [])}"
            for s in (ssl_info or [])
        ) or "  None"

        tech_text = "\n".join(
            f"  {t['target']}: {t.get('summary', '')}"
            for t in (tech_info or [])
        ) or "  None"

        waf_text = "\n".join(
            f"  {w['target']}: detected={w.get('waf_detected')}, "
            f"WAFs={w.get('waf_names', [])}"
            for w in (waf_info or [])
        ) or "  None"

        asn_text = "\n".join(
            f"  {a['target']}: {a.get('summary', '')}"
            for a in (asn_info or [])
        ) or "  None"

        prompt = f"""TARGET: {primary_target}
DATE: {datetime.now().strftime('%Y-%m-%d')}
SCOPE: {', '.join(scope)}
TARGETS SCANNED: {len(targets)}
TOOL EXECUTIONS: {len(tool_logs)}

VULNERABILITIES / ISSUES:
{issues_text}

DISCOVERED PATHS:
{paths_text}

WHOIS INTELLIGENCE:
{whois_text}

DNS RECORDS:
{dns_text}

SSL/TLS POSTURE:
{ssl_text}

TECHNOLOGY STACK:
{tech_text}

WAF DETECTION:
{waf_text}

ASN / NETWORK:
{asn_text}

Write the executive summary and recommendations now."""

        return await self.llm_client.call(prompt=prompt, system_message=system_message)

    # ------------------------------------------------------------------
    # Structured template assembly
    # ------------------------------------------------------------------

    def _assemble_report(
        self, primary_target, scope, out_of_scope,
        targets, tool_logs, findings,
        discovered_issues, discovered_paths, whois_info,
        llm_narrative,
        dns_info=None, ssl_info=None, tech_info=None, waf_info=None, asn_info=None,
    ) -> str:
        sep  = "=" * 80
        dash = "-" * 80
        now  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # Severity counts — use grouped issues so summary matches detail section
        grouped_for_summary = self._group_issues(discovered_issues) if discovered_issues else []
        sev_counts: Dict[str, int] = {}
        for g in grouped_for_summary:
            sev_counts[g["severity"]] = sev_counts.get(g["severity"], 0) + 1

        # Determine which tools were actually run
        tools_used = set(log.tool_name.lower() for log in tool_logs)

        lines = [
            sep,
            "PENETRATION TESTING REPORT",
            sep,
            "",
            "SCAN INFORMATION",
            dash,
            f"Primary Target : {primary_target}",
            f"Scan Date      : {now}",
            f"Scope          : {', '.join(scope)}",
            f"Out of Scope   : {', '.join(out_of_scope) if out_of_scope else 'None'}",
            "",
        ]

        # ── Executive Summary ─────────────────────────────────────────────
        lines += [
            "EXECUTIVE SUMMARY",
            dash,
            llm_narrative if llm_narrative else (
                f"Automated recon and scanning of {primary_target} identified "
                f"{len(targets)} target(s), executed {len(tool_logs)} tool run(s), "
                f"and found {len(discovered_issues)} security issue(s)."
            ),
            "",
        ]

        # ── Findings Summary (only if nuclei ran and found something) ─────
        if discovered_issues:
            lines += [
                "FINDINGS SUMMARY",
                dash,
                self._severity_table(sev_counts),
                "",
            ]

        # ── Subdomain / Target Discovery (only if subfinder or nmap ran) ──
        discovered_targets = [t for t in targets if t.discovered_by]
        if discovered_targets and ("subfinder" in tools_used or "nmap" in tools_used):
            lines += ["DISCOVERED TARGETS", dash]
            for t in discovered_targets:
                lines.append(f"  {t.url}  (discovered from {t.discovered_by})")
            lines.append("")

        # ── Vulnerability Details (only if nuclei ran) ────────────────────
        if "nuclei" in tools_used and discovered_issues:
            lines += ["VULNERABILITY DETAILS", dash]
            grouped = self._group_issues(discovered_issues)
            for i, group in enumerate(grouped, 1):
                targets_str = ", ".join(sorted(group["targets"]))
                lines += [
                    f"{i}. [{group['severity']}] {group['title']}",
                    f"   Targets     : {targets_str}",
                ]
                # Header super-group: list each missing header on its own line
                if group.get("headers"):
                    lines.append(f"   Missing     :")
                    for h in sorted(group["headers"]):
                        lines.append(f"                 • {h}")
                else:
                    lines.append(f"   Description : {group['description']}")
                lines.append("")

        # ── Discovered Paths (ffuf + robots.txt + web_dork + crawler + wayback + github) ──
        path_tools_used = {
            "ffuf", "robots_txt", "web_dork", "web_crawler", "wayback", "github_dork"
        } & tools_used
        if path_tools_used and discovered_paths:
            lines += ["DISCOVERED PATHS / DIRECTORIES", dash]

            source_order = ["ffuf", "robots_txt", "web_crawler", "web_dork",
                            "wayback", "github_dork"]
            source_labels = {
                "ffuf":        "Directory Fuzzing (ffuf)",
                "robots_txt":  "robots.txt / Sitemap",
                "web_crawler": "Web Crawler",
                "web_dork":    "Web Dork (DuckDuckGo)",
                "wayback":     "Wayback Machine (historical URLs)",
                "github_dork": "GitHub Dork (code/secrets search)",
            }
            by_source: Dict[str, list] = {}
            for p in discovered_paths:
                src = p.get("tool", "ffuf")
                by_source.setdefault(src, []).append(p)

            for src in source_order:
                if src not in by_source:
                    continue
                lines.append(f"  [{source_labels[src]}]")
                entries = by_source[src]
                # Wayback and GitHub store full URLs in path — display them differently
                if src in ("wayback", "github_dork"):
                    for p in entries[:50]:
                        lines.append(f"    {p['path']}")
                else:
                    for p in entries:
                        raw_path = p["path"]
                        path = raw_path if raw_path.startswith("/") else f"/{raw_path}"
                        code = p["status_code"]
                        code_str = f"HTTP {code}" if code and code != 0 else "indexed"
                        lines.append(f"    [{code_str}] {p['target']}{path}")
                lines.append("")

        # ── WHOIS Intelligence (only if whois ran) ────────────────────────
        if "whois" in tools_used and whois_info:
            lines += ["WHOIS INTELLIGENCE", dash]
            for w in whois_info:
                lines.append(f"  Target     : {w['target']}")
                if w.get("registrar"):        lines.append(f"  Registrar  : {w['registrar']}")
                if w.get("registrant_name"):  lines.append(f"  Registrant : {w['registrant_name']}")
                if w.get("registrant_org"):   lines.append(f"  Org        : {w['registrant_org']}")
                if w.get("registrant_email"): lines.append(f"  Email      : {w['registrant_email']}")
                if w.get("abuse_email"):      lines.append(f"  Abuse      : {w['abuse_email']}")
                if w.get("creation_date"):    lines.append(f"  Created    : {w['creation_date']}")
                if w.get("expiry_date"):      lines.append(f"  Expires    : {w['expiry_date']}")
                if w.get("name_servers"):
                    lines.append(f"  Name Servers: {', '.join(w['name_servers'])}")
                if w.get("sensitive_notes"):  lines.append(f"  Notes      : {w['sensitive_notes']}")
                lines.append("")

        # ── DNS Records (only if dns_records ran) ────────────────────────
        if "dns_records" in tools_used and dns_info:
            lines += ["DNS RECORDS", dash]
            for d in dns_info:
                lines.append(f"  Target     : {d['target']}")
                lines.append(f"  SPF        : {'Present' if d.get('has_spf') else 'MISSING — email spoofing possible'}")
                lines.append(f"  DMARC      : {'Present' if d.get('has_dmarc') else 'MISSING — email spoofing possible'}")
                if d.get("missing_email_security"):
                    lines.append(f"  Missing    : {', '.join(d['missing_email_security'])}")
                records = d.get("records", [])
                if records:
                    lines.append(f"  Records ({len(records)}):")
                    for r in records[:20]:
                        lines.append(f"    [{r['type']}] {r['value']}")
                if d.get("security_notes"):
                    lines.append(f"  Notes      : {d['security_notes']}")
                lines.append("")

        # ── ASN / Network (only if asn_lookup ran) ───────────────────────
        if "asn_lookup" in tools_used and asn_info:
            lines += ["ASN / NETWORK INTELLIGENCE", dash]
            for a in asn_info:
                lines.append(f"  Target     : {a['target']}")
                if a.get("ip"):              lines.append(f"  IP Address : {a['ip']}")
                if a.get("asn"):             lines.append(f"  ASN        : {a['asn']}")
                if a.get("asn_description"): lines.append(f"  Provider   : {a['asn_description']}")
                if a.get("asn_cidr"):        lines.append(f"  ASN CIDR   : {a['asn_cidr']}")
                if a.get("country"):         lines.append(f"  Country    : {a['country']}")
                if a.get("network_name"):    lines.append(f"  Network    : {a['network_name']}")
                lines.append("")

        # ── SSL/TLS (only if ssl_inspect ran) ────────────────────────────
        if "ssl_inspect" in tools_used and ssl_info:
            lines += ["SSL / TLS INSPECTION", dash]
            for s in ssl_info:
                lines.append(f"  Target     : {s['target']}")
                if s.get("protocol"):        lines.append(f"  Protocol   : {s['protocol']}")
                if s.get("cipher"):          lines.append(f"  Cipher     : {s['cipher']}")
                if s.get("issuer"):          lines.append(f"  Issuer     : {s['issuer']}")
                if s.get("subject_cn"):      lines.append(f"  Subject CN : {s['subject_cn']}")
                if s.get("expiry_date"):     lines.append(f"  Expires    : {s['expiry_date']}")
                if s.get("days_remaining") is not None:
                    days = s["days_remaining"]
                    flag = "  *** URGENT ***" if days < 30 else ""
                    lines.append(f"  Days Left  : {days}{flag}")
                if s.get("san_count"):       lines.append(f"  SANs       : {s['san_count']}")
                if s.get("san_sample"):
                    lines.append(f"  SAN sample : {', '.join(s['san_sample'][:5])}")
                if s.get("issues"):
                    lines.append(f"  Issues     :")
                    for issue in s["issues"]:
                        lines.append(f"    • {issue}")
                lines.append("")

        # ── Technology Fingerprint (only if tech_fingerprint or header_analysis ran) ──
        tech_tools = {"tech_fingerprint", "header_analysis"} & tools_used
        if tech_tools and tech_info:
            lines += ["TECHNOLOGY STACK", dash]
            seen_targets = set()
            for t in tech_info:
                tgt = t["target"]
                if tgt in seen_targets:
                    continue
                seen_targets.add(tgt)
                lines.append(f"  Target     : {tgt}")
                techs = t.get("technologies", [])
                if techs:
                    by_cat: Dict[str, list] = {}
                    for item in techs:
                        cat = item.get("category", "Other")
                        by_cat.setdefault(cat, []).append(item.get("name", ""))
                    for cat, names in sorted(by_cat.items()):
                        lines.append(f"  {cat:<18}: {', '.join(names)}")
                if t.get("summary"):
                    lines.append(f"  Summary    : {t['summary']}")
                lines.append("")

        # ── WAF Detection (only if waf_detect ran) ───────────────────────
        if "waf_detect" in tools_used and waf_info:
            lines += ["WAF DETECTION", dash]
            for w in waf_info:
                lines.append(f"  Target     : {w['target']}")
                detected = w.get("waf_detected", False)
                lines.append(f"  WAF        : {'DETECTED' if detected else 'Not detected'}")
                if w.get("waf_names"):
                    lines.append(f"  WAF Name   : {', '.join(w['waf_names'])}")
                if w.get("evidence"):
                    lines.append(f"  Evidence   :")
                    for ev in w["evidence"]:
                        lines.append(f"    • {ev}")
                lines.append("")

        # ── Scanned Targets (always shown) ───────────────────────────────
        lines += ["SCANNED TARGETS", dash, f"Total: {len(targets)}", ""]
        for t in targets:
            src    = f"  (from {t.discovered_by})" if t.discovered_by else "  (primary)"
            status = "✔" if t.checked else "○"
            lines.append(f"  {status} {t.url}{src}")
        lines.append("")

        # ── Tool Executions (always shown) ────────────────────────────────
        lines += ["TOOL EXECUTIONS", dash]
        tool_counts: Dict[str, int] = {}
        for log in tool_logs:
            tool_counts[log.tool_name] = tool_counts.get(log.tool_name, 0) + 1
        for tool, count in sorted(tool_counts.items()):
            lines.append(f"  {tool}: {count} execution(s)")
        lines.append("")

        # ── LLM Token Usage & Cost (always shown) ────────────────────────
        lines += ["LLM TOKEN USAGE & COST ESTIMATE", dash]
        try:
            stats = llm_logger_module.get_logger().get_stats()
            if stats and stats.get("groups"):
                lines += [
                    f"  API Calls : {stats['total_calls']}  "
                    f"(v {stats['successful_calls']} succeeded, "
                    f"x {stats['failed_calls']} failed)",
                    "",
                ]
                for key, row in stats["groups"].items():
                    backend, model_name = key.split("/", 1)
                    backend_label = backend.upper()
                    lines += [
                        f"  [{backend_label}] {model_name}",
                        f"  {'-'*50}",
                        f"  {'Calls':<28} {row['calls']:>10,}",
                        f"  {'Prompt tokens':<28} {row['prompt_tokens']:>10,}",
                        f"  {'Response tokens':<28} {row['response_tokens']:>10,}",
                        f"  {'Total tokens':<28} {row['total_tokens']:>10,}",
                    ]
                    if backend == "openai":
                        lines += [
                            f"  {'Pricing':<28} {row['pricing']}",
                            f"  {'Est. input cost':<28} ${row['input_cost_usd']:>9.4f}",
                            f"  {'Est. output cost':<28} ${row['output_cost_usd']:>9.4f}",
                            f"  {'Est. total cost':<28} ${row['total_cost_usd']:>9.4f}",
                        ]
                    else:
                        lines.append(f"  {'Cost':<28} {'free (local)':>10}")
                    lines.append("")

                lines += [
                    f"  {'Grand total tokens':<28} {stats['grand_total_tokens']:>10,}",
                    f"  {'OpenAI cost total':<28} ${stats['openai_total_cost_usd']:>9.4f}",
                ]
            else:
                lines.append("  No LLM usage data available.")
        except Exception as e:
            lines.append(f"  Could not retrieve LLM stats: {e}")

        lines += ["", sep, "END OF REPORT", sep]
        return "\n".join(lines)

    _HEADER_PREFIXES = (
        "missing critical security headers:",
        "missing critical security header:",
        "missing security headers:",
        "missing security header:",
        "missing secure flag",
        "missing samesite",
        "missing cookie",
    )

    def _is_header_finding(self, title: str) -> bool:
        """Return True if this finding is a missing-header / missing-cookie-flag type."""
        t = title.lower().strip()
        return any(t.startswith(p) for p in self._HEADER_PREFIXES)

    def _extract_header_name(self, title: str) -> str:
        """Pull the header/attribute name out of a missing-header title."""
        import re
        t = title.strip()
        for prefix in self._HEADER_PREFIXES:
            if t.lower().startswith(prefix):
                t = t[len(prefix):].strip()
                break
        # Strip trailing parenthetical e.g. "(HSTS)"
        t = re.sub(r"\s*\(.*?\)\s*$", "", t).strip()
        return t or title

    def _group_issues(self, issues: List[Dict]) -> List[Dict]:
        """
        Grouping rules:
          1. ALL missing-security-header findings (any target) → ONE entry,
             listing every unique header name and every affected target.
          2. Everything else → grouped by normalised title (same logic as before).
        Output is sorted by (severity_order, title).
        """
        severity_order = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3, "Info": 4}

        # Bucket 1: the single super-group for all header findings
        header_bucket: Dict = {
            "title":    "Missing Security Headers",
            "severity": "Medium",          # will be upgraded if any is higher
            "targets":  set(),
            "headers":  set(),             # individual header names
            "description": "",
        }
        header_count = 0

        # Bucket 2: everything else, keyed by normalised title
        other_buckets: dict = {}

        for issue in issues:
            if self._is_header_finding(issue["title"]):
                header_count += 1
                header_bucket["targets"].add(issue["target"])
                header_bucket["headers"].add(self._extract_header_name(issue["title"]))
                # Upgrade severity to most severe seen
                if severity_order.get(issue["severity"], 9) < severity_order.get(header_bucket["severity"], 9):
                    header_bucket["severity"] = issue["severity"]
            else:
                key = issue["title"].lower().strip()
                if key not in other_buckets:
                    other_buckets[key] = {
                        "title":       issue["title"],
                        "severity":    issue["severity"],
                        "targets":     set(),
                        "headers":     None,
                        "description": issue["description"],
                    }
                b = other_buckets[key]
                b["targets"].add(issue["target"])
                if severity_order.get(issue["severity"], 9) < severity_order.get(b["severity"], 9):
                    b["severity"] = issue["severity"]
                if len(issue["description"]) > len(b["description"]):
                    b["description"] = issue["description"]

        result = []

        # Add the header super-group if any headers were found
        if header_count > 0:
            sorted_headers = sorted(header_bucket["headers"])
            header_bucket["description"] = (
                f"{len(sorted_headers)} security header(s) / cookie flag(s) are missing: "
                + ", ".join(sorted_headers)
                + ". Missing headers expose the application to attacks such as "
                  "clickjacking, XSS, MIME-sniffing, CSRF, and SSL stripping."
            )
            result.append(header_bucket)

        # Add remaining issues, sorted by severity then title
        others = sorted(
            other_buckets.values(),
            key=lambda g: (severity_order.get(g["severity"], 9), g["title"].lower()),
        )
        result.extend(others)

        return result

    def _severity_table(self, sev_counts: Dict[str, int]) -> str:
        order = ["Critical", "High", "Medium", "Low", "Info"]
        total = sum(sev_counts.values())
        if total == 0:
            return "  No security issues identified."
        rows = [f"  {'Severity':<12} {'Count':>5}",
                f"  {'-'*12} {'-'*5}"]
        for s in order:
            c = sev_counts.get(s, 0)
            if c:
                rows.append(f"  {s:<12} {c:>5}")
        rows.append(f"  {'TOTAL':<12} {total:>5}")
        return "\n".join(rows)