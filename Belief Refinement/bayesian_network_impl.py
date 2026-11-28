"""
bayesian_network.py
===================
Hard-coded Bayesian network for web reconnaissance.
CPT values from empirical data collection (bayesian_network.tex).

Graph structure (DAG):
  C2 → C3 → C4
  C3 → C8
  C1 → C5, C1 → C6, C1 → C11, C1 → C12
  C6 → C5, C6 → C7
  CS → C8, CS → C9, CS → C10   (CS is latent)

Variables:
  C1  CMS             {WordPress, Joomla, Drupal, Custom/None}
  C2  Hosting         {AWS, Cloudflare, GCP, Other}
  C3  CDN             {Cloudflare, Google Cloud, Amazon S3, Local/Other}
  C4  WAF             {CF WAF, AWS WAF, Akamai, None}
  C5  Frontend        {React, Angular, Vue, jQuery, Static}
  C6  Backend         {PHP, Python, Java, Node.js, Ruby, Unknown}
  C7  API type        {REST, None/Other}
  C8  TLS             {TLS 1.3, TLS 1.2, None}
  C9  Auth            {SSO/OAuth, Local, None}
  C10 Security hdrs   {Full, Partial, Missing}
  C11 Admin exposure  {Exposed, Hidden, None}
  C12 Sensitive files {Exposed, Hidden, None}
  CS  Security posture (latent) {Strong, Moderate, Weak}
"""

import math
from typing import Optional

# ── Variable domains ──────────────────────────────────────────────────────────

DOMAINS = {
    "C1":  ["WordPress", "Joomla", "Drupal", "Custom/None"],
    "C2":  ["AWS", "Cloudflare", "GCP", "Other"],
    "C3":  ["Cloudflare", "Google Cloud", "Amazon S3", "Local/Other"],
    "C4":  ["CF WAF", "AWS WAF", "Akamai", "None"],
    "C5":  ["React", "Angular", "Vue", "jQuery", "Static"],
    "C6":  ["PHP", "Python", "Java", "Node.js", "Ruby", "Unknown"],
    "C7":  ["REST", "None/Other"],
    "C8":  ["TLS 1.3", "TLS 1.2", "None"],
    "C9":  ["SSO/OAuth", "Local", "None"],
    "C10": ["Full", "Partial", "Missing"],
    "C11": ["Exposed", "Hidden", "None"],
    "C12": ["Exposed", "Hidden", "None"],
    "CS":  ["Strong", "Moderate", "Weak"],
}

OBSERVABLE = ["C1","C2","C3","C4","C5","C6","C7","C8","C9","C10","C11","C12"]
LATENT     = ["CS"]
ALL_VARS   = OBSERVABLE + LATENT

# Parent map (DAG edges)
PARENTS = {
    "C1":  [],
    "C2":  [],
    "C3":  ["C2"],
    "C4":  ["C3"],
    "C5":  ["C1", "C6"],
    "C6":  ["C1"],
    "C7":  ["C6"],
    "C8":  ["C3", "CS"],
    "C9":  ["CS"],
    "C10": ["CS"],
    "C11": ["C1"],
    "C12": ["C1"],
    "CS":  [],
}

# ── Priors ────────────────────────────────────────────────────────────────────

# P(C1) — Source: Wappalyzer, accessed July 2026
PRIOR_C1 = {
    "WordPress":   0.42,
    "Joomla":      0.03,
    "Drupal":      0.02,
    "Custom/None": 0.53,
}

# P(C2) — Source: BuiltWith 345.5M websites
PRIOR_C2 = {
    "AWS":        0.20,
    "Cloudflare": 0.12,
    "GCP":        0.11,
    "Other":      0.57,
}

# P(CS) — Source: ZeriFlow 896 scans
PRIOR_CS = {
    "Strong":   0.16,
    "Moderate": 0.45,
    "Weak":     0.39,
}

# ── Conditional Probability Tables ───────────────────────────────────────────
# Format: CPT[parent_values_tuple][child_value] = probability
# Single parent: CPT[parent_val][child_val]
# Two parents:   CPT[(parent1_val, parent2_val)][child_val]

# P(C3 | C2)
CPT_C3_given_C2 = {
    "AWS":        {"Cloudflare": 0.10, "Google Cloud": 0.05, "Amazon S3": 0.50, "Local/Other": 0.35},
    "Cloudflare": {"Cloudflare": 0.92, "Google Cloud": 0.02, "Amazon S3": 0.01, "Local/Other": 0.05},
    "GCP":        {"Cloudflare": 0.05, "Google Cloud": 0.85, "Amazon S3": 0.02, "Local/Other": 0.08},
    "Other":      {"Cloudflare": 0.08, "Google Cloud": 0.05, "Amazon S3": 0.04, "Local/Other": 0.83},
}

# P(C4 | C3)
CPT_C4_given_C3 = {
    "Cloudflare":   {"CF WAF": 0.99, "AWS WAF": 0.00, "Akamai": 0.00, "None": 0.01},
    "Google Cloud": {"CF WAF": 0.01, "AWS WAF": 0.02, "Akamai": 0.01, "None": 0.96},
    "Amazon S3":    {"CF WAF": 0.01, "AWS WAF": 0.88, "Akamai": 0.01, "None": 0.10},
    "Local/Other":  {"CF WAF": 0.01, "AWS WAF": 0.01, "Akamai": 0.03, "None": 0.95},
}

# P(C6 | C1) — empirical
CPT_C6_given_C1 = {
    "WordPress":   {"PHP": 1.00, "Python": 0.00, "Java": 0.00, "Node.js": 0.00, "Ruby": 0.00, "Unknown": 0.00},
    "Joomla":      {"PHP": 1.00, "Python": 0.00, "Java": 0.00, "Node.js": 0.00, "Ruby": 0.00, "Unknown": 0.00},
    "Drupal":      {"PHP": 0.95, "Python": 0.00, "Java": 0.00, "Node.js": 0.04, "Ruby": 0.00, "Unknown": 0.01},
    "Custom/None": {"PHP": 0.07, "Python": 0.19, "Java": 0.08, "Node.js": 0.07, "Ruby": 0.06, "Unknown": 0.53},
}

# P(C5 | C1, C6) — empirical (C1 adds direct signal beyond C6)
# Simplified: use C6 as primary driver, C1 refines for WordPress (jQuery dominant)
CPT_C5_given_C6 = {
    "PHP":     {"React": 0.06, "Angular": 0.01, "Vue": 0.06, "jQuery": 0.30, "Static": 0.57},
    "Python":  {"React": 0.25, "Angular": 0.01, "Vue": 0.03, "jQuery": 0.13, "Static": 0.58},
    "Java":    {"React": 0.04, "Angular": 0.00, "Vue": 0.01, "jQuery": 0.03, "Static": 0.92},
    "Node.js": {"React": 0.73, "Angular": 0.01, "Vue": 0.06, "jQuery": 0.01, "Static": 0.19},
    "Ruby":    {"React": 0.13, "Angular": 0.03, "Vue": 0.10, "jQuery": 0.12, "Static": 0.62},
    "Unknown": {"React": 0.01, "Angular": 0.01, "Vue": 0.00, "jQuery": 0.02, "Static": 0.96},
}

# P(C7 | C6) — empirical (SOAP and GraphQL dropped, collapsed to REST/None)
CPT_C7_given_C6 = {
    "PHP":     {"REST": 0.05, "None/Other": 0.95},
    "Python":  {"REST": 0.20, "None/Other": 0.80},
    "Java":    {"REST": 0.06, "None/Other": 0.94},
    "Node.js": {"REST": 0.06, "None/Other": 0.94},
    "Ruby":    {"REST": 0.68, "None/Other": 0.32},
    "Unknown": {"REST": 0.06, "None/Other": 0.94},
}

# P(C8 | C3, CS) — empirical (TLS 1.1/1.0 dropped)
CPT_C8_given_C3_CS = {
    ("Cloudflare",   "Strong"):   {"TLS 1.3": 0.95, "TLS 1.2": 0.05, "None": 0.00},
    ("Cloudflare",   "Moderate"): {"TLS 1.3": 0.93, "TLS 1.2": 0.05, "None": 0.02},
    ("Cloudflare",   "Weak"):     {"TLS 1.3": 0.90, "TLS 1.2": 0.07, "None": 0.03},
    ("Google Cloud", "Strong"):   {"TLS 1.3": 1.00, "TLS 1.2": 0.00, "None": 0.00},
    ("Google Cloud", "Moderate"): {"TLS 1.3": 0.95, "TLS 1.2": 0.05, "None": 0.00},
    ("Google Cloud", "Weak"):     {"TLS 1.3": 0.96, "TLS 1.2": 0.02, "None": 0.02},
    ("Amazon S3",    "Strong"):   {"TLS 1.3": 0.98, "TLS 1.2": 0.02, "None": 0.00},
    ("Amazon S3",    "Moderate"): {"TLS 1.3": 0.96, "TLS 1.2": 0.04, "None": 0.00},
    ("Amazon S3",    "Weak"):     {"TLS 1.3": 0.91, "TLS 1.2": 0.08, "None": 0.01},
    ("Local/Other",  "Strong"):   {"TLS 1.3": 0.89, "TLS 1.2": 0.11, "None": 0.00},
    ("Local/Other",  "Moderate"): {"TLS 1.3": 0.87, "TLS 1.2": 0.08, "None": 0.05},
    ("Local/Other",  "Weak"):     {"TLS 1.3": 0.77, "TLS 1.2": 0.11, "None": 0.12},
}

# P(C9 | CS) — empirical
CPT_C9_given_CS = {
    "Strong":   {"SSO/OAuth": 0.51, "Local": 0.09, "None": 0.40},
    "Moderate": {"SSO/OAuth": 0.53, "Local": 0.06, "None": 0.41},
    "Weak":     {"SSO/OAuth": 0.25, "Local": 0.05, "None": 0.70},
}

# P(C10 | CS) — empirical
CPT_C10_given_CS = {
    "Strong":   {"Full": 0.05, "Partial": 0.94, "Missing": 0.01},
    "Moderate": {"Full": 0.01, "Partial": 0.90, "Missing": 0.09},
    "Weak":     {"Full": 0.00, "Partial": 0.28, "Missing": 0.72},
}

# P(C11 | C1) — empirical
CPT_C11_given_C1 = {
    "WordPress":   {"Exposed": 0.68, "Hidden": 0.13, "None": 0.19},
    "Joomla":      {"Exposed": 0.71, "Hidden": 0.17, "None": 0.12},
    "Drupal":      {"Exposed": 0.85, "Hidden": 0.10, "None": 0.05},
    "Custom/None": {"Exposed": 0.11, "Hidden": 0.08, "None": 0.81},
}

# P(C12 | C1) — empirical
CPT_C12_given_C1 = {
    "WordPress":   {"Exposed": 0.44, "Hidden": 0.27, "None": 0.29},
    "Joomla":      {"Exposed": 0.52, "Hidden": 0.28, "None": 0.20},
    "Drupal":      {"Exposed": 0.32, "Hidden": 0.35, "None": 0.33},
    "Custom/None": {"Exposed": 0.10, "Hidden": 0.10, "None": 0.80},
}

# ── CPT lookup helper ─────────────────────────────────────────────────────────

def get_cpt_value(variable: str, var_val: str, parent_vals: dict) -> float:
    """
    Return P(variable = var_val | parent_vals).
    parent_vals: {parent_name: parent_value}
    """
    if variable == "C1":
        return PRIOR_C1.get(var_val, 0.0)
    elif variable == "C2":
        return PRIOR_C2.get(var_val, 0.0)
    elif variable == "CS":
        return PRIOR_CS.get(var_val, 0.0)
    elif variable == "C3":
        c2 = parent_vals["C2"]
        return CPT_C3_given_C2.get(c2, {}).get(var_val, 0.0)
    elif variable == "C4":
        c3 = parent_vals["C3"]
        return CPT_C4_given_C3.get(c3, {}).get(var_val, 0.0)
    elif variable == "C5":
        c6 = parent_vals.get("C6", "Unknown")
        return CPT_C5_given_C6.get(c6, {}).get(var_val, 0.0)
    elif variable == "C6":
        c1 = parent_vals["C1"]
        return CPT_C6_given_C1.get(c1, {}).get(var_val, 0.0)
    elif variable == "C7":
        c6 = parent_vals["C6"]
        return CPT_C7_given_C6.get(c6, {}).get(var_val, 0.0)
    elif variable == "C8":
        c3 = parent_vals["C3"]
        cs = parent_vals["CS"]
        return CPT_C8_given_C3_CS.get((c3, cs), {}).get(var_val, 0.0)
    elif variable == "C9":
        cs = parent_vals["CS"]
        return CPT_C9_given_CS.get(cs, {}).get(var_val, 0.0)
    elif variable == "C10":
        cs = parent_vals["CS"]
        return CPT_C10_given_CS.get(cs, {}).get(var_val, 0.0)
    elif variable == "C11":
        c1 = parent_vals["C1"]
        return CPT_C11_given_C1.get(c1, {}).get(var_val, 0.0)
    elif variable == "C12":
        c1 = parent_vals["C1"]
        return CPT_C12_given_C1.get(c1, {}).get(var_val, 0.0)
    return 0.0


# ── BayesianNetwork class ─────────────────────────────────────────────────────

class BayesianNetwork:
    """
    The web reconnaissance Bayesian network.
    Provides CPT lookup and marginal computation.
    """

    def __init__(self):
        self.domains = DOMAINS
        self.parents = PARENTS
        self.observable = OBSERVABLE
        self.latent = LATENT

    def get_prior(self, variable: str) -> dict[str, float]:
        """Return prior distribution for a root node."""
        if variable == "C1":
            return dict(PRIOR_C1)
        elif variable == "C2":
            return dict(PRIOR_C2)
        elif variable == "CS":
            return dict(PRIOR_CS)
        raise ValueError(f"{variable} is not a root node")

    def get_conditional(self, variable: str, parent_vals: dict) -> dict[str, float]:
        """Return P(variable | parent_vals) as a dict over domain values."""
        return {
            val: get_cpt_value(variable, val, parent_vals)
            for val in self.domains[variable]
        }

    def compute_marginal(self, variable: str,
                         evidence: dict[str, str]) -> dict[str, float]:
        """
        Compute P(variable | evidence) by summing over latent variables.
        Uses enumeration over CS (the only latent variable).
        evidence: {variable_name: observed_value}
        """
        if variable in evidence:
            # Hard evidence — delta distribution
            val = evidence[variable]
            return {v: (1.0 if v == val else 0.0) for v in self.domains[variable]}

        probs = {val: 0.0 for val in self.domains[variable]}

        # Sum over CS (latent)
        for cs_val in self.domains["CS"]:
            p_cs = PRIOR_CS[cs_val]

            # If CS is in evidence, use it directly
            if "CS" in evidence:
                if evidence["CS"] != cs_val:
                    continue
                p_cs = 1.0

            for var_val in self.domains[variable]:
                # Build parent assignment
                pa = self._resolve_parents(variable, evidence, {"CS": cs_val})
                p = get_cpt_value(variable, var_val, pa) * p_cs
                probs[var_val] += p

        # Normalise
        total = sum(probs.values())
        if total > 0:
            probs = {k: v / total for k, v in probs.items()}

        return probs

    def _resolve_parents(self, variable: str,
                          evidence: dict[str, str],
                          latent_assignment: dict[str, str]) -> dict[str, str]:
        """
        Build a parent value dict for CPT lookup.
        Uses evidence where available, falls back to modal value.
        """
        pa = {}
        for parent in self.parents[variable]:
            if parent in evidence:
                pa[parent] = evidence[parent]
            elif parent in latent_assignment:
                pa[parent] = latent_assignment[parent]
            else:
                # Use modal (most probable) value as fallback
                domain = self.domains[parent]
                pa[parent] = domain[0]
        return pa
