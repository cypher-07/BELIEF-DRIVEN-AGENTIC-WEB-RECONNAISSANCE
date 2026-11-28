"""
User interface functions
Handles all user input and display
"""

from typing import List, Tuple
from models import ScanPlan, Finding


def get_scan_context() -> Tuple[str, str]:
    """
    Ask the user to describe their objective in free text.

    Returns:
        (context_name, context_focus) – both passed to the planner
    """
    print("\n" + "=" * 80)
    print("🎯 OPERATION CONTEXT")
    print("=" * 80)
    print("\nDescribe what you want to do. Examples:")
    print('  "Full recon and vulnerability scan"')
    print('  "Only check for open ports and services"')
    print('  "Look for hidden directories and sensitive files"')
    print('  "Check for CVEs and misconfigurations on the web app"')
    print()

    while True:
        objective = input("What is your objective? ").strip()
        if objective:
            break
        print("  Please enter an objective.")

    print(f"\n✔ Objective: {objective}")
    return objective, objective


def get_target_and_scope() -> Tuple[str, List[str], List[str]]:
    """
    Get target and scope information from user.

    Returns:
        (target, scope_list, out_of_scope_list)
    """
    print("\n" + "=" * 80)
    print("🎯 TARGET & SCOPE DEFINITION")
    print("=" * 80)

    target = input("\nEnter target (domain/IP): ").strip()

    print("\n📋 Scope definition (optional - press Enter to include everything):")
    scope_input = input("  In-scope domains/IPs (comma-separated): ").strip()
    scope = [s.strip() for s in scope_input.split(",")] if scope_input else ["*"]

    out_scope_input = input("  Out-of-scope domains/IPs (comma-separated): ").strip()
    out_of_scope = [s.strip() for s in out_scope_input.split(",")] if out_scope_input else []

    print(f"\n✔ Primary target: {target}")
    print(f"✔ Scope: {', '.join(scope)}")
    if out_of_scope:
        print(f"✔ Out of scope: {', '.join(out_of_scope)}")

    return target, scope, out_of_scope


def get_target_approval(pending_targets: list) -> list:
    """
    Show newly discovered targets to the user and let them decide
    which ones to actually scan.

    Args:
        pending_targets: List of Target objects awaiting approval

    Returns:
        List of Target objects approved for scanning
    """
    print("\n" + "=" * 80)
    print("👤 TARGET APPROVAL")
    print("=" * 80)
    print(f"\n{len(pending_targets)} new target(s) discovered:\n")

    for i, target in enumerate(pending_targets, 1):
        source = f"  (from {target.discovered_by})" if target.discovered_by else ""
        print(f"  [{i}] {target.url}{source}")

    print()
    print("  Options:")
    print("    approve all  – scan all discovered targets")
    print("    deny all     – skip all discovered targets")
    print("    custom       – choose individually")
    print()

    while True:
        choice = input("Your choice: ").strip().lower()
        if choice in ("approve all", "a", "approve"):
            print("✔ All targets approved\n")
            return list(pending_targets)
        elif choice in ("deny all", "d", "deny"):
            print("✗ All targets denied\n")
            return []
        elif choice in ("custom", "c"):
            approved = []
            print()
            for target in pending_targets:
                ans = input(f"  Scan {target.url}? (yes/no): ").strip().lower()
                if ans in ("yes", "y"):
                    approved.append(target)
            print(f"\n✔ {len(approved)} of {len(pending_targets)} targets approved\n")
            return approved
        else:
            print("  Please enter 'approve all', 'deny all', or 'custom'.")


def get_plan_approval(scan_plan: ScanPlan) -> Tuple[bool, str]:
    """
    Get user approval for scan plan.

    Returns:
        (approved, modification_request)
    """
    print("\n" + "=" * 80)
    print("👤 HUMAN APPROVAL REQUIRED")
    print("=" * 80)
    print("\nProposed Scan Plan:")
    print(f"  Target    : {scan_plan.target}")
    print(f"  Objective : {getattr(scan_plan, 'context_name', 'N/A')}")
    print(f"  Scope     : {', '.join(scan_plan.scope)}\n")

    print("Actions:")
    for action in scan_plan.actions:
        print(f"  {action.rank}. {action.action} ({action.tool})")
        print(f"     → {action.reason}")

    print()
    response = input("Approve this plan? (yes/no/modify): ").strip().lower()

    if response == "yes":
        print("✔ Plan approved\n")
        return True, ""
    elif response == "no":
        print("✗ Plan rejected - exiting")
        exit(0)
    else:
        modifications = input("What modifications do you want? ").strip()
        print(f"📝 Will send modifications to planner: {modifications}\n")
        return False, modifications


def get_final_approval(total_targets: int, total_tools: int, findings_count: int) -> bool:
    """
    Get final approval before generating report.

    Returns:
        approved (bool)
    """
    print("\n" + "=" * 80)
    print("👤 FINAL APPROVAL")
    print("=" * 80)
    print(f"\nScan Summary:")
    print(f"  • Targets scanned : {total_targets}")
    print(f"  • Tools executed  : {total_tools}")
    print(f"  • Findings        : {findings_count}")

    response = input("\nProceed with report generation? (yes/no): ").strip().lower()

    if response == "yes":
        print("✔ Approved - generating report...\n")
        return True
    else:
        print("✗ Report generation cancelled")
        return False


def display_findings(findings: List[Finding]):
    """Display findings to user."""
    print("\n" + "=" * 80)
    print("📊 IMPORTANT FINDINGS")
    print("=" * 80 + "\n")

    if not findings:
        print("No critical findings identified.")
        return

    for finding in findings:
        print(f"{finding.rank}. [{finding.severity}] {finding.title}")
        print(f"   Target: {finding.target}")
        if finding.description:
            print(f"   {finding.description}")
        print()


def display_progress(current: int, total: int, message: str):
    """Display progress information."""
    print(f"\n[{current}/{total}] {message}")


def display_report(report: str):
    """Display the final report."""
    print("\n" + "=" * 80)
    print("📄 FINAL REPORT")
    print("=" * 80)
    print(report)
    print("=" * 80 + "\n")