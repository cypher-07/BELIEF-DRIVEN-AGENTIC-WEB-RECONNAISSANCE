"""
Main Orchestrator - Coordinates the entire workflow
"""

import asyncio
import llm_logger as llm_logger_module
from llm_logger import LLMLogger
from config import Config
from database import Database
from scan_folder_manager import ScanFolderManager
from user_interface import (
    get_scan_context,
    get_target_and_scope,
    get_plan_approval,
    get_target_approval,
    get_final_approval,
    display_findings,
    display_progress,
    display_report,
)
from planner_agent import PlannerAgent
from tool_executor import ToolExecutor
from parser_agent import ParserAgent
from evaluator_agent import EvaluatorAgent
from reporter_agent import ReporterAgent


class Orchestrator:
    """
    Main orchestrator that runs the workflow
    """

    def __init__(self):
        Config.validate()

        self.db = Database()
        self.folder_manager = None

        self.planner = PlannerAgent(self.db.available_tools, self.db.available_actions)
        self.executor = ToolExecutor()
        self.parser = ParserAgent(self.db)
        self.evaluator = EvaluatorAgent()
        self.reporter = ReporterAgent()

        # Workflow state
        self.scan_plan = None
        self.primary_target = None
        self.context_name = "Full Pentest"
        self.context_focus = ""

    async def run(self):
        print("\n" + "=" * 80)
        print("🎯 AGENTIC RECON & SCANNING SYSTEM")
        print("=" * 80)

        # STEP 1: Get user input (operation type + target + scope)
        await self.step1_get_user_input()

        # Initialize folder structure and redirect LLM logger into it
        self.folder_manager = ScanFolderManager(self.primary_target)
        llm_logger_module._logger = LLMLogger(log_dir=str(self.folder_manager.get_logs_dir()))

        # STEP 2: Planning loop (with human approval)
        await self.step2_planning_loop()

        # STEP 3: Execute scans (with target discovery loop)
        await self.step3_execution_loop()

        # STEP 4: Evaluation
        findings = await self.step4_evaluation()

        # STEP 5: Final approval and report
        await self.step5_final_report(findings)

        # Save additional files
        self.folder_manager.save_target_list(self.db.targets)
        self.folder_manager.save_findings(findings)
        self.folder_manager.print_summary()

        print("\n" + "=" * 80)
        print("✅ WORKFLOW COMPLETED")
        print("=" * 80 + "\n")

    # ------------------------------------------------------------------
    # Steps
    # ------------------------------------------------------------------

    async def step1_get_user_input(self):
        """
        STEP 1: Ask user for operation type, target, scope, and out-of-scope.
        """
        # Operation context first
        self.context_name, self.context_focus = get_scan_context()

        # Then target + scope
        target, scope, out_of_scope = get_target_and_scope()

        self.primary_target = target
        self.db.scope = scope
        self.db.out_of_scope = out_of_scope
        self.db.add_target(target)

    async def step2_planning_loop(self):
        """
        STEP 2: LLM generates plan → human approves → re-plan if rejected.
        """
        approved = False
        modification_request = ""

        while not approved:
            self.scan_plan = await self.planner.create_plan(
                target=self.primary_target,
                scope=self.db.scope,
                context_name=self.context_name,
                context_focus=self.context_focus,
                modification_request=modification_request,
            )
            approved, modification_request = get_plan_approval(self.scan_plan)

    async def step3_execution_loop(self):
        """
        STEP 3: Iterative scan loop.
        Each iteration:
          1. Get all unchecked targets
          2. Scan each one (all plan actions)
          3. Parse results per tool (discover new targets / extract findings)
          4. Show newly discovered targets to user for approval
          5. Repeat until no unchecked targets remain
        """
        print("\n" + "=" * 80)
        print("⚡ EXECUTION PHASE")
        print("=" * 80)

        # Tools that only make sense on the first pass — running them again
        # on discovered subdomains wastes resources and produces no new value.
        ONE_TIME_TOOLS = {"subfinder"}

        iteration = 0

        while True:
            # Collect targets that still need scanning
            unchecked = self.db.get_unchecked_targets()

            if not unchecked:
                print("\n✔ All targets have been checked")
                break

            iteration += 1
            if iteration > Config.MAX_ITERATIONS:
                print(f"\n⚠️  Reached MAX_ITERATIONS ({Config.MAX_ITERATIONS}), stopping.")
                break

            print(f"\n{'='*80}")
            print(f"ITERATION {iteration}  —  {len(unchecked)} target(s) to scan")
            print(f"{'='*80}")

            # ── Scan every unchecked target ──────────────────────────────
            for i, target in enumerate(unchecked):
                display_progress(i + 1, len(unchecked), f"Scanning {target.url}")

                # Run all planned tools against this target
                for action in self.scan_plan.actions:
                    # Skip one-time tools on subsequent iterations —
                    # subfinder on a newly discovered subdomain adds no value
                    if iteration > 1 and action.tool in ONE_TIME_TOOLS:
                        print(f"      ⏭  Skipping {action.tool} (one-time tool, already ran in iteration 1)")
                        continue

                    log = await self.executor.execute(
                        tool=action.tool,
                        action=action.action,
                        target=target.url,
                    )
                    self.db.add_tool_log(log)
                    saved_path = self.folder_manager.save_tool_output(
                        tool=log.tool_name,
                        target=log.target,
                        output=log.output,
                    )
                    print(f"      💾 Saved → {saved_path}")

                # Mark done BEFORE parsing so the parser's known-IP cache
                # includes this target when filtering candidates
                self.db.mark_target_checked(target.url)

                # Parse this target's logs — route per tool type
                logs = self.db.get_logs_for_target(target.url)
                await self.parser.parse_and_discover(target.url, logs)

            # ── Target approval for next iteration ───────────────────────
            newly_found = self.db.get_unchecked_targets()

            if not newly_found:
                print("\n✔ No new targets discovered in this iteration")
                continue  # will break on next while-check

            print(f"\n  Discovered {len(newly_found)} new target(s) after iteration {iteration}")
            approved_targets = get_target_approval(newly_found)

            # Deny = mark checked so they are permanently skipped
            approved_urls = {t.url for t in approved_targets}
            for t in newly_found:
                if t.url not in approved_urls:
                    self.db.mark_target_checked(t.url)
                    print(f"  ✗ Skipping denied target: {t.url}")

            if approved_targets:
                print(f"  ✔ {len(approved_targets)} target(s) queued for next iteration")

        print(f"\n✔ Execution complete — {iteration} iteration(s) performed")

    async def step4_evaluation(self):
        """
        STEP 4: LLM evaluates all tool logs and ranks findings by severity.
        """
        findings = await self.evaluator.evaluate(self.db.tool_logs)

        for finding in findings:
            self.db.add_finding(finding)

        display_findings(findings)
        return findings

    async def step5_final_report(self, findings):
        """
        STEP 5: Human approves → LLM generates report → save to disk.
        """
        approved = get_final_approval(
            total_targets=len(self.db.targets),
            total_tools=len(self.db.tool_logs),
            findings_count=len(findings),
        )

        if not approved:
            print("Workflow stopped without generating report.")
            return

        report = await self.reporter.generate_report(
            primary_target=self.primary_target,
            scope=self.db.scope,
            out_of_scope=self.db.out_of_scope,
            targets=self.db.targets,
            tool_logs=self.db.tool_logs,
            findings=findings,
            discovered_issues=self.parser.discovered_issues,
            discovered_paths=self.parser.discovered_paths,
            whois_info=self.parser.whois_info,
            dns_info=self.parser.dns_info,
            ssl_info=self.parser.ssl_info,
            tech_info=self.parser.tech_info,
            waf_info=self.parser.waf_info,
            asn_info=self.parser.asn_info,
        )

        display_report(report)
        self.folder_manager.save_report(report)
        print(f"✔ All files saved to: {self.folder_manager.scan_folder}")


async def main():
    """Entry point"""
    try:
        orchestrator = Orchestrator()
        await orchestrator.run()
    except KeyboardInterrupt:
        print("\n\n⚠️  Workflow interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Error: {e}")
        if Config.DEBUG:
            raise


if __name__ == "__main__":
    asyncio.run(main())