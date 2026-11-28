"""
Scan Folder Manager - Organizes scan outputs into folders
"""

import os
from pathlib import Path
from datetime import datetime
import json
import shutil


class ScanFolderManager:
    """
    Manages folder structure for scan outputs
    
    Structure:
    scans/
    └── example_com_20260126_103045/
        ├── scan_info.json
        ├── logs/
        │   └── llm_interactions.log
        ├── tool_outputs/
        │   ├── subfinder_example_com.txt
        │   └── nmap_example_com.txt
        ├── targets/
        │   ├── api_example_com/
        │   │   └── tool_outputs/
        │   └── admin_example_com/
        │       └── tool_outputs/
        └── report.txt
    """
    
    def __init__(self, primary_target: str, base_dir: str = "scans"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
        
        # Create main scan folder with timestamp
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_target = self._sanitize_name(primary_target)
        self.scan_folder = self.base_dir / f"{safe_target}_{timestamp}"
        self.scan_folder.mkdir(exist_ok=True)
        
        # Create subdirectories
        self.logs_dir = self.scan_folder / "logs"
        self.logs_dir.mkdir(exist_ok=True)
        
        self.tool_outputs_dir = self.scan_folder / "tool_outputs"
        self.tool_outputs_dir.mkdir(exist_ok=True)
        
        self.targets_dir = self.scan_folder / "targets"
        self.targets_dir.mkdir(exist_ok=True)
        
        # Store primary target
        self.primary_target = primary_target
        
        # Save scan info
        self._save_scan_info()
        
        print(f"✓ Scan folder created: {self.scan_folder}")
    
    def _sanitize_name(self, name: str) -> str:
        """Sanitize a name for use in filesystem"""
        # Remove protocol
        name = name.replace('https://', '').replace('http://', '')
        # Remove www
        name = name.replace('www.', '')
        # Replace invalid characters
        name = name.replace('/', '_').replace('\\', '_')
        name = name.replace(':', '_').replace('*', '_')
        name = name.replace('?', '_').replace('"', '_')
        name = name.replace('<', '_').replace('>', '_')
        name = name.replace('|', '_').replace('.', '_')
        return name
    
    def _save_scan_info(self):
        """Save scan metadata"""
        info = {
            "primary_target": self.primary_target,
            "scan_started": datetime.now().isoformat(),
            "scan_folder": str(self.scan_folder)
        }
        
        with open(self.scan_folder / "scan_info.json", 'w') as f:
            json.dump(info, f, indent=2)
    
    def get_target_folder(self, target: str, create: bool = True) -> Path:
        """
        Get folder for a specific target (creates subfolder if needed)
        
        Args:
            target: Target domain/IP
            create: Whether to create the folder if it doesn't exist
            
        Returns:
            Path to target folder
        """
        # If it's the primary target, use root folder
        if self._normalize_target(target) == self._normalize_target(self.primary_target):
            return self.scan_folder
        
        # Otherwise create subfolder in targets/
        safe_target = self._sanitize_name(target)
        target_folder = self.targets_dir / safe_target
        
        if create and not target_folder.exists():
            target_folder.mkdir(exist_ok=True)
            
            # Create tool_outputs subfolder
            (target_folder / "tool_outputs").mkdir(exist_ok=True)
            
            print(f"  📁 Created subfolder for: {target}")
        
        return target_folder
    
    def _normalize_target(self, target: str) -> str:
        """Normalize target for comparison"""
        return target.lower().replace('https://', '').replace('http://', '').replace('www.', '').rstrip('/')
    
    def save_tool_output(self, tool: str, target: str, output: str) -> str:
        """
        Save tool output to appropriate folder
        
        Args:
            tool: Tool name
            target: Target that was scanned
            output: Tool output
            
        Returns:
            Path to saved file
        """
        target_folder = self.get_target_folder(target)
        
        # Determine output directory
        if target_folder == self.scan_folder:
            output_dir = self.tool_outputs_dir
        else:
            output_dir = target_folder / "tool_outputs"
        
        # Create filename
        safe_target = self._sanitize_name(target)
        timestamp = datetime.now().strftime("%H%M%S")
        filename = f"{tool}_{safe_target}_{timestamp}.txt"
        filepath = output_dir / filename
        
        # Save output
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(output)
        
        return str(filepath)
    
    def save_report(self, report: str, filename: str = "report.txt") -> str:
        """
        Save final report
        
        Args:
            report: Report content
            filename: Report filename
            
        Returns:
            Path to saved file
        """
        filepath = self.scan_folder / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(report)
        
        print(f"✓ Report saved: {filepath}")
        return str(filepath)
    
    def get_logs_dir(self) -> Path:
        """Get logs directory for LLM logging"""
        return self.logs_dir
    
    def save_target_list(self, targets: list) -> str:
        """
        Save list of all discovered targets
        
        Args:
            targets: List of Target objects
            
        Returns:
            Path to saved file
        """
        filepath = self.scan_folder / "discovered_targets.txt"
        
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write("DISCOVERED TARGETS\n")
            f.write("="*80 + "\n\n")
            
            for target in targets:
                status = "[SCANNED]" if target.checked else "[PENDING]"
                discovered = f" (from {target.discovered_by})" if target.discovered_by else " (primary)"
                f.write(f"{status} {target.url}{discovered}\n")
        
        return str(filepath)
    
    def save_findings(self, findings: list) -> str:
        """
        Save findings to JSON file
        
        Args:
            findings: List of Finding objects
            
        Returns:
            Path to saved file
        """
        filepath = self.scan_folder / "findings.json"
        
        findings_data = [
            {
                "rank": f.rank,
                "severity": f.severity,
                "title": f.title,
                "target": f.target,
                "description": f.description
            }
            for f in findings
        ]
        
        with open(filepath, 'w') as f:
            json.dump(findings_data, f, indent=2)
        
        return str(filepath)
    
    def print_summary(self):
        """Print folder structure summary"""
        print("\n" + "="*80)
        print("SCAN FOLDER STRUCTURE")
        print("="*80)
        print(f"Root: {self.scan_folder}")
        print(f"  ├── logs/")
        print(f"  ├── tool_outputs/")
        print(f"  ├── targets/")
        
        # List subfolders
        if self.targets_dir.exists():
            subfolders = [d.name for d in self.targets_dir.iterdir() if d.is_dir()]
            for i, subfolder in enumerate(subfolders):
                prefix = "└──" if i == len(subfolders) - 1 else "├──"
                print(f"  │   {prefix} {subfolder}/")
        
        print(f"  ├── scan_info.json")
        print(f"  ├── discovered_targets.txt")
        print(f"  ├── findings.json")
        print(f"  └── report.txt")
        print("="*80 + "\n")