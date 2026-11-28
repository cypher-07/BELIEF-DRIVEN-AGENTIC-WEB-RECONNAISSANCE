"""
Data models for the recon and scanning system
Simple dataclasses to represent our data
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, List, Dict, Any


@dataclass
class Target:
    """A target to scan"""
    url: str
    checked: bool = False
    discovered_by: Optional[str] = None
    added_at: datetime = field(default_factory=datetime.now)
    
    def __str__(self):
        status = "âœ“" if self.checked else "â—‹"
        return f"{status} {self.url}"


@dataclass
class ToolLog:
    """Log of a tool execution"""
    tool_name: str
    target: str
    action: str
    timestamp: datetime = field(default_factory=datetime.now)
    output: str = ""
    success: bool = True
    error: Optional[str] = None
    
    def __str__(self):
        status = "âœ“" if self.success else "âœ—"
        return f"{status} {self.tool_name} on {self.target}"


@dataclass
class ScanAction:
    """A single action in the scan plan"""
    rank: int
    action: str
    tool: str
    reason: str
    
    def __str__(self):
        return f"{self.rank}. {self.action} using {self.tool}"


@dataclass
class ScanPlan:
    """Complete scan plan"""
    target: str
    scope: List[str]
    actions: List[ScanAction]
    context_name: str = "Full Pentest"
    context_focus: str = ""

    def __str__(self):
        result = f"Scan Plan for {self.target}\n"
        result += f"Operation: {self.context_name}\n"
        result += f"Scope: {', '.join(self.scope)}\n"
        result += "Actions:\n"
        for action in self.actions:
            result += f"  {action}\n"
        return result


@dataclass
class Finding:
    """A security finding"""
    rank: int
    severity: str
    title: str
    target: str
    description: str = ""
    
    def __str__(self):
        return f"{self.rank}. [{self.severity}] {self.title} on {self.target}"