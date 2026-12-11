"""
    动模块
"""

from pydantic import BaseModel,Field
from typing import List, Optional,Dict,Any


class Action(BaseModel):
    tool_name: str = Field(description="The name of a tool")
    # description: str
    args: Optional[Dict[str, Any]] = Field(description="Input args of a tool, containing names and values")

    def __str__(self):
        res = f"Action(tool_name={self.tool_name})"
        if self.args:
            for k,v in self.args.items():
                res += f", {k}={v}"
        res += ")"
        return res

