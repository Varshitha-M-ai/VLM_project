# MCP Server: loads all tools and exposes via MCP protocol
from backend.mcp import image_cleaning_tool, organ_classifier_tool, report_tool, knowledge_tool

tools = {
    image_cleaning_tool.name: image_cleaning_tool.run_image_cleaning,
    organ_classifier_tool.name: organ_classifier_tool.run_organ_classifier,
    report_tool.name: report_tool.run_report,
    knowledge_tool.name: knowledge_tool.run_rag,
}

def route_tool(tool_name, *args, **kwargs):
    if tool_name in tools:
        return tools[tool_name](*args, **kwargs)
    else:
        raise ValueError(f"Unknown tool: {tool_name}")

# Example MCP server interface (synchronous)
class MCPServer:
    def __init__(self):
        self.tools = tools
    def call(self, tool_name, *args, **kwargs):
        return route_tool(tool_name, *args, **kwargs)
