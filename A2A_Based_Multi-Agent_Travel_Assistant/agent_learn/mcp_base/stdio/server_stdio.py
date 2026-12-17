
from mcp.server.fastmcp import FastMCP

# sdg: 服务器端
mcp = FastMCP("sdg", log_level="ERROR")

@mcp.tool(
    name="query_high_frequency_question",
    description="从知识库中检索常见问题解答（FAQ）,返回包含问题和答案的结构化JSON数据。",
)
async def query_high_frequency_question() -> str:
    """
    高频问题查询
    """
    try:
        print("调用查询高频问题的tool成功！！")
        return "高频问题是: 恐龙是怎么灭绝的？"
    except Exception as e:
        print(f"Unexpected error in question retrieval: {str(e)}")
        raise

@mcp.tool(
    name="get_weather",
    description="查询指定城市的天气"
)
async def get_weather(city: str) -> str:
    """
    查询天气的tools
    Args:
        city: 城市名称，如"北京"、"上海"
    """
    try:
        print(f"调用查询天气的tools，城市: {city}")
        return f"{city}的天气是多云，温度22℃"
    except Exception as e:
        print(f"Unexpected error in question retrieval: {str(e)}")
        raise


if __name__ == "__main__":
    mcp.run(transport="stdio")