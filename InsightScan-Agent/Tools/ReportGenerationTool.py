"""
    生成报告工具
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.prompts import PromptTemplate
import os
import sys

from Models.Factory import llm
from Tools.ExtractInfo import extract_info
from Tools.FetchFromOtherSys import fetch_data_from_external_systems
from Utils.FileReader import ConfigHandler

config_reader = ConfigHandler()
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_conf = config_reader.read_yaml(os.path.join(_PROJECT_ROOT, "Configs/config.yml"))

# 工具执行失败时的错误前缀，需与 Agent.ReAct.ERROR_PREFIX 保持一致，
# 这样 ReAct 循环才能识别失败并触发重试
TOOL_ERROR_PREFIX = "Error:"


def generator(query, uuid=1001, verbose=False):
    """生成用户使用报告。

    失败时必须返回带 TOOL_ERROR_PREFIX 的明确错误串，而不是空字符串或 None：
    - 返回空串会被 ReAct 当作合法答案直接输出，评测指标被拉低
    - 返回 None 会让上游调用方 .strip() 抛异常

    参数:
        query (str): 用户查询
        uuid (int): 用户 ID，用于从第三方系统取数
        verbose (bool): 是否输出详细日志

    返回值:
        str: 生成好的报告文本，或带错误前缀的失败说明
    """
    try:
        reporter_prompt_path = os.path.join(_PROJECT_ROOT, model_conf['reporter_prompt_path'])
        prompt = []
        with open(reporter_prompt_path, 'r', encoding='utf-8') as f:
            for line in f:
                prompt.append(line)

        report_para = extract_info(query)
        if not isinstance(report_para, dict):
            return f"{TOOL_ERROR_PREFIX}信息提取结果格式不对，返回信息为：{report_para}"

        information = fetch_data_from_external_systems(uuid, report_para)
        if information is None:
            return (
                f"{TOOL_ERROR_PREFIX}未从第三方系统查询到用户 {uuid} 的使用数据，"
                f"无法生成报告。该问题可能是普通知识问答，请改用 RagQA 工具。"
            )

        template = PromptTemplate(
            template="".join(prompt),
            input_variables=["INFORMATION"]
        )
        formatted_prompt = template.format(INFORMATION=information)
        final_template = PromptTemplate.from_template(formatted_prompt)
        chain = {"query": RunnablePassthrough()} | final_template | llm | StrOutputParser()
        answer = chain.invoke(query)
        if answer is None or str(answer).strip() == "":
            return f"{TOOL_ERROR_PREFIX}报告生成结果为空，请调整参数后重试。"
        return answer
    except Exception as e:
        print(e)
        return f"{TOOL_ERROR_PREFIX}报告生成失败：{type(e).__name__}: {str(e)}"

if __name__ == '__main__':
    b = generator("根据我的扫地机器人的使用情况，生成一份使用报告,要2025年6月份的")
    print(b)