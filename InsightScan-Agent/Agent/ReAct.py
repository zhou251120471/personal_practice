"""
    推理模块（推理-行动-观察）
        初始化 → 接收任务 → 逐步推理 → 动作生成 → 工具执行 → 观察反馈 → 循环处理 → 结果输出
"""
import os
import re
from typing import List, Optional, Tuple

from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
from langchain_core.language_models.chat_models import BaseChatModel
from langchain.output_parsers import PydanticOutputParser, OutputFixingParser, JsonOutputToolsParser
from langchain.schema.output_parser import StrOutputParser
from langchain.tools.base import BaseTool
from langchain_core.exceptions import OutputParserException
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import render_text_description
from pydantic import ValidationError
from langchain_core.prompts import HumanMessagePromptTemplate

from .Action import Action


# 工具执行失败时，观察结果统一使用的错误前缀，供 execute() 判定是否需要重试
ERROR_PREFIX = "Error:"
# 模型在"问题与所有工具无关"时使用的伪工具名，用于合规输出纯文本答案
FINAL_ANSWER_TOOL = "FinalAnswer"
# ReAct 最大循环轮数，防止工具持续失败导致死循环
MAX_REACT_STEPS = 3


class ReActAgent:
    @staticmethod
    def extract_json_from_action_rst(text: str) -> str | None:
        """
            从RST格式文本中提取JSON代码块内容
            该函数使用正则表达式匹配文本中的json代码块，并返回最后一个匹配到的JSON字符串。
            参数:
                text (str): 包含RST格式的输入文本，可能包含代码块
            返回值:
                str | None: 如果找到JSON代码块则返回其中的内容（不包括json和标记），
                           如果没有找到则返回None
        """
        # 使用正则表达式匹配json代码块
        pattern = re.compile(r'```json(.*?)```', flags=re.DOTALL)
        matches = pattern.findall(text)
        if matches:
            json_str = matches[-1]
            return json_str
        else:
            return None

    @staticmethod
    def format_observations(response: str, action: Action, observation: str) -> str:
        """
           格式化观察结果，去除响应中的JSON代码块，并将动作和观察结果追加到响应末尾
           参数:
               response (str): 原始响应字符串，可能包含JSON代码块
               action (Action): 执行的动作对象
               observation (str): 动作执行后的观察结果
           返回值:
               str: 格式化后的字符串，包含清理后的响应内容、动作信息和观察结果
        """
        rst = re.sub(r"```json(.*?)```", "", response, flags=re.DOTALL)
        rst += "\n" + str(action) + "\n返回结果为：\n" + observation
        return rst

    def __init__(self, llm: BaseChatModel, tools: List[BaseTool], main_prompt_file_path: str):
        """
            初始化智能体构造器
            参数:
                llm (BaseChatModel): 基础聊天模型实例
                tools (List[BaseTool]): 可用工具列表
                main_prompt_file_path (str): 主提示词文件路径
        """
        self.llm = llm
        self.tools = tools

        # output_parser：将模型输出解析为Action对象
        self.output_parser = PydanticOutputParser(pydantic_object=Action)
        try:
            # robust_parser：尝试修复模型输出，确保解析为Action对象
            self.robust_parser = OutputFixingParser.from_llm(
                parser=self.output_parser,
                llm=llm
            )
        except Exception as e:
            print(f"不能修复的输出. 错误: {e}")
            print("请尝试提升提示词质量或者使用一个更加合适的大模型")
        self.main_prompt_file_path = main_prompt_file_path

        self.__init_prompts()
        self.__init_chains()

    def __init_prompts(self):
        """
            初始化提示模板
            该方法从指定文件路径读取主提示内容，并构建聊天提示模板。
            模板包含聊天历史占位符和人类消息模板，同时将工具信息、工具名称列表
            和输出格式指令作为部分参数绑定到模板中。
        """
        # 读取主提示词文件内容
        _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with open(os.path.join(_PROJECT_ROOT, self.main_prompt_file_path), 'r', encoding='utf-8') as file:
            self.prompt = ChatPromptTemplate.from_messages([
                MessagesPlaceholder(variable_name="chat_history"),
                HumanMessagePromptTemplate.from_template(file.read()), ]
            ).partial(
                tools=render_text_description(self.tools),
                tool_names=",".join([tool.name for tool in self.tools]),
                format_instructions=self.output_parser.get_format_instructions()
            )

    def __init_chains(self):
        """
            初始化主链对象
            该方法创建一个由提示词、语言模型和字符串输出解析器组成的处理链，
            用于处理输入并生成相应的文本输出。
        """
        self.main_chains = (self.prompt | self.llm | StrOutputParser())

    def confirm_tool(self, tool_name: str) -> Optional[BaseTool]:
        """
        根据工具名称查找并返回对应的工具对象
        参数:
            tool_name (str): 要查找的工具名称
        返回值:
            Optional[BaseTool]: 如果找到匹配的工具则返回该工具对象，否则返回None
        """
        for tool in self.tools:
            if tool.name == tool_name:
                return tool
        return None

    def step_by_step(self, task, short_term_memory=None, chat_history=None, verbose=False) -> Tuple[Action, str]:
        """
        执行逐步任务处理，将任务分解为多个步骤并生成相应的动作和响应
        参数:
            task (str): 需要处理的任务描述
            short_term_memory (list, optional): 短期记忆列表，包含之前的执行步骤
            chat_history (object, optional): 聊天历史对象，包含对话记录
            verbose (bool): 是否启用详细输出模式
        返回值:
            Tuple[Action, str]: 返回一个元组，包含解析后的动作对象和完整的响应字符串
        """
        inputs = {
            "input": task,
            "agent_scratchpad": '\n'.join(short_term_memory),
            "chat_history": chat_history.messages if chat_history else chat_history,
        }
        response = ""
        for s in self.main_chains.stream(inputs):
            response += s
        print("step_by_step response:", response)
        action_rst_json = self.extract_json_from_action_rst(response)
        print("step_by_step action_rst_json:", action_rst_json)
        # extract_json_from_action_rst 只会返回 str 或 None，不会返回 dict，
        # 所以这里优先用已提取出的纯 JSON 串，提取失败才退回整段 response
        parse_input = action_rst_json if action_rst_json else response
        # 模型偶发返回空串或非法 JSON（如 qwen 在长上下文下被截断），
        # 解析失败时必须兜底成 FinalAnswer，否则一次异常会中断整个评测/服务流程
        if not parse_input or not str(parse_input).strip():
            print("step_by_step 警告：模型返回空响应，使用 FinalAnswer 兜底")
            return Action(tool_name=FINAL_ANSWER_TOOL, args={"answer": "我不知道"}), response
        try:
            action = self.robust_parser.parse(parse_input)
        except (OutputParserException, ValidationError) as e:
            print(f"step_by_step 警告：动作解析失败（{type(e).__name__}），使用 FinalAnswer 兜底")
            return Action(tool_name=FINAL_ANSWER_TOOL, args={"answer": "我不知道"}), response
        print(f'action:{action}')
        return action, response

    def exec_actions(self, action: Action) -> str:
        """
        执行指定的动作并返回观察结果

        约定：所有"工具执行失败"的观察结果统一以 ERROR_PREFIX 开头，
        便于上层 execute() 用 _is_tool_error 判断是否需要重试。

        参数:
            action (Action): 要执行的动作对象，包含工具名称和参数
        返回值:
            str: 动作执行后的观察结果或错误信息
        """
        # FinalAnswer 不是真实工具，是让模型在"问题与所有工具无关"时
        # 合规输出纯文本答案的出口，直接取出 answer 字段即可
        if action.tool_name == FINAL_ANSWER_TOOL:
            payload = action.args or {}
            return str(payload.get("answer", "")).strip()

        tool = self.confirm_tool(action.tool_name)
        if not tool:
            observation = (
                f"{ERROR_PREFIX}没找到待执行的工具或者指令 '{action.tool_name}'."
                f"请从提供的工具或者指令列表中选择 {','.join(t.name for t in self.tools)}"
                f"，若问题与所有工具无关请使用 {FINAL_ANSWER_TOOL}。"
            )
        else:
            try:
                print(f'tool 执行：{action.args}')
                observation = tool.run(action.args)
                print(f'tool执行结果：{observation}')
            except ValidationError as e:
                observation = (
                    f"{ERROR_PREFIX}执行动作时参数有非法错误：{str(e)}, args:{action.args}"
                )
                print(f'action in exec_actions:{action.args}')
            except Exception as e:
                observation = (
                    f"{ERROR_PREFIX}执行工具异常：{str(e)}, {type(e).__name__}, args:{action.args}"
                )
        # 工具返回空值时也要标记成错误，否则空串会被当成合法答案送出
        if observation is None or str(observation).strip() == "":
            observation = (
                f"{ERROR_PREFIX}工具 '{action.tool_name}' 返回了空结果，请更换工具或调整参数。"
            )
        return str(observation)

    @staticmethod
    def _is_tool_error(observation: str) -> bool:
        """
        判断一次工具执行的观察结果是否为错误。
        用于 execute() 决定是否带着错误信息进入下一轮推理。

        参数:
            observation (str): exec_actions 返回的观察结果
        返回值:
            bool: True 表示执行失败，需要重试
        """
        if observation is None:
            return True
        text = str(observation).strip()
        return text == "" or text.startswith(ERROR_PREFIX)

    def execute(self, task: str, uuid: int, chat_history: ChatMessageHistory, verbose=False) -> str:
        """
        执行任务的主要方法（真正的 ReAct 循环：推理 → 行动 → 观察 → 再推理）

        与旧实现的区别：旧版只跑一轮 step_by_step + 一次 exec_actions，
        一旦模型选错工具（如编造 calculate / search_tool），错误字符串会直接
        作为最终答案返回。现在失败时会把错误观察写回短期记忆并重新决策，
        最多重试 MAX_REACT_STEPS 轮。

        参数:
            task (str): 需要执行的任务描述
            uuid (int): 任务的唯一标识符
            chat_history (ChatMessageHistory): 聊天历史记录对象
            verbose (bool): 是否启用详细输出模式，默认为False
        返回值:
            str: 执行任务后得到的答案
        """
        short_term_memory = []
        answer = ""

        for step in range(MAX_REACT_STEPS):
            # 每轮都把之前的「动作+观察」作为上下文喂给模型重新决策
            action, response = self.step_by_step(task=task,
                                                 short_term_memory=short_term_memory,
                                                 chat_history=chat_history,
                                                 verbose=verbose)
            answer = self.exec_actions(action)
            print(f'第 {step + 1} 轮 answer:{answer}')

            # 执行成功（非错误前缀、非空）就不再继续循环
            if not self._is_tool_error(answer):
                break

            # 失败则把这轮的推理原文 + 动作 + 错误观察写入短期记忆
            short_term_memory.append(self.format_observations(response, action, answer))

        chat_history.add_user_message(task)
        chat_history.add_ai_message(answer)
        return answer