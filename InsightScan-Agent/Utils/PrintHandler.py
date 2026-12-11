"""
    打印处理模块
"""
import json
# abc：抽象基类，用于定义接口，不实现具体逻辑
from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, Optional

class VerboseHandler(ABC):
    """抽象基类，用于处理详细输出"""

    @abstractmethod
    def on_tool_start(self, tool_name: str, input_data: Any) -> None:
        """在工具开始执行时调用"""
        pass

    @abstractmethod
    def on_tool_end(self, tool_name: str, output_data: Any, metadata: Optional[Dict] = None) -> None:
        """在工具执行结束时调用"""
        pass

    @abstractmethod
    def on_tool_error(self, tool_name: str, error: Exception) -> None:
        """在工具执行出错时调用"""
        pass

class PrintHandler(VerboseHandler):
    """具体的详细输出处理器，将信息打印到控制台"""
    def __init__(self,verbose:bool=True,indent:int=2):
        self.verbose = verbose
        self.indent = indent

    def on_tool_start(self,tool_name:str,input_data:Any) -> None:
        if not self.verbose:
            return
        print(f"\n{'='*50}")
        print(f'工具开始执行：{tool_name}')
        print(f"时间：{datetime.now().isoformat()}")
        print("输入数据：")
        self._print_formatted(input_data)
        print(f"\n{'='*50}")

    def on_tool_end(self,tool_name:str,output_data:Any,metadata:Optional[Dict]=None) ->None:
        if not self.verbose:
            return
        print(f"\n{'=' * 50}")
        print(f'工具执行完成：{tool_name}')
        print(f"时间：{datetime.now().isoformat()}")
        print("输出数据：")
        self._print_formatted(output_data)
        if metadata:
            print("元数据：")
            self._print_formatted(metadata)
        print(f"\n{'=' * 50}")

    def on_tool_error(self,tool_name:str,error:Exception) -> None:
        if not self.verbose:
            return
        print(f"\n{'=' * 50}")
        print(f'工具执行出错：{tool_name}')
        print(f"时间：{datetime.now().isoformat()}")
        print(f"错误信息：{str(error)}")
        print(f"\n{'=' * 50}")

    def _print_formatted(self,data:Any) -> None:
        try:
            if isinstance(data,(dict,list)):
                formatted = json.dumps(data,indent=self.indent,ensure_ascii=False)
                print(formatted)
            else:
                print(str(data))
        except Exception as e:
            print(f"无法格式化输出：{e}")
            print(str(data))

class JsonFileHandler(VerboseHandler):
    """将详细输出保存到JSON文件"""
    def __init__(self,file_path):
        self.file_path = file_path
        self.logs = []

    def on_tool_start(self,tool_name:str,input_data:Any) -> None:
        log_entry = {
            "event":"tool_start",
            "tool_name":tool_name,
            "timestamp":datetime.now().isoformat(),
            "input_data":input_data
        }
        self.logs.append(log_entry)
        self._save_logs()

    def on_tool_end(self,tool_name:str,output_data:Any,metadata:Optional[Dict]=None) ->None:
        log_entry = {
            "event": "tool_end",
            "tool_name": tool_name,
            "timestamp": datetime.now().isoformat(),
            "output_data": output_data,
            "metadata": metadata or {}
        }
        self.logs.append(log_entry)
        self._save_logs()

    def on_tool_error(self,tool_name:str,error:Exception) -> None:
        log_entry = {
            "event": "tool_error",
            "tool_name": tool_name,
            "timestamp": datetime.now().isoformat(),
            "error": str(error)
        }
        self.logs.append(log_entry)
        self._save_logs()

    def _save_logs(self) -> None:
        """将日志保存到文件中"""
        with open(self.file_path,'w',encoding='utf-8') as f:
            json.dump(self.logs,f,indent=2,ensure_ascii=False)


class _Unserializable:
    """测试专用的不可 JSON 序列化对象，用于验证 handler 的序列化兜底能力"""

    def __repr__(self) -> str:
        return "<Unserializable object>"


def main() -> None:
    """验证 PrintHandler 与 JsonFileHandler 的各类行为。

    覆盖场景：
        1. 抽象基类约束（VerboseHandler 不应被直接实例化）
        2. PrintHandler 正常模式的三类事件输出
        3. PrintHandler 静默模式（verbose=False）不输出
        4. PrintHandler 非 dict/list 输入的格式化兜底
        5. JsonFileHandler 事件落盘与内容正确性校验
        6. JsonFileHandler 遇到不可序列化对象时的行为
    """
    import os
    import tempfile

    print("=" * 60)
    print("【1】抽象基类约束：VerboseHandler 不应能直接实例化")
    print("=" * 60)
    try:
        VerboseHandler()
        print("❌ 意外：抽象基类被实例化成功")
    except TypeError as e:
        print(f"✅ 符合预期，抛出 TypeError：{e}")

    print()
    print("=" * 60)
    print("【2】PrintHandler 正常模式：三类事件都应输出到控制台")
    print("=" * 60)
    handler = PrintHandler(verbose=True, indent=2)
    handler.on_tool_start("RagQA", {"query": "扫地机器人能扫哪些地面？"})
    handler.on_tool_end(
        "RagQA",
        {"answer": "可以清扫瓷砖、木地板、短毛地毯"},
        metadata={"elapsed": 1.23, "tokens": 128},
    )
    handler.on_tool_error("ReportGeneration", ValueError("未查询到用户数据"))

    print()
    print("=" * 60)
    print("【3】PrintHandler 静默模式：verbose=False 时不应有任何输出")
    print("=" * 60)
    quiet = PrintHandler(verbose=False)
    print("--- 以下应无输出 ---")
    quiet.on_tool_start("RagQA", {"query": "x"})
    quiet.on_tool_end("RagQA", "y")
    quiet.on_tool_error("RagQA", RuntimeError("z"))
    print("--- 以上应无输出 ---")

    print()
    print("=" * 60)
    print("【4】PrintHandler 非 dict/list 输入：走 str() 兜底")
    print("=" * 60)
    handler.on_tool_end("RagQA", "纯字符串输出")
    handler.on_tool_end("RagQA", _Unserializable())

    print()
    print("=" * 60)
    print("【5】JsonFileHandler：事件落盘与内容校验")
    print("=" * 60)
    tmp_dir = tempfile.mkdtemp(prefix="printhandler_")
    log_path = os.path.join(tmp_dir, "tool_log.json")
    file_handler = JsonFileHandler(log_path)
    file_handler.on_tool_start("RagQA", {"query": "耗电吗"})
    file_handler.on_tool_end(
        "RagQA", {"answer": "一次清扫约耗电 0.1-0.3 度"}, metadata={"ok": True}
    )
    file_handler.on_tool_error("ReportGeneration", ValueError("空数据"))

    with open(log_path, "r", encoding="utf-8") as f:
        logs = json.load(f)
    print(f"落盘路径：{log_path}")
    print(f"事件条数：{len(logs)}（期望 3）")
    for idx, entry in enumerate(logs, start=1):
        print(f"  {idx}. event={entry['event']:<12} tool={entry['tool_name']}")

    assert len(logs) == 3, f"事件条数不符，实际 {len(logs)}"
    assert [e["event"] for e in logs] == ["tool_start", "tool_end", "tool_error"], \
        "事件顺序或类型不符"
    assert logs[1]["metadata"] == {"ok": True}, "metadata 未正确落盘"
    assert "error" in logs[2], "error 字段缺失"
    print("✅ 落盘内容校验通过")

    print()
    print("=" * 60)
    print("【6】JsonFileHandler 遇到不可序列化对象时的行为")
    print("=" * 60)
    bad_path = os.path.join(tmp_dir, "bad_log.json")
    bad_handler = JsonFileHandler(bad_path)
    try:
        bad_handler.on_tool_start("RagQA", _Unserializable())
        print("✅ 未抛异常（说明已有序列化兜底）")
    except TypeError as e:
        print(f"⚠️  抛出 TypeError（当前实现无序列化兜底）：{e}")

    print()
    print("全部验证完成")


if __name__ == "__main__":
    main()