from langchain_ollama import ChatOllama, OllamaEmbeddings

import os
import sys
from Utils.FileReader import ConfigHandler

# sys.path.append(sys.path.append(os.path.dirname(os.getcwd())))

# 初始化配置处理器实例
config_reader = ConfigHandler()
# 读取模型配置文件，解析YAML格式的配置内容
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_conf = config_reader.read_yaml(os.path.join(BASE_DIR, "Configs", "config.yml"))


class ChatModelFactory:
    """
        聊天模型工厂类，用于创建和管理聊天模型实例
    """

    def __init__(self) -> None:
        """
        初始化聊天模型工厂
        """
        self.base_url = model_conf['server_url']

    def get_model(self):
        """
        获取聊天模型实例
        Returns:
            ChatOllama: 配置好的聊天模型实例

        说明：
            qwen3.5 等推理模型默认会先把大量 token 花在思考链上。在默认 4096 上下文窗口下，
            容易"思考到截断"（response_metadata.done_reason == 'length'）而导致正文为空，
            表现为工具返回空字符串。因此这里显式关闭 reasoning 并把上下文窗口放大到 8192。
        """
        llm = ChatOllama(
            model=model_conf['model_name'],
            base_url=self.base_url,
            temperature=0.7,
            reasoning=False,
            num_ctx=8192,
        )
        return llm

class EmbeddingModelFactory:
    """
    嵌入模型工厂类，用于创建和管理嵌入模型实例
    """
    def __init__(self) -> None:
        """
        初始化嵌入模型工厂
        """
        self.base_url = model_conf['server_url']

    def get_model(self):
        """
        获取嵌入模型实例
        Returns:
            OllamaEmbeddings: 配置好的嵌入模型实例
        """
        embeddings = OllamaEmbeddings(model=model_conf['embedding_name'], base_url=self.base_url)
        return embeddings


llm = ChatModelFactory().get_model()
embed_model = EmbeddingModelFactory().get_model()