"""
    RAG问答工具
"""

from langchain.chains import RetrievalQA
from Models.Factory import llm
from Tools.VecStore import VecStore

vec = VecStore()
db = vec.load_chroma()


def retrieve_chunks(query, k=5):
    """纯检索函数：仅执行向量召回，返回 Top-k 原始 Document 列表。
    用于 RAG 评测时单独评估检索质量，避免 LLM 生成干扰。

    参数:
        query (str): 用户查询
        k (int): 召回条数，默认 5

    返回值:
        list[Document]: LangChain Document 对象列表，每个对象含
            - page_content (str): chunk 文本
            - metadata (dict): 原始文件名、起始位置等元信息
    """
    retriever = db.as_retriever(search_kwargs={"k": k})
    return retriever.invoke(query)


def rag_qa(query):
    """完整 RAG 问答：先检索再由 LLM 生成答案（不返回检索到的文档）。

    参数:
        query (str): 用户查询

    返回值:
        str: LLM 生成的答案文本
    """
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=db.as_retriever()
    )
    response = qa.run(query)
    return response



if __name__ == '__main__':
    print(rag_qa("为什么有些机器人会'迷路'？"))