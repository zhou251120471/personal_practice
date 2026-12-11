"""
    评估
"""
import json
import time
import numpy as np
import re

from nltk.corpus import stopwords
# rouge_score：计算rouge-1, rouge-2, rouge-L，他们都是用于评估文本摘要的指标
from rouge_score import rouge_scorer

from transformers import AutoModel, AutoTokenizer

import torch
# bert_score：计算bert_score，用于评估文本相似度
from bert_score import BERTScorer
# get_model, lang2model, model2layers：用于获取bert模型的层信息
# model2layers：根据模型名称获取模型的层数
# lang2model：根据语言获取模型名称
# get_model：根据模型名称获取模型实例
from bert_score.utils import get_model, lang2model, model2layers

from transformers import pipeline

import pandas as pd
import jieba
import sys, os

_PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))

from Agent.ReAct import ReActAgent
from Models.Factory import ChatModelFactory
from Tools import *
from Tools.RagQATool import rag_qa, retrieve_chunks
from langchain_community.chat_message_histories.in_memory import ChatMessageHistory
from tqdm import tqdm
import random

# ast：用于将字符串转换为Python表达式
import ast

from Tools.ToolsManager import rag_qa_tool, report_generation_tool

device = "cuda" if torch.cuda.is_available() else "cpu"
# stopwords = []
# 合并nltk和自定义停用词
stopwords = set(stopwords.words('chinese')) | set(stopwords.words('english'))

with open('stopwords.txt', 'r', encoding='utf-8') as f:
    extra = {line.strip() for line in f if line.strip()}

stopwords |= extra

eval_data = pd.read_csv(os.path.join(_PROJECT_ROOT, 'Eval/eval_data.csv'))
"""
    获取agent
"""
# 初始化智能代理
llm = ChatModelFactory().get_model()
# 初始化智能代理
tools=[
    rag_qa_tool,
    report_generation_tool,
]
# 初始化智能代理
agent = ReActAgent(
    llm=llm,
    tools=tools,
    main_prompt_file_path="prompts/main.txt"
)

# 启动智能代理执行查询任务
def launch_agent(query, agent, uuid=1001):
    """
    启动智能代理执行查询任务
    参数:
        query (str): 用户查询字符串
        agent: 智能代理实例
        uuid (int, optional): 用户唯一标识符，默认为1001
    返回值:
        str: 代理执行后的回复内容
    """
    chat_history = ChatMessageHistory()
    reply = agent.execute(query, uuid, chat_history=chat_history, verbose=True)
    return reply

def _is_chunk_relevant(chunk_text, true_doc_text, ngram=4, threshold=0.5):
    """判断一个检索到的 chunk 是否命中了某段真实参考文本。

    判定策略（由强到弱）：
        1. 参考文本被 chunk 完整包含 → 直接命中（最强信号）
        2. 参考文本的 n-gram 片段被 chunk 覆盖的比例 >= threshold → 命中
    刻意**不做** chunk 被参考文本包含（c in t）的判断：那种写法会让
    "很小" 这类极短 chunk 误判命中 "很小，一次清扫约耗电 0.1-0.3 度。"，
    导致 Precision 虚高。

    参数:
        chunk_text (str): 检索到的 chunk 原文
        true_doc_text (str): CSV 里的参考文档片段
        ngram (int): 字符级 n-gram 长度，中文按字切分
        threshold (float): n-gram 覆盖率阈值

    返回值:
        bool: 是否命中
    """
    # 去空白后再比较：向量库切分时可能插入换行/空格，影响子串匹配
    c = re.sub(r'\s+', '', chunk_text.lower())
    t = re.sub(r'\s+', '', true_doc_text.lower())
    if not c or not t:
        return False

    # 强信号：参考文本完整出现在 chunk 中
    if t in c:
        return True

    # 参考文本过短（不足一个 n-gram）时，只能依赖上面的完整包含判断
    if len(t) < ngram:
        return False

    # 弱信号：统计参考文本的字符级 n-gram 有多少比例出现在 chunk 中
    grams = {t[i:i + ngram] for i in range(len(t) - ngram + 1)}
    hit = sum(1 for g in grams if g in c)
    return (hit / len(grams)) >= threshold


def evaluate_retrieval(true_docs, retrieved_chunks, k=5):
    """计算检索评估指标（手工实现 Top-k Precision / Recall / MRR，不依赖 sklearn）。

    指标定义:
        Precision@k = Top-k 中至少命中一个 true_doc 的相关 chunk 数 / k
        Recall@k    = 被 Top-k 中至少一个 chunk 覆盖的 true_doc 数 / 总 true_doc 数
        MRR         = 对每个 true_doc，Top-k 中第一个命中它的 rank 的倒数平均值

    参数:
        true_docs (list[str]): CSV 中人工标注的参考文档片段文本列表
        retrieved_chunks (list[Document]): 向量库召回的 LangChain Document 列表
        k (int): Top-k 范围，默认 5

    返回值:
        dict: 包含 Precision@k / Recall@k / MRR 指标的字典
    """
    top_chunks = retrieved_chunks[:k]
    relevant_chunk_count = 0              # Top-k 中相关 chunk 的数量（至少命中一个 true_doc）
    covered_true_doc_indices = set()      # 被至少一个 Top-k chunk 覆盖的 true_doc 索引
    mrr_sum = 0.0                         # 累计每个 true_doc 的 first_hit_rank 倒数

    for rank, doc in enumerate(top_chunks, start=1):
        content = doc.page_content if hasattr(doc, 'page_content') else str(doc)
        chunk_is_relevant = False
        for t_idx, tdoc in enumerate(true_docs):
            if _is_chunk_relevant(content, tdoc):
                chunk_is_relevant = True
                # 用集合保证同一个 true_doc 即使被多个 chunk 命中，也只覆盖一次
                if t_idx not in covered_true_doc_indices:
                    covered_true_doc_indices.add(t_idx)
                    mrr_sum += 1.0 / rank   # 该 true_doc 的第一次命中 rank 贡献
        if chunk_is_relevant:
            relevant_chunk_count += 1

    precision_at_k = relevant_chunk_count / k if k else 0.0
    recall_at_k = len(covered_true_doc_indices) / max(1, len(true_docs))
    mrr = mrr_sum / max(1, len(true_docs))   # 每个 true_doc 贡献其第一次命中的倒数，取平均

    return {
        "Precision@5": precision_at_k,
        "Recall@5": recall_at_k,
        "MRR": mrr,
    }

def load_bert_scorer():
    """
    加载并初始化中文BERT评分器
    返回值:
        BERTScorer: 配置好的BERT评分器实例
    """
    # 加载自定义模型和分词器
    model_path = 'bert-base-chinese'
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    # 手动加载模型配置
    num_layers = model2layers.get(os.path.basename(model_path), 12)
    model_type = lang2model.get('zh', 'bert-base-chinese')
    model = AutoModel.from_pretrained(model_path)

    return BERTScorer(
        model_type=model_type,
        num_layers=num_layers,
        lang='zh',
        use_fast_tokenizer=True,
        rescale_with_baseline=False,
        device=model.device)

def evaluate_generation(prediction, reference, bert_scorer):
    """计算文本生成质量评估指标。
    每条样本只调用 BERTScorer.score 一次（scorer 在外层初始化后复用），
    避免每条样本重新加载 bert-base-chinese 模型导致极慢和显存膨胀。

    参数:
        prediction (str): 生成的答案文本（已做 preprocess_text 预处理）
        reference (str):  参考答案文本（理想输出，已做预处理）
        bert_scorer (BERTScorer): 外层预先加载好的 BERT 评分器实例

    返回值:
        dict: 包含 ROUGE-1 / ROUGE-L / BERTScore / Faithfulness 指标的字典
    """
    # ROUGE：基于 n-gram / LCS 的词面相似度
    scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=False)
    rouge = scorer.score(reference, prediction)

    # BERTScore：基于 BERT 嵌入的语义相似度（复用外层已加载好的模型）
    _, _, bert_f1 = bert_scorer.score([prediction], [reference])

    # 忠实度（简易版）：答案中的关键实体有多少也出现在参考答案中
    # 注意：这里用 reference_answer 而非 retrieved_docs，因为 Faithfulness 严格来说
    # 应该对比"答案 vs 检索上下文"，但简易版退化为"答案 vs 理想答案"的实体覆盖率
    random.seed(42)
    key_entities = {w for w in jieba.lcut(reference) if w not in stopwords}
    pred_entities = {w for w in jieba.lcut(prediction) if w not in stopwords}
    faithful = sum(1 for e in key_entities if e in pred_entities) / max(1, len(key_entities))

    return {
        'ROUGE-1': rouge['rouge1'].fmeasure,
        'ROUGE-L': rouge['rougeL'].fmeasure,
        'BERTScore': bert_f1.mean().item(),
        'Faithfulness': faithful,
    }

def preprocess_text(text):
    """
    统一的文本预处理函数
    参数:
        text (str): 待处理的原始文本
    返回值:
        str: 预处理后的文本
    """
    # 转换为小写
    text = text.lower()
    # sub：移除换行符
    text = re.sub(r'\n', '', text)
    # 移除标点符号
    # sub：移除标点符号，sub(r'[- *]+', '，', text)：替换所有标点符号为“，”
    text = re.sub(r'[- *]+', '，', text)
    text = re.sub(r'[，]{2,}', '，', text)  # 将连续逗号合并为单个
    # 移除多余空格
    text = re.sub(r'\s+', ' ', text)
    return text


"""
    # 4. 主评测流程
"""
def main_eval():
    """InsightScan 端到端评测主函数。
    流程：加载 CSV → 预加载 BERTScorer → 逐条跑 Agent + 纯检索 → 算指标 → 汇总输出。

    设计要点：
    - MAX_SAMPLES: None 表示跑全量，设整数则只跑前 N 条（用于快速联调）
    - 端到端延迟（latency）只统计 Agent 调用时间，不含独立的纯检索调用
    - BERTScorer 只初始化一次，避免每条样本重新加载 bert-base-chinese
    """
    # ========== 可调参数 ==========
    MAX_SAMPLES = None   # None = 全量评测；设 int = 快速联调模式
    TOP_K = 5            # 检索评估 Top-k 范围
    # =============================

    results = []       # 存储每条样本的评测指标
    latencies = []     # 存储每条样本的 Agent 端到端耗时

    # 复制一份局部数据再解析，避免原地污染全局 eval_data（重复调用 main_eval 时会二次 literal_eval 报错）
    eval_data_local = eval_data.copy()
    eval_data_local['reference_docs'] = eval_data_local['reference_docs'].apply(
        ast.literal_eval
    )

    # 根据 MAX_SAMPLES 决定实际评测的数据范围
    eval_subset = eval_data_local if MAX_SAMPLES is None else eval_data_local.head(MAX_SAMPLES)

    # ★ 预先加载一次 BERTScorer，后续每条样本复用（避免每条样本重复加载 bert-base-chinese 导致极慢）
    print("⏳ 预加载 BERTScorer (bert-base-chinese) ...")
    bert_scorer = load_bert_scorer()
    print("✅ BERTScorer 加载完成")

    # 遍历评测数据
    for i in tqdm(range(len(eval_subset)), desc="评测进度"):
        item = eval_subset.iloc[i]
        query = item['query']                                       # 用户问题
        true_docs = item['reference_docs']                         # 真实应检索到的参考文档片段（list[str]）
        reference_answer = str(item['reference_answer'])            # 参考答案（理想输出）

        # ------ ① 只在这里包 Agent 端到端计时（Bug 5 修复） ------
        start_time = time.time()
        # 兜底成空串：Agent 内部工具异常时可能返回 None，直接 .strip() 会抛 AttributeError
        response = launch_agent(query, agent, 1001) or ""
        latency = time.time() - start_time
        latencies.append(latency)

        # ------ ② 清理 Agent 输出中的 <think> 思维链标记 ------
        if '<think>' in response and '</think>' in response:
            answer = re.sub(r"<think>.*?</think>", "", response, flags=re.DOTALL)
        elif '<think>' in response and '</think>\n\n答：' in response:
            answer = re.sub(r"<think>.*?</think>\n\n答：", "", response, flags=re.DOTALL)
        else:
            answer = response.strip()

        # ------ ③ 独立执行一次纯检索（不在 latency 计时范围内） ------
        retrieved_chunks = retrieve_chunks(query, k=TOP_K)

        # ------ ④ 计算检索指标 ------
        retrieval_metrics = evaluate_retrieval(true_docs, retrieved_chunks, k=TOP_K)

        # ------ ⑤ 计算生成指标（Bug 3 修复：用 reference_answer 而非 reference_docs 拼接） ------
        reference_processed = preprocess_text(reference_answer)
        prediction_processed = preprocess_text(answer)
        generation_metrics = evaluate_generation(prediction_processed, reference_processed, bert_scorer)

        # ------ ⑥ 汇总到结果列表（Bug 2 修复：只 append 一次） ------
        results.append({**retrieval_metrics, **generation_metrics})

    # ---------- 汇总所有样本的平均指标 ----------
    aggregates = {
        "Retrieval": {
            # Precision@k: Top-k 结果中相关文档的比例
            # Recall@k:    真实相关文档中被检索到的比例
            # MRR:         第一个相关文档出现位置的倒数，衡量排序质量
            "Precision@5": np.mean([r['Precision@5'] for r in results]),
            "Recall@5": np.mean([r['Recall@5'] for r in results]),
            "MRR": np.mean([r['MRR'] for r in results])},
        "Generation": {
            # ROUGE-1/2: n-gram 重叠度，衡量词面相似度
            # ROUGE-L:   最长公共子序列，衡量整体句面相似度
            # BERTScore: 语义相似度（基于 BERT 嵌入）
            # Faithfulness: 答案是否忠实于检索到的上下文（有无幻觉）
            "ROUGE-1": np.mean([r['ROUGE-1'] for r in results]),
            "ROUGE-L": np.mean([r['ROUGE-L'] for r in results]),
            "BERTScore": np.mean([r['BERTScore'] for r in results]),
            "Faithfulness": np.mean([r['Faithfulness'] for r in results])},
        "Performance": {
            "Avg_Latency": np.mean(latencies),     # 平均端到端延迟（秒）
            "QPS": 1 / np.mean(latencies)          # 每秒可处理的查询数（Queries Per Second）
        }
    }

    # 打印格式化的汇总结果
    print('=' * 50 + '\n综合评测结果：\n' + '=' * 50)
    print('aggregates:',aggregates)
    print(json.dumps(aggregates, indent=2))

if __name__ == '__main__':
    main_eval()