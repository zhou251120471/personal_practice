"""
    从其他系统获取数据
"""
import os

from Tools.ExtractInfo import extract_info
from Utils.FileReader import FileReader
import pandas as pd
from datetime import datetime




def fetch_data_from_external_systems(uuid=1001, info_dict={}):
    """根据传入的信息，从第三方系统中获取返回值

    Args:
        uuid (int): 用户ID，示例：{"uuid":"1001"}
        info_dict(json):从query中提取的时间，如：{"时间":"2025-01"}

    Returns:
        result: 查询到的信息，list格式，示例：result = [1001,"65㎡公寓 | 单身 | 木地板","覆盖率:85%\n日均清扫:45㎡\n漏扫区域:沙发底部（高度不足）","主刷寿命:剩余60天\nHEPA滤网:剩余40%","优于65%同面积用户（清洁频率更高）","2025-06"]
            查不到任何记录时统一返回 None，避免空 DataFrame 被当作有效数据继续向下传递
    """
    result = None
    try:
        reader = FileReader()
        _PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        data = reader.read_csvs(os.path.join(_PROJECT_ROOT, "data/query_from_others/query_data.csv"))
        if "时间" in info_dict.keys():
            time = info_dict['时间']
            result = data[(data['用户ID'] == uuid) & (data['时间'] == time)]
        else:
            result = data[data['用户ID'] == uuid]
        # 空 DataFrame 在布尔判断上不会为 None，必须显式判空并归一成 None
        if result is None or result.empty:
            print(f'第三方系统未查询到用户 {uuid} 的记录，提取参数为：{info_dict}')
            return None
    except Exception as e:
        print(f'从第三方系统获取信息出错:{e}')
        return None
    return result

if __name__ == '__main__':
    # print(fetch_data_from_external_systems())
    a = extract_info("根据我的扫地机器人的使用情况，生成一份使用报告,要2025年6月份的")
    b = fetch_data_from_external_systems(info_dict=a)
    print(b)