
from python_a2a import TaskState  # 只需相关导入
# 检查任务状态
if TaskState.COMPLETED == "completed":
    print("任务完成")
state = TaskState.SUBMITTED

# SUBMITTED = "submitted"           # 提交
# WAITING = "waiting"               # 等待
# INPUT_REQUIRED = "input-required" # 输入需要用户交互
# COMPLETED = "completed"           # 完成
# CANCELED = "canceled"             # 取消
# FAILED = "failed"                 # 失败
# UNKNOWN = "unknown"               # 未知状态
print("转换后的状态值：", state.value)
print(state)