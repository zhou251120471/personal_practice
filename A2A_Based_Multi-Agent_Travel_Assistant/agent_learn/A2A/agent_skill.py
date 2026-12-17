
from python_a2a import  AgentSkill
# 定义一个代理技能
ticket_skill = AgentSkill(
    name="book_ticket",
    description="预订火车票的技能",
    examples=["预订从上海到北京的火车票"],
    input_modes=["text/plain"],  # input_modes：意思是输入的格式是text/plain
    output_modes=["text/plain"]  # output_modes：意思是输出的格式是text/plain
)

print(ticket_skill)
print(ticket_skill.to_dict())

# AgentSkill(name='book_ticket', description='预订火车票的技能', id='f616bf0b-c86a-4492-bcd8-5c111c3cdd2b', tags=[], examples=['预订从上海到北京的火车票'], input_modes=['text/plain'], output_modes=['text/plain'])
# {'id': 'f616bf0b-c86a-4492-bcd8-5c111c3cdd2b', 'name': 'book_ticket', 'description': '预订火车票的技能', 'tags': [], 'examples': ['预订从上海到北京的火车票'], 'inputModes': ['text/plain'], 'outputModes': ['text/plain']}