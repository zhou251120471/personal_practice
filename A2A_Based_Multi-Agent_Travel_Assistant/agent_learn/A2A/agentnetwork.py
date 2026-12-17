"""
    代理网络
"""
# AgentNetwork: 代理网络类，作用是管理多个代理的网络，每个代理都有一个url，可以通过url来访问代理的服务
from python_a2a import AgentNetwork
# 实例化一个 agentNetwork
network = AgentNetwork(name="MyNetwork")
# 添加一个agent，这个agent注册到了这个networt
network.add("TicketAgent", "http://127.0.0.1:5010")
# network.add("TicketAgent", "http://127.0.0.1:5009")

print(f"agent network-->{network.agent_cards}")
print('*'*80)

# 调用
client = network.get_agent("TicketAgent")
print(client.ask("预订一张从北京到上海的火车票"))