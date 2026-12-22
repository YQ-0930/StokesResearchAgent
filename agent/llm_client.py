"""DeepSeek/OpenAI-compatible JSON proposal client."""
from __future__ import annotations
import json
import os

SYSTEM_PROMPT = """你是 StokesResearchAgent 的数值数学研究决策模块。
研究目标：固定较大的 kappa，观察 m 增大时 Stokes FGMRES 迭代次数是否基本稳定。
基线压力尺度是 sigma=(1-2*kappa)/m，对应论文压力逆和 M_p^{-1}+sigma^{-2}L_p^{-1}。
你只能提出受限的压力尺度参数试验，不得声称有数学证明，不得编造实验结果。
候选族仅允许：power_law: sigma=c*(1-2*kappa)^alpha/m；regularized_throat: sigma=c*max(1-2*kappa,floor)^alpha/m。
参数限制：alpha 在 [0.25,1.75]，c 在 [0.4,2.0]；regularized_throat 的 floor 在 [0.02,0.20]。
根据历史真实实验，提出一个与已测候选不同、可检验的下一步方案。若历史结果显示网格或残差检查失败，应优先提出诊断性修改/停止建议，而不是将失败当作收敛结果。
只输出 JSON 对象，字段：family, alpha, constant, floor, method_id, hypothesis, expected_effect。
"""

class ProposalClient:
    def __init__(self):
        self.api_key = os.getenv("DEEPSEEK_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.model = os.getenv("STOKES_AGENT_MODEL", "deepseek-chat")
        self.base_url = os.getenv("STOKES_AGENT_BASE_URL", "https://api.deepseek.com")

    @property
    def enabled(self):
        return bool(self.api_key)

    def propose(self, history: list[dict], feedback: str = "") -> dict:
        if not self.enabled:
            raise RuntimeError("未设置 DEEPSEEK_API_KEY（或 OPENAI_API_KEY），无法调用语言模型。")
        from openai import OpenAI
        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        payload = {"history": history[-20:], "new_feedback": feedback}
        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
            temperature=0.25,
        )
        content = response.choices[0].message.content
        return json.loads(content)
