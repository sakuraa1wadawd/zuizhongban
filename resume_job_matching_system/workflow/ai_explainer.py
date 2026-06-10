from __future__ import annotations

import json
import math
import os
import urllib.request


def _is_blank(value: object) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null"}


def _items(value: object) -> list[str]:
    if _is_blank(value):
        return []
    return [item.strip() for item in str(value).replace("、", "|").split("|") if item.strip()]


def _join(items: list[str], default: str) -> str:
    return "、".join(items) if items else default


def _float(value: object, default: float = 0.0) -> float:
    try:
        num = float(value)
    except Exception:
        return default
    return default if math.isnan(num) else num


def _level(score: float) -> str:
    if score >= 85:
        return "优秀"
    if score >= 70:
        return "良好"
    if score >= 55:
        return "可培养"
    return "待提升"


def _semantic_level(score: float) -> str:
    if score >= 70:
        return "较高"
    if score >= 40:
        return "中等"
    return "偏低"


def local_explain(row: dict) -> str:
    """Generate a stable local AI-style explanation when no LLM key exists."""

    common = _items(row.get("common_skills"))
    missing = _items(row.get("missing_skills"))
    job_name = row.get("job_name") or "目标岗位"
    total = _float(row.get("total_score", row.get("overall_score")))
    skill = _float(row.get("skill_match_score"))
    semantic = _float(row.get("semantic_score", row.get("text_similarity_score")))
    education = _float(row.get("education_match_score"))
    experience = _float(row.get("experience_match_score"))
    city = _float(row.get("city_match_score"))

    strengths = []
    if common:
        strengths.append(f"已覆盖{_join(common[:5], '部分核心能力')}")
    if education >= 100:
        strengths.append("学历满足岗位门槛")
    if experience >= 100:
        strengths.append("经验年限满足要求")
    if city >= 100:
        strengths.append("城市匹配")
    if semantic >= 55:
        strengths.append("简历文本与岗位描述语义接近")
    if not strengths:
        strengths.append("具备一定培养基础")

    risks = []
    if missing:
        risks.append(f"缺少{_join(missing[:5], '关键技能')}")
    if skill < 60:
        risks.append("技能覆盖率偏低")
    if semantic < 35:
        risks.append("项目经历与岗位描述关联度不足")
    if education < 100:
        risks.append("学历条件低于岗位要求")
    if experience < 100:
        risks.append("经验年限仍需补充")
    if city < 100:
        risks.append("城市不完全匹配")
    if not risks:
        risks.append("暂无明显硬性短板")

    if missing:
        first = _join(missing[:3], "岗位关键技能")
        plan = f"建议先用7天补齐{first}基础，再用14天完成一个小型实训案例，最后把结果量化写入简历或作品集。"
    else:
        plan = "建议继续优化项目表述，突出业务背景、个人贡献、量化指标和最终成果，提升面试说服力。"

    return (
        f"匹配等级：{_level(total)}。"
        f"该候选人与{job_name}的综合匹配分为{total:.1f}，技能分{skill:.1f}，文本语义相似度{_semantic_level(semantic)}。"
        f"优势分析：{'；'.join(strengths)}。"
        f"风险提示：{'；'.join(risks)}。"
        f"提升建议：{plan}"
    )


def llm_explain(row: dict) -> str:
    """Use an OpenAI-compatible chat-completions endpoint when env vars exist.

    Required env var:
    - LLM_API_KEY

    Optional env vars:
    - LLM_BASE_URL, default https://api.openai.com/v1/chat/completions
    - LLM_MODEL, default gpt-4o-mini
    """

    api_key = os.getenv("LLM_API_KEY")
    if not api_key:
        return local_explain(row)

    base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1/chat/completions")
    model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    prompt = f"""
你是高校就业指导老师。请根据下面的人岗匹配结果，生成一段简洁、具体、可解释的推荐意见。
要求：
1. 说明匹配等级、优势、短板和提升建议；
2. 不要编造字段中不存在的技能；
3. 语言像给学生的就业建议，适合放在 Streamlit 项目展示页面。

学生：{row.get('name')}
岗位：{row.get('job_name')}
综合分：{row.get('total_score', row.get('overall_score'))}
技能分：{row.get('skill_match_score')}
TF-IDF分：{row.get('tfidf_score')}
Word2Vec分：{row.get('word2vec_score')}
学历分：{row.get('education_match_score')}
经验分：{row.get('experience_match_score')}
城市分：{row.get('city_match_score')}
共同技能：{row.get('common_skills')}
缺少技能：{row.get('missing_skills')}
"""
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": "你擅长生成简历-岗位匹配解释和职业提升建议。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.3,
    }
    req = urllib.request.Request(
        base_url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"].strip()
        return content or local_explain(row)
    except Exception:
        return local_explain(row)
