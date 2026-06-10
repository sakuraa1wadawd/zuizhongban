from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import joblib
except Exception:
    joblib = None

try:
    import jieba
except Exception:
    jieba = None

try:
    from .ai_explainer import llm_explain, local_explain
except Exception:
    from ai_explainer import llm_explain, local_explain


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


SKILL_ALIASES = {
    "python": "Python",
    "pandas": "pandas",
    "numpy": "numpy",
    "sql": "SQL",
    "excel": "Excel",
    "tableau": "Tableau",
    "powerbi": "PowerBI",
    "power bi": "PowerBI",
    "数据分析": "数据分析",
    "数据清洗": "数据清洗",
    "数据可视化": "数据可视化",
    "可视化": "数据可视化",
    "指标分析": "指标体系",
    "指标体系": "指标体系",
    "用户画像": "用户画像",
    "用户增长": "用户增长",
    "活动复盘": "活动复盘",
    "用户调研": "用户调研",
    "hadoop": "Hadoop",
    "hdfs": "HDFS",
    "hive": "Hive",
    "spark": "Spark",
    "spark streaming": "Spark Streaming",
    "flink": "Flink",
    "kafka": "Kafka",
    "scala": "Scala",
    "etl": "ETL",
    "数据仓库": "数据仓库",
    "数仓": "数据仓库",
    "维度建模": "维度建模",
    "数据质量": "数据质量",
    "数据治理": "数据治理",
    "元数据": "元数据管理",
    "元数据管理": "元数据管理",
    "java": "Java",
    "springboot": "SpringBoot",
    "spring boot": "SpringBoot",
    "mysql": "MySQL",
    "redis": "Redis",
    "rabbitmq": "RabbitMQ",
    "fastapi": "FastAPI",
    "restful": "RESTful API",
    "api": "RESTful API",
    "linux": "Linux",
    "docker": "Docker",
    "kubernetes": "Kubernetes",
    "k8s": "Kubernetes",
    "shell": "Shell",
    "nginx": "Nginx",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "html": "HTML",
    "css": "CSS",
    "javascript": "JavaScript",
    "js": "JavaScript",
    "typescript": "TypeScript",
    "vue": "Vue",
    "react": "React",
    "小程序": "小程序",
    "爬虫": "爬虫",
    "selenium": "Selenium",
    "pytest": "pytest",
    "jmeter": "JMeter",
    "自动化测试": "自动化测试",
    "接口测试": "接口测试",
    "性能测试": "性能测试",
    "axure": "Axure",
    "墨刀": "墨刀",
    "需求分析": "需求分析",
    "竞品分析": "竞品分析",
    "产品经理": "产品经理",
    "sklearn": "scikit-learn",
    "scikit-learn": "scikit-learn",
    "xgboost": "XGBoost",
    "机器学习": "机器学习",
    "特征工程": "特征工程",
    "分类": "分类模型",
    "回归": "回归模型",
    "模型评估": "模型评估",
    "推荐系统": "推荐系统",
    "协同过滤": "协同过滤",
    "向量召回": "向量召回",
    "pytorch": "PyTorch",
    "opencv": "OpenCV",
    "深度学习": "深度学习",
    "目标检测": "目标检测",
    "图像分类": "图像分类",
    "jieba": "jieba",
    "gensim": "gensim",
    "word2vec": "Word2Vec",
    "tf-idf": "TF-IDF",
    "tfidf": "TF-IDF",
    "nlp": "NLP",
    "文本相似度": "文本相似度",
    "transformers": "Transformers",
    "bert": "BERT",
    "大模型": "大模型应用",
    "llm": "大模型应用",
    "prompt": "Prompt",
    "langchain": "LangChain",
    "rag": "RAG",
    "向量数据库": "向量数据库",
}

EDU_LEVEL = {"不限": 0, "大专": 1, "本科": 2, "硕士": 3, "博士": 4}
STOPWORDS = {
    "的",
    "了",
    "和",
    "与",
    "及",
    "以及",
    "本人",
    "熟悉",
    "了解",
    "负责",
    "要求",
    "岗位",
    "参与",
    "项目",
    "经验",
    "方向",
    "相关",
    "较强",
}


def normalize_text(text: object) -> str:
    text = str(text)
    text = text.replace("；", " ").replace("、", " ").replace("，", " ").replace("。", " ")
    text = text.replace("/", " ").replace(":", " ").replace("：", " ").replace("；", " ")
    return re.sub(r"\s+", " ", text).strip()


def _contains_skill(text: str, key: str) -> bool:
    if re.fullmatch(r"[A-Za-z0-9+#.\-/ ]+", key):
        pattern = rf"(?<![A-Za-z0-9+#.\-/]){re.escape(key.lower())}(?![A-Za-z0-9+#.\-/])"
        return re.search(pattern, text.lower()) is not None
    return key.lower() in text.lower()


def extract_skills(text: object) -> list[str]:
    normalized = normalize_text(text)
    found: list[str] = []
    for key, standard in sorted(SKILL_ALIASES.items(), key=lambda item: len(item[0]), reverse=True):
        if _contains_skill(normalized, key) and standard not in found:
            found.append(standard)
    return found


def split_items(value: object) -> list[str]:
    if value is None:
        return []
    if isinstance(value, float) and math.isnan(value):
        return []
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []
    return [item.strip() for item in text.replace("、", "|").split("|") if item.strip()]


def join_items(items: list[str], default: str = "暂无") -> str:
    return "、".join(items) if items else default


def clean_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    resumes = pd.read_csv(DATA_DIR / "raw_resumes_dirty.csv", encoding="utf-8-sig")
    jobs = pd.read_csv(DATA_DIR / "raw_jobs_dirty.csv", encoding="utf-8-sig")
    resumes["raw_text"] = resumes["raw_text"].map(normalize_text)
    jobs["raw_text"] = jobs["raw_text"].map(normalize_text)
    resumes.to_csv(OUTPUT_DIR / "clean_resumes.csv", index=False, encoding="utf-8-sig")
    jobs.to_csv(OUTPUT_DIR / "clean_jobs.csv", index=False, encoding="utf-8-sig")
    (OUTPUT_DIR / "cleaning_log.md").write_text(
        "# 数据清洗日志\n\n"
        "- 统一中英文标点和异常空白字符。\n"
        "- 保留原始语义信息，用于后续字段结构化、分词和语义建模。\n"
        "- 数据规模已扩展为多方向简历与岗位，覆盖数据分析、大数据、算法、测试、产品、运维和大模型应用等方向。\n",
        encoding="utf-8",
    )
    return resumes, jobs


def structure_data(resumes: pd.DataFrame, jobs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    resumes = resumes.copy()
    jobs = jobs.copy()
    resumes["skills"] = resumes["raw_text"].map(lambda x: "|".join(extract_skills(x)))
    jobs["required_skills"] = jobs["raw_text"].map(lambda x: "|".join(extract_skills(x)))
    resumes["education_level"] = resumes["education"].map(EDU_LEVEL).fillna(0).astype(int)
    jobs["education_req_level"] = jobs["education_req"].map(EDU_LEVEL).fillna(0).astype(int)
    resumes["years"] = resumes["years"].fillna(0).astype(int)
    jobs["years_req"] = jobs["years_req"].fillna(0).astype(int)
    resumes.to_csv(OUTPUT_DIR / "structured_resumes.csv", index=False, encoding="utf-8-sig")
    jobs.to_csv(OUTPUT_DIR / "structured_jobs.csv", index=False, encoding="utf-8-sig")
    return resumes, jobs


def build_text_resources() -> None:
    resources = {"stopwords": sorted(STOPWORDS), "skill_aliases": SKILL_ALIASES}
    (OUTPUT_DIR / "text_resources.json").write_text(json.dumps(resources, ensure_ascii=False, indent=2), encoding="utf-8")


def tokenize(text: object) -> str:
    normalized = normalize_text(text)
    if jieba is not None:
        tokens = jieba.lcut(normalized)
    else:
        tokens = re.split(r"[\s,，、；;：:。]+", normalized)

    words = []
    for word in tokens:
        word = word.strip()
        if not word or word in STOPWORDS:
            continue
        words.append(word)
    return " ".join(words)


def preprocess_text(resumes: pd.DataFrame, jobs: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    resumes = resumes.copy()
    jobs = jobs.copy()
    resumes["clean_text"] = (resumes["raw_text"] + " " + resumes["skills"].fillna("")).map(tokenize)
    jobs["clean_text"] = (jobs["raw_text"] + " " + jobs["required_skills"].fillna("")).map(tokenize)
    resumes.to_csv(OUTPUT_DIR / "processed_resumes.csv", index=False, encoding="utf-8-sig")
    jobs.to_csv(OUTPUT_DIR / "processed_jobs.csv", index=False, encoding="utf-8-sig")
    return resumes, jobs


def train_tfidf(resumes: pd.DataFrame, jobs: pd.DataFrame):
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer

        texts = pd.concat([resumes["clean_text"], jobs["clean_text"]], ignore_index=True)
        vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
        matrix = vectorizer.fit_transform(texts)
        resume_matrix = matrix[: len(resumes)]
        job_matrix = matrix[len(resumes) :]
        if joblib is not None:
            joblib.dump(vectorizer, OUTPUT_DIR / "tfidf_vectorizer.pkl")
            joblib.dump(resume_matrix, OUTPUT_DIR / "resume_tfidf_matrix.pkl")
            joblib.dump(job_matrix, OUTPUT_DIR / "job_tfidf_matrix.pkl")
        return resume_matrix, job_matrix
    except Exception:
        return None, None


def train_word2vec(resumes: pd.DataFrame, jobs: pd.DataFrame) -> None:
    sentences = [text.split() for text in pd.concat([resumes["clean_text"], jobs["clean_text"]], ignore_index=True)]
    try:
        from gensim.models import Word2Vec

        model = Word2Vec(sentences=sentences, vector_size=64, window=4, min_count=1, workers=1, seed=42)
        model.save(str(OUTPUT_DIR / "word2vec.model"))
    except Exception:
        (OUTPUT_DIR / "word2vec_fallback_note.txt").write_text(
            "当前环境无法训练 gensim/Word2Vec，系统已自动退化为基于分词重合度的语义分计算，仍可完成项目展示。\n",
            encoding="utf-8",
        )


def tfidf_scores(resumes: pd.DataFrame, jobs: pd.DataFrame, resume_matrix, job_matrix) -> pd.DataFrame:
    rows = []
    if resume_matrix is not None and job_matrix is not None:
        try:
            from sklearn.metrics.pairwise import cosine_similarity

            sim = cosine_similarity(resume_matrix, job_matrix)
            for i, resume in enumerate(resumes.itertuples(index=False)):
                for j, job in enumerate(jobs.itertuples(index=False)):
                    rows.append({"resume_id": resume.resume_id, "job_id": job.job_id, "tfidf_score": round(float(sim[i, j]) * 100, 2)})
            return pd.DataFrame(rows)
        except Exception:
            pass

    for resume in resumes.itertuples(index=False):
        resume_words = set(str(resume.clean_text).split())
        for job in jobs.itertuples(index=False):
            job_words = set(str(job.clean_text).split())
            union = resume_words | job_words
            score = len(resume_words & job_words) / len(union) if union else 0
            rows.append({"resume_id": resume.resume_id, "job_id": job.job_id, "tfidf_score": round(score * 100, 2)})
    return pd.DataFrame(rows)


def _average_vector(words: list[str], model) -> np.ndarray:
    vectors = [model.wv[word] for word in words if word in model.wv]
    if not vectors:
        return np.zeros(model.vector_size)
    return np.mean(vectors, axis=0)


def word2vec_scores(resumes: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    sentences = [text.split() for text in pd.concat([resumes["clean_text"], jobs["clean_text"]], ignore_index=True)]
    rows = []
    try:
        from gensim.models import Word2Vec

        model = Word2Vec(sentences=sentences, vector_size=64, window=4, min_count=1, workers=1, seed=42)
        resume_vectors = [_average_vector(str(text).split(), model) for text in resumes["clean_text"]]
        job_vectors = [_average_vector(str(text).split(), model) for text in jobs["clean_text"]]
        for i, resume in enumerate(resumes.itertuples(index=False)):
            rv = resume_vectors[i]
            for j, job in enumerate(jobs.itertuples(index=False)):
                jv = job_vectors[j]
                denom = np.linalg.norm(rv) * np.linalg.norm(jv)
                score = float(np.dot(rv, jv) / denom) if denom else 0.0
                rows.append({"resume_id": resume.resume_id, "job_id": job.job_id, "word2vec_score": round(max(score, 0) * 100, 2)})
        return pd.DataFrame(rows)
    except Exception:
        for resume in resumes.itertuples(index=False):
            resume_words = set(str(resume.clean_text).split())
            for job in jobs.itertuples(index=False):
                job_words = set(str(job.clean_text).split())
                inter = len(resume_words & job_words)
                denom = math.sqrt(max(len(resume_words), 1) * max(len(job_words), 1))
                score = inter / denom if denom else 0
                rows.append({"resume_id": resume.resume_id, "job_id": job.job_id, "word2vec_score": round(score * 100, 2)})
        return pd.DataFrame(rows)


def calculate_rule_scores(resumes: pd.DataFrame, jobs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for resume in resumes.itertuples(index=False):
        resume_skills = set(split_items(resume.skills))
        for job in jobs.itertuples(index=False):
            job_skills = set(split_items(job.required_skills))
            common = sorted(resume_skills & job_skills)
            missing = sorted(job_skills - resume_skills)
            skill_score = len(common) / len(job_skills) * 100 if job_skills else 0
            edu_score = 100 if resume.education_level >= job.education_req_level else 45
            if job.years_req <= 0:
                exp_score = 100
            else:
                exp_score = 100 if resume.years >= job.years_req else max(35, resume.years / job.years_req * 100)
            city_score = 100 if resume.city == job.city else 65
            rows.append(
                {
                    "resume_id": resume.resume_id,
                    "job_id": job.job_id,
                    "skill_match_score": round(skill_score, 2),
                    "education_match_score": round(edu_score, 2),
                    "experience_match_score": round(exp_score, 2),
                    "city_match_score": round(city_score, 2),
                    "common_skills": "|".join(common),
                    "missing_skills": "|".join(missing),
                }
            )
    rule = pd.DataFrame(rows)
    rule.to_csv(OUTPUT_DIR / "rule_scores.csv", index=False, encoding="utf-8-sig")
    return rule


def match_level(score: float) -> str:
    if score >= 85:
        return "优秀"
    if score >= 70:
        return "良好"
    if score >= 55:
        return "可培养"
    return "待提升"


def build_reason(row: pd.Series) -> str:
    common = join_items(split_items(row.common_skills), "暂无明显共同技能")
    missing = join_items(split_items(row.missing_skills), "暂无明显缺口")
    parts = [f"共同技能包括 {common}。"]
    parts.append("学历满足岗位要求。" if row.education_match_score >= 100 else "学历条件低于岗位要求。")
    parts.append("经验年限满足岗位要求。" if row.experience_match_score >= 100 else "经验年限仍需补充。")
    parts.append("城市匹配。" if row.city_match_score >= 100 else "城市不完全匹配，可关注远程或异地机会。")
    parts.append(f"建议补充：{missing}。")
    return "".join(parts)


def build_risk_tags(row: pd.Series) -> str:
    tags = []
    if row.skill_match_score < 60:
        tags.append("技能缺口")
    if row.semantic_score < 35:
        tags.append("语义关联不足")
    if row.education_match_score < 100:
        tags.append("学历门槛")
    if row.experience_match_score < 100:
        tags.append("经验不足")
    if row.city_match_score < 100:
        tags.append("城市差异")
    return "|".join(tags) if tags else "无明显风险"


def build_learning_plan(row: pd.Series) -> str:
    missing = split_items(row.missing_skills)
    if not missing:
        return "当前技能缺口较少，建议重点优化项目描述：补充业务背景、技术路线、个人贡献和量化成果。"
    first = join_items(missing[:3], "岗位关键技能")
    if len(missing) <= 2:
        return f"7天内补齐 {first} 的基础语法和常用场景，14天内完成一个小型案例，并把结果写入简历。"
    return f"优先补齐 {first}；第1周学基础，第2周做实训，第3-4周整理项目文档、截图和可量化成果。"


def safe_ai_explain(row: pd.Series) -> str:
    data = row.to_dict()
    try:
        text = llm_explain(data)
    except Exception:
        text = local_explain(data)
    return text.strip() if text and str(text).strip() else local_explain(data)


def save_innovation_outputs(result: pd.DataFrame) -> None:
    gap_counter: Counter[str] = Counter()
    gap_scores: defaultdict[str, list[float]] = defaultdict(list)
    for row in result.itertuples(index=False):
        for skill in split_items(row.missing_skills):
            gap_counter[skill] += 1
            gap_scores[skill].append(float(row.overall_score))

    gap_rows = []
    for skill, count in gap_counter.most_common():
        scores = gap_scores[skill]
        gap_rows.append(
            {
                "skill": skill,
                "count": count,
                "avg_match_score": round(sum(scores) / len(scores), 2) if scores else 0,
                "training_advice": f"围绕 {skill} 补充课程学习、项目实训、证书或作品集证明。",
            }
        )
    pd.DataFrame(gap_rows).to_csv(OUTPUT_DIR / "skill_gap_summary.csv", index=False, encoding="utf-8-sig")

    job_comp = (
        result.groupby(["job_id", "job_name"], as_index=False)
        .agg(
            candidate_count=("resume_id", "nunique"),
            avg_score=("overall_score", "mean"),
            max_score=("overall_score", "max"),
            high_candidate_count=("overall_score", lambda s: int((s >= 70).sum())),
            avg_skill_gap=("skill_gap_count", "mean"),
        )
        .round({"avg_score": 2, "max_score": 2, "avg_skill_gap": 2})
    )
    def competition_level(row: pd.Series) -> str:
        if row["max_score"] >= 85 or row["high_candidate_count"] >= 3:
            return "高"
        if row["max_score"] >= 70 or row["high_candidate_count"] >= 1:
            return "中"
        return "低"

    job_comp["competition_level"] = job_comp.apply(competition_level, axis=1)
    job_comp.to_csv(OUTPUT_DIR / "job_competitiveness.csv", index=False, encoding="utf-8-sig")

    best = result.sort_values(["resume_id", "overall_score"], ascending=[True, False]).drop_duplicates("resume_id")
    growth = best[
        [
            "resume_id",
            "name",
            "job_id",
            "job_name",
            "overall_score",
            "match_level",
            "priority_skills",
            "learning_plan",
        ]
    ].rename(
        columns={
            "job_id": "best_job_id",
            "job_name": "best_job_name",
            "overall_score": "best_score",
        }
    )
    growth.to_csv(OUTPUT_DIR / "resume_growth_plan.csv", index=False, encoding="utf-8-sig")


def build_match_results(resumes: pd.DataFrame, jobs: pd.DataFrame, semantic: pd.DataFrame, rule: pd.DataFrame) -> pd.DataFrame:
    result = rule.merge(semantic, on=["resume_id", "job_id"], how="left")
    result = result.merge(resumes[["resume_id", "name", "education", "years", "city", "skills"]], on="resume_id", how="left")
    result = result.merge(
        jobs[["job_id", "job_name", "education_req", "years_req", "city", "required_skills"]],
        on="job_id",
        how="left",
        suffixes=("_resume", "_job"),
    )
    result["tfidf_score"] = result["tfidf_score"].fillna(0)
    result["word2vec_score"] = result["word2vec_score"].fillna(0)
    result["semantic_score"] = (result["tfidf_score"] * 0.60 + result["word2vec_score"] * 0.40).round(2)
    result["text_similarity_score"] = result["semantic_score"]
    result["total_score"] = (
        result["skill_match_score"] * 0.35
        + result["tfidf_score"] * 0.20
        + result["word2vec_score"] * 0.15
        + result["education_match_score"] * 0.15
        + result["experience_match_score"] * 0.10
        + result["city_match_score"] * 0.05
    ).round(2)
    result["overall_score"] = result["total_score"]
    result["match_level"] = result["overall_score"].map(match_level)
    result["skill_gap_count"] = result["missing_skills"].map(lambda x: len(split_items(x)))
    result["priority_skills"] = result["missing_skills"].map(lambda x: "|".join(split_items(x)[:5]))
    result["risk_tags"] = result.apply(build_risk_tags, axis=1)
    result["learning_plan"] = result.apply(build_learning_plan, axis=1)
    result["recommend_reason"] = result.apply(build_reason, axis=1)
    result["ai_recommend_reason"] = result.apply(safe_ai_explain, axis=1)
    result["rank_for_resume"] = result.groupby("resume_id")["overall_score"].rank(method="first", ascending=False).astype(int)
    result["rank_for_job"] = result.groupby("job_id")["overall_score"].rank(method="first", ascending=False).astype(int)
    result["job_competitiveness"] = result.groupby("job_id")["overall_score"].transform("mean").round(2)
    result["job_top_score"] = result.groupby("job_id")["overall_score"].transform("max").round(2)
    result["job_competition_level"] = result["job_top_score"].map(lambda x: "高" if x >= 85 else "中" if x >= 70 else "低")

    result = result.sort_values(["resume_id", "overall_score"], ascending=[True, False])
    result.to_csv(OUTPUT_DIR / "match_results.csv", index=False, encoding="utf-8-sig")
    save_innovation_outputs(result)
    return result


def run_pipeline() -> None:
    resumes, jobs = clean_data()
    resumes, jobs = structure_data(resumes, jobs)
    build_text_resources()
    resumes, jobs = preprocess_text(resumes, jobs)
    resume_matrix, job_matrix = train_tfidf(resumes, jobs)
    train_word2vec(resumes, jobs)
    tfidf = tfidf_scores(resumes, jobs, resume_matrix, job_matrix)
    w2v = word2vec_scores(resumes, jobs)
    semantic = tfidf.merge(w2v, on=["resume_id", "job_id"], how="outer")
    semantic["semantic_score"] = (semantic["tfidf_score"].fillna(0) * 0.60 + semantic["word2vec_score"].fillna(0) * 0.40).round(2)
    semantic.to_csv(OUTPUT_DIR / "semantic_scores.csv", index=False, encoding="utf-8-sig")
    rule = calculate_rule_scores(resumes, jobs)
    result = build_match_results(resumes, jobs, semantic, rule)
    summary = {
        "resume_count": int(len(resumes)),
        "job_count": int(len(jobs)),
        "match_count": int(len(result)),
        "avg_score": round(float(result["overall_score"].mean()), 2),
        "max_score": round(float(result["overall_score"].max()), 2),
        "innovation_outputs": [
            "skill_gap_summary.csv",
            "job_competitiveness.csv",
            "resume_growth_plan.csv",
        ],
    }
    (OUTPUT_DIR / "model_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("pipeline finished")
    print("resumes:", len(resumes), "jobs:", len(jobs), "matches:", len(result))
    print("outputs:", OUTPUT_DIR)


if __name__ == "__main__":
    run_pipeline()
