from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
MATCH_PATH = OUTPUT_DIR / "match_results.csv"

APP_TITLE = "基于大数据+AI的简历-岗位人才匹配系统"


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="AI",
    layout="wide",
)


STYLE = """
<style>
.block-container {
    padding-top: 1.4rem;
    max-width: 1320px;
}
.hero {
    border: 1px solid #dbe5ee;
    border-radius: 12px;
    padding: 24px 26px;
    background: linear-gradient(135deg, #f8fbff 0%, #edf7f2 48%, #fffaf1 100%);
    margin-bottom: 18px;
}
.hero-title {
    font-size: 2.15rem;
    line-height: 1.18;
    font-weight: 850;
    color: #111827;
    margin: 0 0 8px 0;
}
.hero-subtitle {
    color: #506173;
    font-size: 1rem;
    margin: 0 0 14px 0;
}
.badge {
    display: inline-block;
    padding: 5px 11px;
    border-radius: 999px;
    background: #eff6ff;
    color: #15559b;
    border: 1px solid #cfe1ff;
    font-size: .82rem;
    margin: 4px 6px 0 0;
}
.badge-green {
    background: #ecfdf3;
    color: #067647;
    border-color: #abefc6;
}
.badge-amber {
    background: #fffaeb;
    color: #b54708;
    border-color: #fedf89;
}
.section-note {
    color: #667085;
    font-size: .94rem;
    margin-top: -4px;
    margin-bottom: 12px;
}
.card-title {
    font-size: 1.2rem;
    font-weight: 780;
    color: #1f2937;
    margin-bottom: 8px;
}
.reason-box {
    border-left: 4px solid #2f80ed;
    background: #eef6ff;
    color: #174a7c;
    padding: 12px 14px;
    border-radius: 7px;
    margin-top: 10px;
}
.plan-box {
    border-left: 4px solid #12b76a;
    background: #ecfdf3;
    color: #05603a;
    padding: 11px 14px;
    border-radius: 7px;
    margin-top: 10px;
}
.risk-box {
    border-left: 4px solid #f79009;
    background: #fffaeb;
    color: #93370d;
    padding: 10px 14px;
    border-radius: 7px;
    margin-top: 8px;
}
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)


NUMERIC_COLS = [
    "overall_score",
    "total_score",
    "skill_match_score",
    "tfidf_score",
    "word2vec_score",
    "semantic_score",
    "text_similarity_score",
    "education_match_score",
    "experience_match_score",
    "city_match_score",
    "skill_gap_count",
    "rank_for_resume",
    "rank_for_job",
    "job_competitiveness",
    "job_top_score",
]

TEXT_DEFAULTS = {
    "common_skills": "",
    "missing_skills": "",
    "required_skills": "",
    "skills": "",
    "recommend_reason": "",
    "ai_recommend_reason": "",
    "match_level": "",
    "risk_tags": "",
    "learning_plan": "",
    "priority_skills": "",
    "job_competition_level": "",
}

COLUMN_CN = {
    "resume_id": "简历编号",
    "job_id": "岗位编号",
    "name": "学生姓名",
    "job_name": "岗位名称",
    "education": "学生学历",
    "education_req": "学历要求",
    "years": "学生经验年限",
    "years_req": "经验要求年限",
    "city_resume": "学生城市",
    "city_job": "岗位城市",
    "skills": "学生技能",
    "required_skills": "岗位要求技能",
    "common_skills": "共同技能",
    "missing_skills": "缺少技能",
    "overall_score": "综合匹配分",
    "total_score": "综合匹配分",
    "match_level": "匹配等级",
    "skill_match_score": "技能匹配分",
    "semantic_score": "文本语义分",
    "tfidf_score": "TF-IDF分",
    "word2vec_score": "Word2Vec分",
    "education_match_score": "学历匹配分",
    "experience_match_score": "经验匹配分",
    "city_match_score": "城市匹配分",
    "risk_tags": "风险标签",
    "priority_skills": "优先补齐技能",
    "learning_plan": "成长路线",
    "ai_recommend_reason": "AI推荐意见",
    "recommend_reason": "推荐理由",
    "skill_gap_count": "技能缺口数",
    "rank_for_resume": "学生视角排名",
    "rank_for_job": "岗位视角排名",
    "job_competitiveness": "岗位平均匹配分",
    "job_competition_level": "岗位竞争强度",
}


def score_level(score: float) -> str:
    if score >= 85:
        return "优秀"
    if score >= 70:
        return "良好"
    if score >= 55:
        return "可培养"
    return "待提升"


@st.cache_data
def load_data() -> pd.DataFrame:
    if not MATCH_PATH.exists():
        st.error("未找到 outputs/match_results.csv，请先在项目目录运行：python run_pipeline.py")
        st.stop()

    df = pd.read_csv(MATCH_PATH, encoding="utf-8-sig")
    if "overall_score" not in df.columns and "total_score" in df.columns:
        df["overall_score"] = df["total_score"]
    if "total_score" not in df.columns and "overall_score" in df.columns:
        df["total_score"] = df["overall_score"]
    if "text_similarity_score" not in df.columns and "semantic_score" in df.columns:
        df["text_similarity_score"] = df["semantic_score"]

    for col in NUMERIC_COLS:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    for col, default in TEXT_DEFAULTS.items():
        if col not in df.columns:
            df[col] = default
        df[col] = df[col].fillna(default).astype(str)

    if not df["match_level"].str.strip().any():
        df["match_level"] = df["overall_score"].map(score_level)
    if not df["risk_tags"].str.strip().any():
        df["risk_tags"] = "无明显风险"
    if not df["learning_plan"].str.strip().any():
        df["learning_plan"] = df["missing_skills"].map(default_learning_plan)
    return df


def split_items(value: object) -> list[str]:
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text or text.lower() in {"nan", "none", "null"}:
        return []
    return [item.strip() for item in text.replace("、", "|").split("|") if item.strip()]


def chips(value: object, default: str = "暂无") -> str:
    items = split_items(value)
    return "、".join(items) if items else default


def default_learning_plan(missing_value: object) -> str:
    missing = split_items(missing_value)
    if not missing:
        return "当前技能缺口较少，建议继续优化项目描述，补充业务背景、技术路线、个人贡献和量化成果。"
    return f"优先补齐 {chips('|'.join(missing[:3]))}，再通过课程项目或实训案例形成可展示成果。"


def reason_text(row) -> str:
    ai_reason = getattr(row, "ai_recommend_reason", "")
    if str(ai_reason).strip():
        return str(ai_reason)
    reason = getattr(row, "recommend_reason", "")
    if str(reason).strip():
        return str(reason)
    return "系统综合考虑技能、文本相似度、学历、经验和城市因素后生成该推荐。"


def cn_df(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    data = df.copy() if columns is None else df[columns].copy()
    for col in data.columns:
        if col in {
            "common_skills",
            "missing_skills",
            "required_skills",
            "skills",
            "priority_skills",
            "risk_tags",
        }:
            data[col] = data[col].map(chips)
    return data.rename(columns=COLUMN_CN)


def score_breakdown(row) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "评分维度": ["技能匹配", "TF-IDF文本", "Word2Vec语义", "学历匹配", "经验匹配", "城市匹配"],
            "分数": [
                row.skill_match_score,
                row.tfidf_score,
                row.word2vec_score,
                row.education_match_score,
                row.experience_match_score,
                row.city_match_score,
            ],
        }
    )


def metric_row(row) -> None:
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("综合匹配分", f"{row.overall_score:.1f}", getattr(row, "match_level", score_level(row.overall_score)))
    c2.metric("技能匹配分", f"{row.skill_match_score:.1f}")
    c3.metric("文本语义分", f"{row.semantic_score:.1f}")
    c4.metric("学历匹配分", f"{row.education_match_score:.1f}")
    c5.metric("经验匹配分", f"{row.experience_match_score:.1f}")
    c6.metric("技能缺口数", int(row.skill_gap_count))


def simulate_score(row, selected_skills: list[str]) -> tuple[float, float]:
    required = set(split_items(row.required_skills))
    common = set(split_items(row.common_skills))
    if not required:
        return row.overall_score, 0.0
    new_common = common | set(selected_skills)
    new_skill_score = min(len(new_common & required) / len(required) * 100, 100)
    new_total = row.overall_score + (new_skill_score - row.skill_match_score) * 0.35
    new_total = min(max(new_total, 0), 100)
    return round(new_total, 2), round(new_total - row.overall_score, 2)


def missing_skill_counter(df: pd.DataFrame) -> pd.DataFrame:
    counter: Counter[str] = Counter()
    for value in df["missing_skills"].fillna(""):
        counter.update(split_items(value))
    return pd.DataFrame([{"缺口技能": skill, "出现次数": count} for skill, count in counter.most_common()])


def job_competitiveness(df: pd.DataFrame) -> pd.DataFrame:
    comp = (
        df.groupby(["job_id", "job_name"], as_index=False)
        .agg(
            候选人数量=("resume_id", "nunique"),
            平均综合分=("overall_score", "mean"),
            最高综合分=("overall_score", "max"),
            高匹配候选人=("overall_score", lambda s: int((s >= 70).sum())),
            平均技能缺口=("skill_gap_count", "mean"),
        )
        .round(1)
    )

    def level(row) -> str:
        if row["最高综合分"] >= 85 or row["高匹配候选人"] >= 3:
            return "高"
        if row["最高综合分"] >= 70 or row["高匹配候选人"] >= 1:
            return "中"
        return "低"

    comp["竞争强度"] = comp.apply(level, axis=1)
    return comp.sort_values(["最高综合分", "平均综合分"], ascending=False)


def render_hero(df: pd.DataFrame) -> None:
    resumes = df["resume_id"].nunique()
    jobs = df["job_id"].nunique()
    max_score = df["overall_score"].max()
    avg_score = df["overall_score"].mean()

    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-title">{APP_TITLE}</div>
            <div class="hero-subtitle">13-group-001 | 融合 Hadoop/HDFS、PySpark、TF-IDF、Word2Vec、多维规则评分与可解释 AI 推荐意见的人岗匹配系统。</div>
            <span class="badge">学生岗位推荐</span>
            <span class="badge">岗位候选人推荐</span>
            <span class="badge badge-green">AI推荐意见</span>
            <span class="badge badge-green">职业成长路线</span>
            <span class="badge badge-amber">岗位竞争力分析</span>
            <span class="badge badge-amber">人岗适配矩阵</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("简历数量", resumes)
    c2.metric("岗位数量", jobs)
    c3.metric("匹配结果", len(df))
    c4.metric("最高综合分", f"{max_score:.1f}", f"平均 {avg_score:.1f}")


def render_home(df: pd.DataFrame) -> None:
    st.subheader("总览驾驶舱")
    st.markdown('<div class="section-note">从整体结果观察高分匹配、岗位竞争度和高频技能缺口。</div>', unsafe_allow_html=True)

    left, middle, right = st.columns([1.1, 1, 1])
    with left:
        top = df.sort_values("overall_score", ascending=False).head(10).copy()
        top["展示名称"] = top["name"] + " -> " + top["job_name"]
        st.markdown("#### 高分匹配前十名")
        st.bar_chart(top.set_index("展示名称")["overall_score"])
    with middle:
        comp = job_competitiveness(df).head(10)
        st.markdown("#### 岗位竞争力")
        st.bar_chart(comp.set_index("job_name")["最高综合分"])
    with right:
        gap = missing_skill_counter(df).head(10)
        st.markdown("#### 高频缺口技能")
        if gap.empty:
            st.info("暂无明显技能缺口。")
        else:
            st.bar_chart(gap.set_index("缺口技能")["出现次数"])

    st.markdown("#### 高分匹配样例")
    show = df.sort_values("overall_score", ascending=False).head(8)
    st.dataframe(
        cn_df(show, ["name", "job_name", "overall_score", "match_level", "skill_match_score", "semantic_score", "risk_tags", "priority_skills"]),
        use_container_width=True,
        hide_index=True,
    )


def render_student_card(row, rank: int) -> None:
    with st.container(border=True):
        st.markdown(f'<div class="card-title">推荐岗位 {rank}：{row.job_name}</div>', unsafe_allow_html=True)
        metric_row(row)
        left, right = st.columns([1.2, 1])
        with left:
            st.write("**岗位要求技能：**", chips(row.required_skills))
            st.write("**共同技能：**", chips(row.common_skills))
            st.write("**缺少技能：**", chips(row.missing_skills))
            st.markdown("**AI智能推荐意见**")
            st.markdown(f'<div class="reason-box">{reason_text(row)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="risk-box">风险标签：{chips(row.risk_tags, "无明显风险")}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="plan-box">成长路线：{row.learning_plan}</div>', unsafe_allow_html=True)
        with right:
            st.caption("分数构成")
            st.bar_chart(score_breakdown(row).set_index("评分维度"))

        missing = split_items(row.missing_skills)
        with st.expander("补技能后分数提升模拟"):
            if missing:
                selected = st.multiselect(
                    "选择计划补充的技能",
                    missing,
                    default=missing[:1],
                    key=f"student_sim_{row.resume_id}_{row.job_id}",
                )
                new_total, delta = simulate_score(row, selected)
                st.metric("模拟后综合分", f"{new_total:.1f}", f"+{delta:.1f}")
                st.write(f"建议把 {chips('|'.join(selected))} 做成课程项目、实训案例或证书材料后再写入简历。")
            else:
                st.success("当前岗位暂无明显技能缺口，建议继续优化项目表达和面试案例。")


def render_student_view(df: pd.DataFrame) -> None:
    st.subheader("学生视角：岗位推荐")
    students = df[["resume_id", "name", "education", "years", "city_resume", "skills"]].drop_duplicates("resume_id")
    labels = {f"{r.name}（{r.resume_id}）": r.resume_id for r in students.itertuples(index=False)}

    c1, c2, c3, c4 = st.columns([1.2, .8, .8, .8])
    selected = c1.selectbox("选择学生简历", list(labels.keys()))
    top_n = c2.slider("显示数量", 3, 10, 5, key="student_top")
    min_score = c3.slider("最低综合分", 0, 100, 0, key="student_min")
    cities = ["全部"] + sorted([c for c in df["city_job"].dropna().unique().tolist() if str(c).strip()])
    city = c4.selectbox("岗位城市", cities)

    resume_id = labels[selected]
    sub = df[(df["resume_id"] == resume_id) & (df["overall_score"] >= min_score)]
    if city != "全部":
        sub = sub[sub["city_job"] == city]
    sub = sub.sort_values("overall_score", ascending=False).head(top_n)
    info = students[students["resume_id"] == resume_id].iloc[0]

    st.info(f"{info['name']} | {info['education']} | {info['years']} 年经验 | 期望城市：{info['city_resume']} | 技能：{chips(info['skills'])}")
    if sub.empty:
        st.warning("当前筛选条件下暂无推荐岗位。")
        return

    st.bar_chart(sub.set_index("job_name")["overall_score"])
    for rank, row in enumerate(sub.itertuples(index=False), start=1):
        render_student_card(row, rank)


def render_job_card(row, rank: int) -> None:
    with st.container(border=True):
        st.markdown(f'<div class="card-title">推荐候选人 {rank}：{row.name}</div>', unsafe_allow_html=True)
        metric_row(row)
        left, right = st.columns([1.2, 1])
        with left:
            st.write("**候选人技能：**", chips(row.skills))
            st.write("**岗位要求技能：**", chips(row.required_skills))
            st.write("**候选人缺少技能：**", chips(row.missing_skills))
            st.markdown("**AI智能推荐意见**")
            st.markdown(f'<div class="reason-box">{reason_text(row)}</div>', unsafe_allow_html=True)
            st.markdown(f'<div class="risk-box">风险标签：{chips(row.risk_tags, "无明显风险")}</div>', unsafe_allow_html=True)
        with right:
            st.caption("候选人分数构成")
            st.bar_chart(score_breakdown(row).set_index("评分维度"))


def render_job_view(df: pd.DataFrame) -> None:
    st.subheader("岗位视角：候选人推荐")
    jobs = df[["job_id", "job_name", "education_req", "years_req", "city_job", "required_skills"]].drop_duplicates("job_id")
    labels = {f"{r.job_name}（{r.job_id}）": r.job_id for r in jobs.itertuples(index=False)}

    c1, c2, c3 = st.columns([1.4, .8, .8])
    selected = c1.selectbox("选择岗位", list(labels.keys()))
    top_n = c2.slider("显示数量", 3, 10, 5, key="job_top")
    min_score = c3.slider("最低综合分", 0, 100, 0, key="job_min")

    job_id = labels[selected]
    sub = df[(df["job_id"] == job_id) & (df["overall_score"] >= min_score)].sort_values("overall_score", ascending=False).head(top_n)
    info = jobs[jobs["job_id"] == job_id].iloc[0]

    st.info(f"{info['job_name']} | 学历要求：{info['education_req']} | 经验要求：{info['years_req']} 年 | 城市：{info['city_job']} | 技能：{chips(info['required_skills'])}")
    if sub.empty:
        st.warning("当前筛选条件下暂无候选人。")
        return

    st.bar_chart(sub.set_index("name")["overall_score"])
    st.dataframe(
        cn_df(sub, ["name", "overall_score", "match_level", "skill_match_score", "semantic_score", "education_match_score", "experience_match_score", "missing_skills"]),
        use_container_width=True,
        hide_index=True,
    )

    for rank, row in enumerate(sub.itertuples(index=False), start=1):
        render_job_card(row, rank)


def render_gap_view(df: pd.DataFrame) -> None:
    st.subheader("技能缺口洞察与培养建议")
    st.markdown('<div class="section-note">系统不只做推荐，还能总结群体短板，给出可执行的培养路线。</div>', unsafe_allow_html=True)

    gap = missing_skill_counter(df)
    if gap.empty:
        st.success("当前数据中暂无明显技能缺口。")
        return

    c1, c2 = st.columns([1, 1])
    with c1:
        st.markdown("#### 高频缺口技能")
        st.bar_chart(gap.head(15).set_index("缺口技能")["出现次数"])
    with c2:
        st.markdown("#### 培养路线建议")
        for skill in gap.head(8)["缺口技能"]:
            st.write(f"- {skill}：课程学习 + 小型项目 + 结果截图 + 简历量化描述。")

    st.markdown("#### 每位学生的优先成长方向")
    best = df.sort_values(["resume_id", "overall_score"], ascending=[True, False]).drop_duplicates("resume_id").copy()
    st.dataframe(
        cn_df(best, ["name", "job_name", "overall_score", "match_level", "priority_skills", "learning_plan"]),
        use_container_width=True,
        hide_index=True,
    )


def render_innovation_view(df: pd.DataFrame) -> None:
    st.subheader("创新分析台")
    st.markdown('<div class="section-note">用于答辩展示：岗位竞争力、全局适配矩阵、个人成长路线。</div>', unsafe_allow_html=True)

    comp = job_competitiveness(df)
    left, right = st.columns([1.05, 1])
    with left:
        st.markdown("#### 岗位竞争力排行")
        st.dataframe(comp.rename(columns={"job_id": "岗位编号", "job_name": "岗位名称"}), use_container_width=True, hide_index=True)
    with right:
        st.markdown("#### 岗位最高综合分")
        st.bar_chart(comp.set_index("job_name")["最高综合分"])

    st.markdown("#### 人岗适配矩阵")
    matrix = df.pivot_table(index="name", columns="job_name", values="overall_score", aggfunc="max").round(1)
    matrix.index.name = "学生姓名"
    # 这里直接展示矩阵表格，避免虚拟机缺少额外绘图库导致页面报错。
    st.dataframe(matrix, use_container_width=True)

    st.markdown("#### 个人职业路线生成器")
    students = df[["resume_id", "name"]].drop_duplicates("resume_id")
    labels = {f"{r.name}（{r.resume_id}）": r.resume_id for r in students.itertuples(index=False)}
    selected = st.selectbox("选择学生查看成长路线", list(labels.keys()), key="innovation_student")
    best = df[df["resume_id"] == labels[selected]].sort_values("overall_score", ascending=False).iloc[0]
    c1, c2, c3 = st.columns(3)
    c1.metric("当前最适合岗位", best.job_name)
    c2.metric("当前最佳综合分", f"{best.overall_score:.1f}", best.match_level)
    c3.metric("优先补齐技能", chips(best.priority_skills, "暂无优先缺口"))
    st.markdown(f'<div class="plan-box">{best.learning_plan}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="reason-box">{reason_text(best)}</div>', unsafe_allow_html=True)


def render_data_view(df: pd.DataFrame) -> None:
    st.subheader("数据预览与下载")
    st.write("可下载最终匹配结果，也可以在答辩时展示 HDFS 与 PySpark 的运行链路。")

    show_cols = [
        "resume_id",
        "name",
        "job_id",
        "job_name",
        "overall_score",
        "match_level",
        "skill_match_score",
        "semantic_score",
        "education_match_score",
        "experience_match_score",
        "risk_tags",
        "priority_skills",
        "learning_plan",
        "ai_recommend_reason",
    ]
    st.dataframe(cn_df(df.sort_values("overall_score", ascending=False), show_cols), use_container_width=True, hide_index=True)

    csv_data = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button("下载完整匹配结果 CSV", csv_data, "match_results.csv", "text/csv")

    st.markdown("#### HDFS + PySpark 截图命令")
    st.code(
        "python workflow/hdfs_utils.py\n"
        "hdfs dfs -ls /resume_matching/raw_data\n"
        "spark-submit workflow/spark_job.py\n"
        "hdfs dfs -ls /resume_matching/cleaned_data\n"
        "hdfs dfs -ls /resume_matching/results\n"
        "streamlit run app.py --server.address 0.0.0.0 --server.port 8501",
        language="bash",
    )


data = load_data()
render_hero(data)

tabs = st.tabs(["总览驾驶舱", "学生岗位推荐", "岗位候选人推荐", "技能缺口洞察", "创新分析台", "数据预览与下载"])
with tabs[0]:
    render_home(data)
with tabs[1]:
    render_student_view(data)
with tabs[2]:
    render_job_view(data)
with tabs[3]:
    render_gap_view(data)
with tabs[4]:
    render_innovation_view(data)
with tabs[5]:
    render_data_view(data)

st.caption("13-group-001 | 基于大数据+AI的简历-岗位人才匹配系统 | 本地算法 + HDFS/PySpark 验证 + Streamlit 展示")
