# 基于大数据 + AI 的简历-岗位人才匹配系统

本项目实现一个简历与岗位智能匹配系统，包含数据清洗、字段结构化、文本预处理、TF-IDF/Word2Vec 训练、语义分计算、规则分计算、最终匹配结果生成和 Streamlit 网页展示。

## 1. 技术栈

- Hadoop/HDFS：用于体现大数据项目的数据存储与文件管理流程
- pandas / numpy：数据清洗、结构化和评分计算
- scikit-learn：TF-IDF 向量化、余弦相似度
- gensim：Word2Vec 训练
- jieba：中文文本分词
- joblib：模型与向量矩阵保存
- streamlit：Web 页面展示
- 大模型 AI：可选 OpenAI 兼容接口，用于生成更自然的推荐理由和提升建议

## 2. 项目结构

```text
resume_job_matching_system/
  data/
    raw_resumes_dirty.csv
    raw_jobs_dirty.csv
  workflow/
    pipeline.py
    hdfs_utils.py
    spark_job.py
    ai_explainer.py
  outputs/
    clean_resumes.csv
    clean_jobs.csv
    structured_resumes.csv
    structured_jobs.csv
    processed_resumes.csv
    processed_jobs.csv
    semantic_scores.csv
    rule_scores.csv
    match_results.csv
  app.py
  run_pipeline.py
  requirements.txt
```

## 3. 一键运行

```bash
pip install -r requirements.txt
python run_pipeline.py
streamlit run app.py
```

如果在 VMware 里运行，请先进入项目目录：

```bash
cd resume_job_matching_system
```

## 4. 两个使用视角

### 学生视角：查看岗位推荐

左侧选择学生简历，右侧展示推荐岗位 Top-N，包括：

- 综合匹配分
- 技能匹配分
- 文本相似度分
- 学历匹配分
- 经验匹配分
- 推荐理由
- 缺少技能或提升建议

### 岗位视角：查看候选人推荐

左侧选择岗位，右侧展示候选人 Top-N，包括：

- 综合匹配分
- 候选人具备的核心技能
- 候选人缺少的岗位技能
- 推荐或不推荐原因

## 5. 综合评分公式

```text
综合匹配分 =
  技能匹配分 * 35%
+ TF-IDF 相似度分 * 20%
+ Word2Vec 相似度分 * 15%
+ 学历匹配分 * 15%
+ 经验匹配分 * 10%
+ 城市匹配分 * 5%
```

## 6. 大模型 AI 加分项

系统内置 `workflow/ai_explainer.py`。默认情况下，即使没有 API Key，也会使用本地模板生成可解释推荐理由。

如果要启用真正的大模型接口，需要配置 OpenAI 兼容环境变量：

```bash
export LLM_API_KEY="你的API_KEY"
export LLM_BASE_URL="https://api.openai.com/v1/chat/completions"
export LLM_MODEL="gpt-4o-mini"
python run_pipeline.py
```

也可以把 `LLM_BASE_URL` 换成其他 OpenAI 兼容的大模型平台地址。启用后，`outputs/match_results.csv` 中的 `ai_recommend_reason` 字段会由大模型生成。

## 7. Hadoop 运行建议

本项目的核心算法使用 Python 生态完成。Hadoop 部分建议用于数据文件管理和实训截图展示：

```bash
python workflow/hdfs_utils.py
hdfs dfs -ls /resume_matching/raw_data
```

运行 Python 流水线后，可将结果上传到 HDFS：

```bash
python run_pipeline.py
python workflow/hdfs_utils.py
hdfs dfs -ls /resume_matching/results
```

## 8. PySpark 运行

先上传原始数据到 HDFS，再运行 PySpark 清洗脚本：

```bash
python workflow/hdfs_utils.py
spark-submit workflow/spark_job.py
hdfs dfs -ls /resume_matching/cleaned_data
```

然后启动网页：

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```
