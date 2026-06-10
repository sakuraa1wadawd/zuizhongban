# VMware + Hadoop 运行说明

## 1. VMware 管理员模式

如果 VMware 只能以管理员模式打开，请在 Windows 中右键 VMware，选择“以管理员身份运行”。虚拟机启动后，后续命令都在虚拟机终端中执行。

## 2. 环境准备

进入项目目录：

```bash
cd resume_job_matching_system
```

创建 Python 环境：

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

如果虚拟机没有 `venv`：

```bash
sudo apt install python3-venv
```

## 3. Hadoop 文件上传

启动 Hadoop 后执行：

```bash
jps
python workflow/hdfs_utils.py
hdfs dfs -ls /resume_matching/raw_data
```

建议截图：`jps`、`hdfs dfs -ls /resume_matching/raw_data`。

## 4. 运行 AI 匹配流水线

```bash
python run_pipeline.py
```

成功后会生成：

```text
outputs/match_results.csv
outputs/semantic_scores.csv
outputs/rule_scores.csv
outputs/structured_resumes.csv
outputs/structured_jobs.csv
```

上传结果到 HDFS：

```bash
hdfs dfs -ls /resume_matching/results
```

建议截图：流水线运行成功截图、HDFS 输出目录截图。

## 5. 运行 PySpark 处理

任务书要求至少使用一次 PySpark 读取 HDFS 并写回 HDFS。本项目提供：

```bash
spark-submit workflow/spark_job.py
hdfs dfs -ls /resume_matching/cleaned_data
```

建议截图：`spark-submit` 成功输出、`/resume_matching/cleaned_data` 目录。

## 6. 大模型 AI 加分项

系统提供可选大模型解释模块。没有 API Key 时会使用本地解释模板；有 API Key 时可启用 OpenAI 兼容接口。

```bash
export LLM_API_KEY="你的API_KEY"
export LLM_BASE_URL="https://api.openai.com/v1/chat/completions"
export LLM_MODEL="gpt-4o-mini"
python run_pipeline.py
```

如果没有 API Key，也可以在答辩中说明：系统已预留大模型接口，当前演示使用本地模板兜底，避免网络不稳定影响现场演示。

## 7. 启动 Streamlit 页面

```bash
streamlit run app.py --server.address 0.0.0.0 --server.port 8501
```

如果在虚拟机浏览器打开：

```text
http://localhost:8501
```

如果在宿主机浏览器打开，需要查看虚拟机 IP：

```bash
ip addr
```

然后访问：

```text
http://虚拟机IP:8501
```

## 8. 实训截图清单

1. Hadoop 启动成功截图：`jps`
2. 原始数据上传 HDFS 截图
3. Python 流水线运行成功截图
4. 输出结果上传 HDFS 截图
5. PySpark 读取 HDFS 并写回结果截图
6. 学生视角岗位推荐页面截图
7. 岗位视角候选人推荐页面截图
8. 大模型推荐理由字段或页面截图
