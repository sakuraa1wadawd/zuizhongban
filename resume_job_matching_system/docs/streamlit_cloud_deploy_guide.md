# Streamlit Cloud 部署说明：13-group-001

## 1. 部署前检查

项目根目录需要包含：

```text
app.py
requirements.txt
outputs/match_results.csv
data/
workflow/
```

本项目的 Streamlit 页面直接读取：

```text
outputs/match_results.csv
```

所以部署前请先运行：

```bash
python run_pipeline.py
```

## 2. 上传到 GitHub

新建一个 GitHub 仓库，建议命名为：

```text
13-group-001
```

把 `resume_job_matching_system` 文件夹里的内容上传到仓库根目录。

注意：上传后仓库根目录应该直接能看到：

```text
app.py
requirements.txt
run_pipeline.py
outputs/
```

不要多套一层文件夹。

## 3. Streamlit Cloud 部署

打开：

```text
https://share.streamlit.io/
```

或：

```text
https://streamlit.io/cloud
```

选择：

```text
New app
```

配置：

```text
Repository: 你的GitHub账号/13-group-001
Branch: main
Main file path: app.py
App URL: 13-group-001
```

部署成功后，公开访问地址一般是：

```text
https://13-group-001.streamlit.app/
```

如果该名字已被占用，可以改成：

```text
https://13-group-001-resume-match.streamlit.app/
```

## 4. 常见问题

### 4.1 页面提示找不到 match_results.csv

说明 `outputs/match_results.csv` 没有上传到 GitHub。请先本地运行：

```bash
python run_pipeline.py
```

然后把 `outputs/match_results.csv` 提交到 GitHub。

### 4.2 依赖安装失败

检查 `requirements.txt` 是否包含：

```text
pandas
numpy
scikit-learn
gensim
jieba
joblib
streamlit
```

### 4.3 中文乱码

确保 CSV 使用 UTF-8 with BOM 或 UTF-8 编码。项目代码读取时已使用：

```python
encoding="utf-8-sig"
```

## 5. 答辩说明话术

可以这样介绍：

> 我们将本地 Hadoop + PySpark 项目的最终匹配结果发布到 Streamlit Cloud，形成公开可访问的网站。网站支持学生视角和岗位视角，能够展示综合分、技能分、TF-IDF 分、Word2Vec 分、学历分、经验分、共同技能、缺少技能和推荐理由。

