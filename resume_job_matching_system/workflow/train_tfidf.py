import pandas as pd

from pipeline import OUTPUT_DIR, train_tfidf


if __name__ == "__main__":
    resumes = pd.read_csv(OUTPUT_DIR / "processed_resumes.csv", encoding="utf-8-sig")
    jobs = pd.read_csv(OUTPUT_DIR / "processed_jobs.csv", encoding="utf-8-sig")
    train_tfidf(resumes, jobs)
    print("第 7 步完成：TF-IDF 向量器和矩阵已生成；若缺少依赖，则自动降级跳过 pkl 输出。")
