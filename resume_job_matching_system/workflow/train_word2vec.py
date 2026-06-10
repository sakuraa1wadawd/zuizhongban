import pandas as pd

from pipeline import OUTPUT_DIR, train_word2vec


if __name__ == "__main__":
    resumes = pd.read_csv(OUTPUT_DIR / "processed_resumes.csv", encoding="utf-8-sig")
    jobs = pd.read_csv(OUTPUT_DIR / "processed_jobs.csv", encoding="utf-8-sig")
    train_word2vec(resumes, jobs)
    print("第 8 步完成：Word2Vec 模型已生成；若缺少依赖，则生成 fallback 说明。")
