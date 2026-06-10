import pandas as pd

from pipeline import OUTPUT_DIR, tfidf_scores, train_tfidf, word2vec_scores


if __name__ == "__main__":
    resumes = pd.read_csv(OUTPUT_DIR / "processed_resumes.csv", encoding="utf-8-sig")
    jobs = pd.read_csv(OUTPUT_DIR / "processed_jobs.csv", encoding="utf-8-sig")
    resume_matrix, job_matrix = train_tfidf(resumes, jobs)
    tfidf = tfidf_scores(resumes, jobs, resume_matrix, job_matrix)
    w2v = word2vec_scores(resumes, jobs)
    semantic = tfidf.merge(w2v, on=["resume_id", "job_id"], how="outer")
    semantic["semantic_score"] = (semantic["tfidf_score"].fillna(0) * 0.60 + semantic["word2vec_score"].fillna(0) * 0.40).round(2)
    semantic.to_csv(OUTPUT_DIR / "semantic_scores.csv", index=False, encoding="utf-8-sig")
    print("第 9 步完成：outputs/semantic_scores.csv")
