import pandas as pd

from pipeline import OUTPUT_DIR, calculate_rule_scores


if __name__ == "__main__":
    resumes = pd.read_csv(OUTPUT_DIR / "processed_resumes.csv", encoding="utf-8-sig")
    jobs = pd.read_csv(OUTPUT_DIR / "processed_jobs.csv", encoding="utf-8-sig")
    calculate_rule_scores(resumes, jobs)
    print("第 10 步完成：outputs/rule_scores.csv")
