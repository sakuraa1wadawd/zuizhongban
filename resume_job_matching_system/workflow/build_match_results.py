import pandas as pd

from pipeline import OUTPUT_DIR, build_match_results


if __name__ == "__main__":
    resumes = pd.read_csv(OUTPUT_DIR / "processed_resumes.csv", encoding="utf-8-sig")
    jobs = pd.read_csv(OUTPUT_DIR / "processed_jobs.csv", encoding="utf-8-sig")
    semantic = pd.read_csv(OUTPUT_DIR / "semantic_scores.csv", encoding="utf-8-sig")
    rule = pd.read_csv(OUTPUT_DIR / "rule_scores.csv", encoding="utf-8-sig")
    build_match_results(resumes, jobs, semantic, rule)
    print("第 11 步完成：outputs/match_results.csv")
