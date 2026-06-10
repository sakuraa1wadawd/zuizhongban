import pandas as pd

from pipeline import OUTPUT_DIR, preprocess_text


if __name__ == "__main__":
    resumes = pd.read_csv(OUTPUT_DIR / "structured_resumes.csv", encoding="utf-8-sig")
    jobs = pd.read_csv(OUTPUT_DIR / "structured_jobs.csv", encoding="utf-8-sig")
    preprocess_text(resumes, jobs)
    print("第 6 步完成：outputs/processed_resumes.csv, outputs/processed_jobs.csv")
