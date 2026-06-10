import pandas as pd

from pipeline import OUTPUT_DIR, structure_data


if __name__ == "__main__":
    resumes = pd.read_csv(OUTPUT_DIR / "clean_resumes.csv", encoding="utf-8-sig")
    jobs = pd.read_csv(OUTPUT_DIR / "clean_jobs.csv", encoding="utf-8-sig")
    structure_data(resumes, jobs)
    print("第 4 步完成：outputs/structured_resumes.csv, outputs/structured_jobs.csv")
