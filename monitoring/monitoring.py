"""Monitoring Data Drift avec Evidently AI (Étape 6)."""
import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset

df = pd.read_csv("data/processed/weather_clean.csv")
ref = df.sample(1000, random_state=42)
cur = df.sample(1000, random_state=43)

report = Report(metrics=[DataDriftPreset()])
report.run(reference_data=ref, current_data=cur)
report.save_html("monitoring/drift_report.html")
print("✅ monitoring/drift_report.html généré")