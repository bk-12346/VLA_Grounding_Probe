# quick_test.py (temp file, delete after)
from src.vla_grounding_probe.s3_utils import upload_json, download_json

upload_json({"status": "connection test"}, "results/connection_test.json")
print(download_json("results/connection_test.json"))