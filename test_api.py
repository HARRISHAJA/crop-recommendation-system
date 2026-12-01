# test_api.py
import requests
url = "http://127.0.0.1:8000/predict"
data = {"N":90,"P":40,"K":40,"temperature":22,"humidity":80,"ph":6.5,"rainfall":200}
r = requests.post(url, json=data)
print(r.status_code, r.json())
