import requests

url = "http://localhost:8000/predict"
file_path = "dataset_split/test/class_0/any_image.jpg" # Pfad zum realen Testfoto

with open(file_path, "rb") as f:
    files = {"file": (file_path, f, "image/jpeg")}
response = requests.post(url, files=files)

print("Serverantwort:", response.json())
