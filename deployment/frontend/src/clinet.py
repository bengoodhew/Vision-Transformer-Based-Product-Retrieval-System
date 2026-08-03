import requests

with open("00a4ddf4.jpg", "rb") as fp:
    file = fp

    respones = requests.post("http://localhost:8000/search", files = {"file": file})

print(respones.json())