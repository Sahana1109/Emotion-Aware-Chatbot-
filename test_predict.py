import json, urllib.request
url='http://127.0.0.1:5000/predict'
data=json.dumps({'text':'I feel very happy today','emotion_backend':'dl'}).encode('utf-8')
req=urllib.request.Request(url,data=data,headers={'Content-Type':'application/json'})
try:
    with urllib.request.urlopen(req, timeout=15) as res:
        print('STATUS', res.status)
        print(res.read().decode())
except Exception as e:
    print('ERROR', e)
