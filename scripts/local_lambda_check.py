import json
import sys
import urllib.request

URL = "http://localhost:9000/2015-03-31/functions/function/invocations"


def invoke(method, path, body=None, query=""):
    event = {
        "version": "2.0",
        "routeKey": "$default",
        "rawPath": path,
        "rawQueryString": query,
        "headers": {"content-type": "application/json", "host": "localhost"},
        "requestContext": {
            "accountId": "123456789012",
            "apiId": "local",
            "domainName": "localhost",
            "requestId": "local-test",
            "stage": "$default",
            "time": "01/Jan/2026:00:00:00 +0000",
            "timeEpoch": 0,
            "http": {
                "method": method,
                "path": path,
                "protocol": "HTTP/1.1",
                "sourceIp": "127.0.0.1",
                "userAgent": "local-test",
            },
        },
        "body": json.dumps(body) if body is not None else None,
        "isBase64Encoded": False,
    }
    request = urllib.request.Request(
        URL, data=json.dumps(event).encode(), method="POST"
    )
    with urllib.request.urlopen(request, timeout=300) as response:
        result = json.loads(response.read())
    print(f"\n{method} {path}{('?' + query) if query else ''}")
    print("status:", result.get("statusCode"))
    print(result.get("body"))


sample = json.load(open("sample_transaction.json", encoding="utf-8"))

which = sys.argv[1] if len(sys.argv) > 1 else "all"
if which in ("health", "all"):
    invoke("GET", "/health")
if which in ("predict", "all"):
    invoke("POST", "/predict", sample)
if which in ("explain", "all"):
    invoke("POST", "/explain", sample, "top_n=10")