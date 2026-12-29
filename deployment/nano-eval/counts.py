import http.client


def counts(port):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        c.request("GET", "/metrics")
        return {
            line.split()[0]: int(float(line.split()[1]))
            for line in c.getresponse().read().decode().splitlines()
            if line.startswith("llamacpp:spec_decode_")
        }
    finally:
        c.close()
