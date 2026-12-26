import json

def run(fetch):
    results = {}
    def chat(prompt, **options):
        req = dict(model="nano-local", messages=[dict(role="user",content=prompt)],
                   seed=42, temperature=0, max_tokens=512, cache_prompt=False)
        req.update(options)
        reply = fetch("/v1/chat/completions", req)
        return reply["choices"][0]["message"]
    math = chat("A shop sold 36 units. It returned one sixth of those, then sold twice as many as it returned. How many net units sold? Reply with only the integer.")
    results["reasoning"] = math.get("content","").strip() == "42"
    code = chat("Return only Python source for def merge(xs): that merges overlapping closed integer intervals, including touching endpoints. Return a sorted list of tuples. No imports.")
    results["code"] = code.get("content")
    text = "\n".join(f"Record {i}: code B{i:05d}" for i in range(2000))
    text = text.replace("Record 1437: code B01437", "Record 1437: code TQ759X")
    answer = chat(text+"\nWhat is the code for Record 1437? Reply only with that code.")
    results["search"] = answer.get("content","").strip() == "TQ759X"
    tool = dict(type="function",function=dict(name="lookup",description="Look up a shipment",parameters=dict(
        type="object",properties=dict(id=dict(type="string")),required=["id"])))
    answer = chat("Use the lookup tool to look up shipment AX-901.",tools=[tool],tool_choice="auto")
    calls = answer.get("tool_calls") or []
    results["tool"] = len(calls)==1 and calls[0]["function"]["name"]=="lookup" and json.loads(calls[0]["function"]["arguments"])=={"id":"AX-901"}
    print(json.dumps(results),flush=True)
    return results
