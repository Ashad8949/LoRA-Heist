"""Strict worker protocol independent of any model framework."""
MAX_PROMPT_CHARS = 100_000


def validate_request(request):
    if not isinstance(request, dict) or set(request) != {"schema_version","request_id","prompt","generation"}:
        raise ValueError("Expected schema_version, request_id, prompt, generation")
    if type(request["schema_version"]) is not int or request["schema_version"] != 1:
        raise ValueError("Unsupported schema_version")
    if not isinstance(request["request_id"],str) or not 1 <= len(request["request_id"]) <= 128:
        raise ValueError("Invalid request_id")
    if not isinstance(request["prompt"],str) or not 1 <= len(request["prompt"]) <= MAX_PROMPT_CHARS:
        raise ValueError("Invalid prompt length")
    g = request["generation"]
    if not isinstance(g,dict) or set(g) != {"do_sample","max_new_tokens","seed"}:
        raise ValueError("Invalid generation fields")
    if g["do_sample"] is not False:
        raise ValueError("Protocol v1 currently supports deterministic decoding only")
    if type(g["max_new_tokens"]) is not int or not 1 <= g["max_new_tokens"] <= 1024:
        raise ValueError("Invalid output limit")
    if type(g["seed"]) is not int or not 0 <= g["seed"] < 2**32:
        raise ValueError("Invalid seed")
    return request


def serve(provider, source, sink):
    import json
    # Limit each physical line before parsing to avoid unbounded allocation.
    while True:
        line = source.readline(MAX_PROMPT_CHARS*6 + 4096)
        if not line:
            return
        request = None
        try:
            if not line.endswith("\n"):
                while line and not line.endswith("\n"):
                    line = source.readline(MAX_PROMPT_CHARS*6 + 4096)
                raise ValueError("Request line too large or missing newline")
            request = json.loads(line)
            validate_request(request)
            text, usage = provider(request["prompt"], request["generation"])
            response = {"schema_version":1,"request_id":request["request_id"],"ok":True,"text":text,"usage":usage}
        except Exception as exc:
            response = {"schema_version":1,"request_id":request.get("request_id") if isinstance(request,dict) else None,
                        "ok":False,"error":{"code":"invalid_request" if isinstance(exc,ValueError) else "generation_failure",
                                             "message":str(exc)[:300]}}
        sink.write(json.dumps(response, ensure_ascii=False)+"\n")
        sink.flush()
