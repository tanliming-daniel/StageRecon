import json
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,allow_nan=False))
