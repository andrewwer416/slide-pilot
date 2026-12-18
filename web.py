"""Minimal same-origin browser client for a single-scope pilot."""

import json
from pathlib import Path
from threading import Lock

from fastapi import HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

import documents
from engine import run
from reports import display

INDEX_LOCK = Lock()


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=4000)


def library():
    path = documents.DATA / "index.json"
    if not path.exists():
        return {"count": 0}
    try:
        index = json.loads(path.read_bytes())
    except PermissionError as error:
        raise HTTPException(
            403, "Run the web launcher as the user who created data/index.json."
        ) from error
    return {"count": len(index["slides"]), "hybrid": bool(index["config"])}


def register(app, protected):
    @app.get("/", response_class=HTMLResponse)
    def home():
        return HTMLResponse(
            PAGE,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": "default-src 'none'; connect-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            },
        )

    @protected.get("/ui/library")
    def status():
        return library()

    @protected.post("/ui/examples")
    def examples():
        with INDEX_LOCK:
            if not (documents.DATA / "index.json").exists():
                try:
                    documents.build(Path("examples"), lexical=True)
                except Exception as error:
                    raise HTTPException(
                        500,
                        "Could not index examples. Check LibreOffice, Tesseract and write access to data.",
                    ) from error
            return library()

    @protected.post("/ui/ask")
    def ask(item: Question):
        state = library()
        if not state["count"]:
            raise HTTPException(
                409, "No index yet. Reload to set up the sample slides."
            )
        try:
            result, _ = run(item.question, lexical=not state["hybrid"])
        except Exception as error:
            raise HTTPException(
                502, "Could not answer. Check the model endpoints and the active index."
            ) from error
        return {"answer": display(result)}


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Slide Pilot</title><link rel="icon" href="data:,">
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7f9;color:#193445;font:16px/1.5 system-ui,sans-serif}
main{max-width:730px;margin:8vh auto;padding:20px}header{display:flex;gap:14px;align-items:center}
svg{width:44px;color:#086861}h1{font-size:28px;letter-spacing:-1px;margin:0}
section{background:white;border:1px solid #dae3e8;border-radius:16px;padding:clamp(18px,4vw,32px);margin-top:24px}
label{font-weight:650;display:block}input,textarea,button{font:inherit;padding:12px;border-radius:8px}
input,textarea{color:inherit;border:1px solid #96aebc;width:100%;margin:10px 0 15px}
button{border:0;background:#086861;color:white;padding:11px 20px;cursor:pointer;font-weight:600}
button:disabled{opacity:.6;cursor:wait}small{display:block;color:#526c7c;margin-bottom:20px}
#note{color:#a33512}#answer{white-space:pre-wrap;overflow-wrap:anywhere}
#answer:not(:empty){border-top:1px solid #dce6ec;margin-top:24px;padding-top:20px}
</style></head><body><main>
<header><svg viewBox="0 0 44 44" aria-hidden="true"><rect width="44" height="44" rx="11" fill="currentColor"/>
<path d="M10 12h24v17H10zM22 29v5M16 34h12M15 24l5-5 4 3 5-6" fill="none" stroke="white" stroke-width="2"/></svg><h1>Slide Pilot</h1></header>
<section>
<form id="login" method="post"><label for="key">Pilot key</label>
<input id="key" type="password" autocomplete="off" required placeholder="Enter PILOT_KEY">
<small>Use the PILOT_KEY from your Slide Pilot .env file.</small>
<button>Connect</button></form>
<div id="setup" hidden><p>No slides indexed yet.</p><button id="load">Load sample slides</button></div>
<form id="chat" hidden method="post"><small id="summary"></small>
<label for="question">Ask about your slides</label>
<textarea id="question" rows="3" maxlength="4000" required placeholder="Type a question"></textarea>
<button>Ask Inkling</button><div id="answer" aria-live="polite"></div></form>
<div id="note" role="status"></div></section></main>
<script>
const el = id => document.getElementById(id);
let token = '';
async function request(path, payload) {
  const res = await fetch(path,{method:payload?'POST':'GET',cache:'no-store',
    headers:{Authorization:'Bearer '+token,'Content-Type':'application/json'},
    body:payload?JSON.stringify(payload):undefined});
  if(res.status===401) throw Error('Key rejected. Check PILOT_KEY and reconnect.');
  const result = await res.json();
  if(!res.ok) throw Error(result.detail || 'Request failed.');
  return result;
}
async function busy(button, text, fn){
  const original=button.textContent;
  button.disabled=true;button.textContent=text;el('note').textContent='';
  try{await fn()}catch(e){el('note').textContent=e.message}
  finally{button.disabled=false;button.textContent=original}
}
function show(state){
  el('login').hidden=true;el('setup').hidden=!!state.count;el('chat').hidden=!state.count;
  el('summary').textContent=state.count+' slides · '+(state.hybrid?'Hybrid search':'Keyword search');
  if(state.count) el('question').focus();
}
el('login').onsubmit=e=>{
  e.preventDefault();token=el('key').value;
  busy(e.target.querySelector('button'),'Connecting…',async()=>{show(await request('/ui/library'));el('key').value=''});
};
el('load').onclick=()=>busy(el('load'),'Indexing…',async()=>{
  show(await request('/ui/examples',{}));el('question').value='Does Quartz always send to Archive?';
});
el('chat').onsubmit=e=>{
  e.preventDefault();el('answer').textContent='';
  busy(e.target.querySelector('button'),'Reading slides…',async()=>{
    el('answer').textContent=(await request('/ui/ask',{question:el('question').value})).answer;
  });
};
</script></body></html>"""
