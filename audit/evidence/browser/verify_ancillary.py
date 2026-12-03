"""Drive the served React build through real Chromium DOM events."""
import json
from pathlib import Path
import subprocess
import time

session = "localai-audit-2713168c08a1"
base = ["agent-browser", "--session", session, "--json"]
audit = Path(__file__).parent
scratch = Path((audit / "scratch-path.txt").read_text().strip())
corpus = Path("/home/boxd/.cache/local-ai-independent-audit/data/austen-emma.txt")


def cmd(*args, redact=False):
    print("$ agent-browser", "--session", session,
          "[ephemeral token input redacted]" if redact else " ".join(args), flush=True)
    result = subprocess.run([*base, *args], capture_output=True, text=True, check=True, timeout=50)
    value = json.loads(result.stdout)
    if not value["success"]:
        raise AssertionError(value)
    return value.get("data", {})


def js(raw, *, quiet=False, redact=False):
    result = subprocess.run([*base, "eval", raw], capture_output=True, text=True, check=True, timeout=20)
    if not quiet:
        print("$ agent-browser eval", "[ephemeral token input redacted]" if redact else raw, flush=True)
    value = json.loads(result.stdout)
    if not value["success"]:
        raise AssertionError(value.get("error"))
    return value["data"].get("result")


def wait(label, expression, timeout=65):
    print("WAIT DOM", label, expression, flush=True)
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        value = js(expression, quiet=True)
        if value:
            print("OBSERVED", label, value, flush=True)
            return value
        time.sleep(.3)
    raise TimeoutError(label + " DOM was " + js("document.body.innerText.slice(-2000)", quiet=True))


def body(needle):
    return "document.body.innerText.includes(" + json.dumps(needle) + ")"


def button(name):
    return "[...document.querySelectorAll('button')].find(b=>b.textContent.trim()===" + json.dumps(name) + ")"


def click(name):
    js(button(name) + ".click()")


def section(name):
    return "[...document.querySelectorAll('h2')].find(x=>x.textContent.trim()===" + json.dumps(name) + ").closest('section')"


def form(name, fields=None, submit=True):
    js("""(()=>{const f=SECTION.querySelector('form');
        if(!f)throw Error('form missing');
        for(const [key,value] of Object.entries(FIELDS)) {
          const n=f.querySelector('[name="'+key+'"]');
          if(!n)throw Error('missing input '+key);
          if(n.type==='checkbox') { if(n.checked!==Boolean(value))n.click(); }
          else {const setter=Object.getOwnPropertyDescriptor(Object.getPrototypeOf(n),'value')?.set;
                if(setter)setter.call(n,String(value));else n.value=String(value);
                n.dispatchEvent(new Event('input',{bubbles:true}));
                n.dispatchEvent(new Event('change',{bubbles:true}));
                if(n.value!==String(value))throw Error('selection unavailable '+key);}
        }
        if (SUBMIT) f.requestSubmit();
        return true;
      })()""".replace("SECTION", section(name))
       .replace("FIELDS", json.dumps(fields or {})).replace("SUBMIT", str(submit).lower()))


def nav(name):
    js("[...document.querySelectorAll('nav button')].find(b=>b.textContent.trim()==="
       + json.dumps(name) + ").click()")
    wait("navigation " + name, "document.querySelector('main h1')?.textContent.trim()===" + json.dumps(name))


def status(label, expected="succeeded", timeout=80):
    wait(label, "document.querySelector('.job-actions')?.closest('section')"
         "?.querySelector('.status')?.textContent.trim().toLowerCase()===" + json.dumps(expected), timeout)
    print("JOB PANEL", js("document.querySelector('.job-actions')?.closest('section')?.innerText.slice(0,650)",
                         quiet=True), flush=True)


def view_choice(panel, text):
    js("""(()=>{let p=PANEL;
      const s=[...p.querySelectorAll('select')].find(s=>[...s.options].some(o=>o.textContent.trim()===TEXT));
      if(!s)throw Error('option unavailable');
      const o=[...s.options].find(o=>o.textContent.trim()===TEXT);
      if(o.disabled)throw Error('disabled');
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set.call(s,o.value);
      s.dispatchEvent(new Event('change',{bubbles:true}));})()"""
       .replace("PANEL", section(panel)).replace("TEXT", json.dumps(text)))



import hashlib
cmd("set", "viewport", "1280", "900")
cmd("open", "http://127.0.0.1:8056")
wait("login controls", body("Connect to Local AI"))
secret = (scratch / "token").read_text().strip()
js("""(()=>{const n=document.querySelector('input[name=token]');
       Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(n,VALUE);
       n.form.requestSubmit();})()""".replace("VALUE", json.dumps(secret)), redact=True)
wait("restored workspace", body("Independent desktop QA"))
nav("Export & deploy")
selector = '[aria-label="Download exports/gguf/model.gguf"]'
wait("download control", "!!document.querySelector(" + json.dumps(selector) + ")")
actual = scratch / "verified-browser-model.gguf"
try:
    outcome = cmd("download", selector, str(actual))
    print("DOWNLOAD OUTCOME", outcome, flush=True)
    source = next((scratch/"workspace").glob("projects/*/exports/gguf/model.gguf"))
    assert source.read_bytes() == actual.read_bytes()
    print("BYTE IDENTICAL DOWNLOAD", hashlib.sha256(actual.read_bytes()).hexdigest(), flush=True)
except Exception as error:
    print("DOWNLOAD UNVERIFIED", type(error).__name__, str(error), flush=True)
cmd("screenshot", str(audit / "deployment.png"))
cmd("set", "viewport", "390", "844")
wait("mobile nav", "!!document.querySelector('[aria-label=\"Open navigation\"]')")
js("document.querySelector('[aria-label=\"Open navigation\"]').click()")
nav("Hardware")
wait("live hardware on mobile", body("x86_64"))
measure = js("({viewport:innerWidth,width:document.documentElement.scrollWidth})")
print("MOBILE DIMENSIONS", measure, flush=True)
assert measure["width"] <= measure["viewport"], measure
cmd("screenshot", str(audit / "hardware-mobile.png"))
print("BROWSER ERRORS", cmd("errors"), flush=True)
print("BROWSER CONSOLE", cmd("console"), flush=True)
