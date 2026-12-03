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


cmd("open", "http://127.0.0.1:8056")
wait("login controls", body("Connect to Local AI"))
for is_valid, value in ((False, "invalid-audit-token"), (True, (scratch / "token").read_text().strip())):
    js("""(()=>{const n=document.querySelector('input[name=token]');
       Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(n,VALUE);
       n.form.requestSubmit();})()""".replace("VALUE", json.dumps(value)), redact=is_valid)
    if not is_valid:
        wait("unauthorized form feedback", "!!document.querySelector('[role=alert]')")
wait("Project setup after authentication", "document.querySelector('main h1')?.textContent.trim()==='Projects'")
nav("Hardware")
wait("live hardware", body("x86_64"))
nav("Settings")
wait("settings", body("PostgreSQL") + " || " + body("postgresql"))
nav("Projects")
js("""(()=>{const n=document.querySelector('input[name=name]');
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(n, 'Independent desktop QA');
    n.form.requestSubmit();})()""")
wait("created project", "document.querySelector('#active-project')?.selectedOptions[0]?.textContent.includes('Independent desktop QA')")
nav("Overview")
wait("active project overview", body("Configure training"))
nav("Datasets")
cmd("upload", "input[type=file]", str(corpus))
form("Upload source")
wait("source upload", body("sources/austen-emma.txt"))
# A UI submit with no source must show validation.
form("Prepare dataset")
wait("no selected dataset source error", body("Select at least one uploaded source"))
form("Prepare dataset", {"sources": True, "output": "datasets/desktop", "vocab_size": 320,
                         "block_size": 16, "seed": 17, "min_chars": 10})
status("real prepare dataset")
nav("Datasets")
wait("prepared registry", body("datasets/desktop"))
form("Verify dataset", {"dataset": "datasets/desktop"})
status("verify dataset")
nav("Models")
form("Model factory", {"vocab_size": 320, "block_size": 16, "d_model": 24,
                       "n_heads": 4, "n_layers": 1, "d_ff": 48, "output": "models/desktop"})
status("model factory")
nav("Models")
wait("model registry", body("models/desktop"))
nav("Training")
view_choice("Training configuration", "Full fine-tuning")
form("Training configuration", {"dataset": "datasets/desktop", "model": "models/desktop",
      "threads": 1, "steps": 1500, "checkpoint_every": 10, "output": "runs/desktop"})
wait("live metrics", "document.querySelector('canvas[aria-label*=step]')?.getAttribute('aria-label')", 75)
click("Cancel job")
wait("canceled and recoverable button", "!!" + button("Resume from checkpoint"))
click("Resume from checkpoint")
status("resumed training", timeout=120)
cmd("screenshot", str(audit / "experiment.png"))
nav("Checkpoints")
wait("checkpoint listing", body("step-00001500"))
nav("Evaluation")
form("Evaluate on the validation split", {"model": "runs/desktop/model",
      "dataset": "datasets/desktop", "max_batches": 3})
status("evaluation")
nav("Evaluation")
wait("actual evaluation metrics", body("Perplexity"))
nav("Export & deploy")
for label, fmt in (("Safetensors", "safetensors"), ("INT8", "int8"), ("GGUF", "gguf")):
    view_choice("Export artifacts", label)
    form("Export artifacts", {"model": "runs/desktop/model", "output": "exports/" + fmt})
    status("Export " + label)
    nav("Export & deploy")
form("Register a local deployment", {"name": "Desktop QA", "model": "exports/int8"})
wait("registered deployment", "!!document.querySelector('[aria-label=\"Disable Desktop QA\"]')")
js("document.querySelector('[aria-label=\"Disable Desktop QA\"]').click()")
wait("disabled", "!!document.querySelector('[aria-label=\"Enable Desktop QA\"]')")
js("document.querySelector('[aria-label=\"Enable Desktop QA\"]').click()")
wait("reenabled", "!!document.querySelector('[aria-label=\"Disable Desktop QA\"]')")
view_choice("Local inference", "Desktop QA")
form("Local inference", {"prompt": "Emma Woodhouse", "max_new_tokens": 6})
status("deployed inference succeeded")
nav("Export & deploy")
qa_files = list((scratch / "downloads").glob("*"))
js("document.querySelector('[aria-label=\"Download exports/gguf/model.gguf\"]').click()")
deadline = time.monotonic() + 20
while time.monotonic() < deadline:
    downloads = [p for p in (scratch / "downloads").iterdir() if p not in qa_files and p.suffix != ".crdownload"]
    if downloads:
        assert downloads[0].read_bytes()[:4] == b"GGUF"
        print("PASS browser download", downloads[0].stat().st_size, "bytes", flush=True)
        break
    time.sleep(0.3)
else:
    raise TimeoutError("browser export download missing")
cmd("screenshot", str(audit / "deployment.png"))
cmd("set", "viewport", "390", "844")
js("document.querySelector('[aria-label=\"Open navigation\"]').click()")
nav("Hardware")
measure = js("({viewport:innerWidth,width:document.documentElement.scrollWidth})")
assert measure["width"] <= measure["viewport"], measure
print("PASS mobile hardware", measure, flush=True)
cmd("screenshot", str(audit / "hardware-mobile.png"))
print("BROWSER ERRORS", cmd("errors"), flush=True)
print("BROWSER CONSOLE", cmd("console"), flush=True)
