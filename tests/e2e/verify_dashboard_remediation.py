"""Exercise the served dashboard through a real headed agent-browser session.

Start an isolated Rust API with PostgreSQL, the built dashboard and the installed
worker first. Credentials are passed over browser stdin and never printed. Use a
fresh workspace/database for every run. See --help for the required inputs.
"""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


class Browser:
    def __init__(self, session: str) -> None:
        self.base = ["agent-browser", "--session", session, "--json"]
        if endpoint := os.environ.get("LOCAL_AI_BROWSER_CDP"):
            # Hosted runners can attach the unchanged assertions to an owned
            # headless Chromium rather than requiring a desktop installation.
            self.base += ["--cdp", endpoint]

    def command(self, *args: str):
        print("$ agent-browser", " ".join(args), flush=True)
        result = subprocess.run(
            [*self.base, *args], capture_output=True, text=True, check=False, timeout=55
        )
        if result.returncode:
            raise AssertionError(result.stdout or result.stderr)
        value = json.loads(result.stdout)
        if not value["success"]:
            raise AssertionError(value.get("error"))
        return value.get("data", {})

    def js(self, expression: str):
        result = subprocess.run(
            [*self.base, "eval", "--stdin"],
            input=expression,
            capture_output=True,
            text=True,
            check=False,
            timeout=25,
        )
        if result.returncode:
            raise AssertionError(result.stdout or result.stderr)
        value = json.loads(result.stdout)
        if not value["success"]:
            raise AssertionError(value.get("error"))
        return value["data"].get("result")

    def wait(self, label: str, expression: str, timeout: int = 90):
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            value = self.js(expression)
            if value:
                print("PASS", label, value, flush=True)
                return value
            time.sleep(0.3)
        raise TimeoutError(label + ": " + str(self.js("document.body.innerText.slice(-2500)")))

    def text(self, label: str):
        return self.wait(label, f"document.body.innerText.includes({json.dumps(label)})")

    def click(self, label: str):
        self.js(
            "[...document.querySelectorAll('button')].find(b=>b.textContent.trim()==="
            + json.dumps(label)
            + ").click()"
        )

    def navigate(self, label: str):
        self.js(
            "[...document.querySelectorAll('nav button')].find(b=>b.textContent.trim()==="
            + json.dumps(label)
            + ").click()"
        )
        self.wait(
            "navigate " + label,
            "document.querySelector('main h1')?.textContent.trim()===" + json.dumps(label),
        )

    def form(self, title: str, fields: dict | None = None):
        self.js(
            """(() => {
              const f=[...document.querySelectorAll('h2')].find(n=>n.textContent.trim()===TITLE)
                .closest('section').querySelector('form');
              for(const [name,value] of Object.entries(FIELDS)) {
                const n=f.querySelector('[name="'+name+'"]');
                if(!n)throw Error('Missing input '+name);
                if(n.type==='checkbox') { if(n.checked!==Boolean(value))n.click(); }
                else {
                  Object.getOwnPropertyDescriptor(Object.getPrototypeOf(n),'value').set.call(n,String(value));
                  n.dispatchEvent(new Event('input',{bubbles:true}));
                  n.dispatchEvent(new Event('change',{bubbles:true}));
                  if(n.value!==String(value))throw Error('Unavailable selection '+name);
                }
              }
              f.requestSubmit();
              return true;
            })()""".replace("TITLE", json.dumps(title)).replace("FIELDS", json.dumps(fields or {}))
        )

    def choice(self, title: str, value: str):
        self.js(
            """(() => {
              const panel=[...document.querySelectorAll('h2')].find(n=>n.textContent.trim()===TITLE).closest('section');
              const select=[...panel.querySelectorAll('select')].find(s=>[...s.options].some(o=>o.value===VALUE));
              if(!select)throw Error('Missing option '+VALUE);
              Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set.call(select,VALUE);
              select.dispatchEvent(new Event('change',{bubbles:true}));
            })()""".replace("TITLE", json.dumps(title)).replace("VALUE", json.dumps(value))
        )

    def status(self, label: str, expected: str = "succeeded", timeout: int = 120):
        self.wait(
            label,
            "document.querySelector('.job-actions')?.closest('section')"
            "?.querySelector('.status')?.textContent.trim()===" + json.dumps(expected),
            timeout,
        )
        self.wait(
            label + " history matches details",
            "document.querySelector('tr.selected-row .status')?.textContent.trim()==="
            + json.dumps(expected),
        )
        print(
            "RECORDED JOB",
            self.js("document.querySelector('.job-actions')?.closest('section')?.innerText"),
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--corpus", required=True, type=Path)
    parser.add_argument("--evidence", required=True, type=Path)
    parser.add_argument("--session", default="paracore-remediation-frontend")
    parser.add_argument(
        "--existing-workflows-only",
        action="store_true",
        help="Skip new backend comparison/idempotency contracts; not a complete remediation pass.",
    )
    args = parser.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    browser = Browser(args.session)
    browser.command("--headed", "open", args.url)
    browser.command("set", "viewport", "1440", "1000")
    browser.text("Connect to Paracore")
    for valid, token in (
        (False, "invalid-remediation-test"),
        (True, args.token_file.read_text().strip()),
    ):
        browser.js(
            """(() => { const n=document.querySelector('input[name=token]');
              Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set.call(n,TOKEN);
              n.form.requestSubmit(); })()""".replace("TOKEN", json.dumps(token))
        )
        if not valid:
            browser.text("The server rejected this access token.")
    browser.wait(
        "authenticated project view", "document.querySelector('main h1')?.textContent==='Projects'"
    )
    assert browser.js("localStorage.length===0 && sessionStorage.length===0")
    browser.form("Create project", {"name": "Remediation browser verification"})
    browser.wait(
        "project selected",
        "document.querySelector('#active-project')?.selectedOptions[0]?.textContent==='Remediation browser verification'",
    )
    browser.navigate("Hardware")
    browser.wait(
        "live hardware",
        "document.body.innerText.includes('x86_64') || document.body.innerText.includes('aarch64')",
    )
    browser.navigate("Settings")
    browser.text("postgresql")
    browser.navigate("Datasets")
    browser.command("upload", "input[type=file]", str(args.corpus.resolve()))
    browser.form("Upload source")
    browser.text("Source uploaded.")
    source = "sources/" + args.corpus.name
    browser.text(source)
    print("CORPUS SHA256", hashlib.sha256(args.corpus.read_bytes()).hexdigest(), flush=True)
    if not args.existing_workflows_only:
        browser.form("Upload source")
        browser.text("Source uploaded.")
        assert not browser.js("!!document.querySelector('[role=alert]')"), "idempotent retry failed"
        print("PASS same-selection upload retry", flush=True)
    browser.form("Prepare dataset")
    browser.text("Select at least one uploaded source.")
    browser.form(
        "Prepare dataset",
        {
            "sources": True,
            "output": "datasets/browser",
            "vocab_size": 320,
            "block_size": 16,
            "seed": 17,
            "min_chars": 10,
        },
    )
    browser.status("prepare dataset")
    browser.navigate("Datasets")
    browser.text("datasets/browser")
    browser.form("Verify dataset", {"dataset": "datasets/browser"})
    browser.status("verify dataset")
    browser.navigate("Models")
    browser.form(
        "Model factory",
        {
            "vocab_size": 320,
            "block_size": 16,
            "d_model": 24,
            "n_heads": 4,
            "n_layers": 1,
            "d_ff": 48,
            "output": "models/browser",
        },
    )
    browser.status("model factory")
    browser.navigate("Training")
    browser.js("""(() => { const s=document.querySelector('select[name=mode]');
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set.call(s,'full');
      s.dispatchEvent(new Event('change',{bubbles:true})); })()""")
    browser.wait("fine-tuning model input", "!!document.querySelector('input[name=model]')")
    browser.form(
        "Training configuration",
        {
            "dataset": "datasets/browser",
            "model": "models/browser",
            "threads": 1,
            "steps": 1000,
            "checkpoint_every": 10,
            "output": "runs/browser",
        },
    )
    browser.wait(
        "live training chart after checkpoint",
        "Number(document.querySelector('canvas[aria-label*=step]')?.getAttribute('aria-label').split('step ').at(-1))>=20",
    )
    browser.click("Cancel job")
    browser.status("training canceled", "canceled")
    browser.wait(
        "checkpoint recovery available",
        "[...document.querySelectorAll('button')].some(b=>b.textContent.trim()==='Resume from checkpoint')",
    )
    browser.click("Resume from checkpoint")
    browser.status("training recovered", timeout=180)
    browser.command("screenshot", str(args.evidence / "recovered-training.png"))
    browser.navigate("Checkpoints")
    browser.text("step-00001000")
    browser.navigate("Evaluation")
    browser.form(
        "Evaluate on the validation split",
        {
            "model": "runs/browser/model",
            "dataset": "datasets/browser",
            "max_batches": 3,
        },
    )
    browser.status("ordinary evaluation")
    if not args.existing_workflows_only:
        for model, baseline, outcome in (
            ("runs/browser/model", "runs/browser/model", "passed"),
            ("models/browser", "runs/browser/model", "failed"),
        ):
            browser.navigate("Evaluation")
            browser.form(
                "Evaluate on the validation split",
                {
                    "model": model,
                    "dataset": "datasets/browser",
                    "max_batches": 3,
                    "baseline": baseline,
                    "max_loss_increase": 0,
                },
            )
            browser.status("comparison execution " + outcome)
            browser.text("Regression check " + outcome + ".")
            browser.wait(
                "comparison provenance",
                "document.querySelector('[aria-label=\"Model regression comparison\"] details pre')?.textContent.includes('tokenizer')",
            )
        browser.command("screenshot", str(args.evidence / "regression-failed.png"))
    browser.navigate("Export & deploy")
    for fmt in ("safetensors", "int8", "gguf"):
        browser.choice("Export artifacts", fmt)
        browser.form(
            "Export artifacts",
            {
                "model": "runs/browser/model",
                "output": "exports/" + fmt,
            },
        )
        browser.status("export " + fmt)
        browser.navigate("Export & deploy")
    browser.form(
        "Register a local deployment", {"name": "Browser verification", "model": "exports/int8"}
    )
    browser.wait(
        "deployment registered",
        "!!document.querySelector('[aria-label=\"Disable Browser verification\"]')",
    )
    browser.js("document.querySelector('[aria-label=\"Disable Browser verification\"]').click()")
    browser.wait(
        "deployment disabled",
        "!!document.querySelector('[aria-label=\"Enable Browser verification\"]')",
    )
    browser.js("document.querySelector('[aria-label=\"Enable Browser verification\"]').click()")
    browser.wait(
        "deployment enabled",
        "!!document.querySelector('[aria-label=\"Disable Browser verification\"]')",
    )
    browser.js("""(() => {
      const s=[...document.querySelectorAll('select')].find(s=>[...s.options].some(o=>o.text==='Browser verification'));
      Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype,'value').set.call(s,
        [...s.options].find(o=>o.text==='Browser verification').value);
      s.dispatchEvent(new Event('change',{bubbles:true})); })()""")
    browser.form("Local inference", {"prompt": "Emma Woodhouse", "max_new_tokens": 6})
    browser.status("deployed inference")
    browser.navigate("Export & deploy")
    download = args.evidence / "browser-export.gguf"
    browser.wait(
        "GGUF download available",
        "!!document.querySelector('[aria-label=\"Download exports/gguf/model.gguf\"]')",
    )
    browser.command("download", '[aria-label="Download exports/gguf/model.gguf"]', str(download))
    assert download.read_bytes()[:4] == b"GGUF"
    if not args.existing_workflows_only:
        manifest_path = args.evidence / "browser-runtime.json"
        browser.wait(
            "GGUF runtime manifest download available",
            "!!document.querySelector('[aria-label=\"Download exports/gguf/model.runtime.json\"]')",
        )
        browser.command(
            "download",
            '[aria-label="Download exports/gguf/model.runtime.json"]',
            str(manifest_path),
        )
        manifest = json.loads(manifest_path.read_text())
        assert manifest["files"]["model.gguf"] == hashlib.sha256(download.read_bytes()).hexdigest()
        assert manifest["cpu_policy"]["head_dimension"] == 6
        print(
            "PASS downloaded runtime integrity and original model dimensions",
            manifest["cpu_policy"],
            flush=True,
        )
        manifest_path.unlink()
    print(
        "PASS actual browser download",
        download.stat().st_size,
        hashlib.sha256(download.read_bytes()).hexdigest(),
        flush=True,
    )
    # Weight artifacts are never retained in source evidence.
    download.unlink()
    browser.command("screenshot", str(args.evidence / "deployment.png"))
    browser.command("set", "viewport", "390", "844")
    browser.js("document.querySelector('[aria-label=\"Open navigation\"]').click()")
    browser.navigate("Hardware")
    dimensions = browser.js("({viewport:innerWidth,width:document.documentElement.scrollWidth})")
    assert dimensions["width"] <= dimensions["viewport"], dimensions
    print("PASS mobile layout", dimensions, flush=True)
    browser.command("screenshot", str(args.evidence / "mobile.png"))
    errors = browser.command("errors")
    print("BROWSER ERRORS", errors, flush=True)
    assert not errors.get("errors"), errors
    print("BROWSER CONSOLE", browser.command("console"), flush=True)
    print(
        "PASS scope",
        "existing workflows only" if args.existing_workflows_only else "full remediation",
        flush=True,
    )
    browser.command("close")


if __name__ == "__main__":
    main()
